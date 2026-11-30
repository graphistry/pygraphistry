from __future__ import annotations

from concurrent.futures import CancelledError
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING

import pytest

import graphistry
from graphistry.Plottable import Plottable
from graphistry.compute.gfql.index import with_index_policy
from graphistry.compute.gfql.hop_limits import HopLimitError, HopLimits
from graphistry.compute.gfql.lazy.engine.polars import hop_parquet

if TYPE_CHECKING:
    import polars as pl
else:
    pl = pytest.importorskip("polars", minversion="1.29")


@pytest.fixture
def frames() -> tuple["pl.DataFrame", "pl.DataFrame"]:
    nodes = pl.DataFrame({
        "id": [0, 1, 2, 3, 4, 5, 6],
        "property": ["zero", "one", None, "", "four", None, "isolated"],
        "score": [1., float("nan"), None, -1., 1., 2., None],
    })
    edges = pl.DataFrame({
        "eid": list(range(16)),
        "src": [0, 0, 0, 1, 1, 2, 2, 3, 4, 4, 5, 5, 99, None, 5, 2],
        "dst": [1, 1, 0, 2, 3, 0, 3, 4, 1, 5, 3, None, 3, 0, 99, 5],
        "property": ["parallel A", "parallel B", "self-loop", None] * 4,
    })
    return nodes, edges


def _graph(nodes: "pl.DataFrame | pl.LazyFrame", edges: "pl.DataFrame | pl.LazyFrame") -> Plottable:
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst", "eid")


def _scan_graph(tmp_path: Path, nodes: "pl.DataFrame", edges: "pl.DataFrame", hive: bool = False) -> Plottable:
    node_path = tmp_path / "nodes.parquet"
    nodes.write_parquet(node_path, row_group_size=2)
    edge_path = tmp_path / "edges.parquet"
    if hive:
        edge_path = tmp_path / "edges"
        for offset in range(0, edges.height, 4):
            part = edge_path / f"bucket={offset // 4}"
            part.mkdir(parents=True)
            edges.slice(offset, 4).write_parquet(part / "part.parquet", row_group_size=2)
        edge_scan = pl.scan_parquet(str(edge_path / "**" / "*.parquet"), hive_partitioning=True)
    else:
        edges.write_parquet(edge_path, row_group_size=2)
        edge_scan = pl.scan_parquet(edge_path)
    return _graph(pl.scan_parquet(node_path), edge_scan)


@pytest.mark.parametrize("seeds", [[0], [0, 4, 4, 99], [6], [99], [None], [], [2, 6, 99, None]])
@pytest.mark.parametrize("hops", [1, 2, 4, 8])
def test_parquet_hop_matches_public_polars(
    tmp_path: Path, frames: tuple["pl.DataFrame", "pl.DataFrame"], seeds: list[int | None], hops: int,
) -> None:
    from polars.testing import assert_frame_equal

    nodes, edges = frames
    lazy_graph = _scan_graph(tmp_path, nodes, edges, hive=True)
    starts = pl.DataFrame({"id": seeds}, schema={"id": pl.Int64})
    # Include the Hive key in the eager reference's complete output schema.
    hive_dtype = lazy_graph._edges.collect_schema()["bucket"]
    eager_edges = edges.with_columns(pl.Series("bucket", [i // 4 for i in range(edges.height)], dtype=hive_dtype))
    expected = _graph(nodes, eager_edges).hop(starts, hops=hops, engine="polars")
    result = lazy_graph.hop(starts, hops=hops, limits=HopLimits())
    assert_frame_equal(result._nodes.sort("id"), expected._nodes.sort("id"))
    assert_frame_equal(result._edges.sort("eid"), expected._edges.sort("eid"))
    assert (result._node, result._edge, result._source, result._destination) == ("id", "eid", "src", "dst")
    assert isinstance(lazy_graph._nodes, pl.LazyFrame) and isinstance(lazy_graph._edges, pl.LazyFrame)


@pytest.mark.parametrize("dtype,low,high", [
    ("Int32", -(2**31), 2**31 - 1), ("Int64", -(2**63), 2**63 - 1),
    ("UInt32", 0, 2**32 - 1), ("UInt64", 0, 2**64 - 1),
])
def test_identity_types(tmp_path: Path, dtype: str, low: int, high: int) -> None:
    from polars.testing import assert_frame_equal

    key_type = getattr(pl, dtype)
    nodes = pl.DataFrame({"id": pl.Series([high, 1, low], dtype=key_type)})
    edges = pl.DataFrame({
        "src": pl.Series([high, 1, low, None], dtype=key_type),
        "dst": pl.Series([low, high, high, low], dtype=key_type),
        "eid": pl.Series([2**64 - 1, 0, 2**63, 1], dtype=pl.UInt64),
    })
    starts = nodes[[2, 0]]
    result = _scan_graph(tmp_path, nodes, edges).hop(starts, limits=HopLimits())
    assert_frame_equal(result._nodes, nodes[[0, 2]])
    assert_frame_equal(result._edges, edges[[0, 2]])


@pytest.mark.parametrize("frontier_size", [1, 16, 17])
def test_parquet_plans_filter_and_bound_every_collection(
    tmp_path: Path, frames: tuple["pl.DataFrame", "pl.DataFrame"], monkeypatch: pytest.MonkeyPatch,
    frontier_size: int,
) -> None:
    nodes, edges = frames
    extra_nodes = pl.DataFrame({"id": range(100, 116)}, schema={"id": pl.Int64})
    extra_edges = pl.DataFrame({"eid": range(16, 32), "src": extra_nodes["id"], "dst": [1] * 16})
    nodes = pl.concat([nodes, extra_nodes], how="diagonal")
    edges = pl.concat([edges, extra_edges], how="diagonal")
    starts = pl.concat([nodes.select("id").head(1), extra_nodes.head(frontier_size - 1)])
    g = _scan_graph(tmp_path, nodes, edges)
    original_collect = pl.LazyFrame.collect
    plans: list[str] = []

    def collect(frame: "pl.LazyFrame", *args: object, **kwargs: object) -> "pl.DataFrame":
        # Eager Polars methods also use LazyFrame.collect internally.
        plan = frame.explain()
        if "Parquet SCAN" in plan:
            plans.append(plan)
            assert "SELECTION:" in plan and "SLICE" in plan
            assert kwargs["engine"] == "streaming"
        return original_collect(frame, *args, **kwargs)

    monkeypatch.setattr(pl.LazyFrame, "collect", collect)
    result = g.hop(starts, hops=2, limits=HopLimits())
    assert result._edges["eid"].to_list() == [0, 1, 2, 3, 4, *range(16, 16 + frontier_size - 1)]
    adjacency = [plan for plan in plans if "PROJECT 3/4 COLUMNS" in plan]
    node_lookups = [plan for plan in plans if "PROJECT 1/3 COLUMNS" in plan]
    rehydrates = [plan for plan in plans if "PROJECT */" in plan]
    assert len(adjacency) == 2 and len(node_lookups) == 3 and len(rehydrates) == 2
    assert len(plans) == 7
    for plan, size in zip(adjacency, [frontier_size, 1]):
        if size <= 16:
            assert 'col("src")' in plan and "==" in plan and "is_in" not in plan
        else:
            assert "is_between" in plan and "is_in" in plan
    for plan, size in zip(node_lookups, [frontier_size, 2, 2]):
        if size <= 16:
            assert 'col("id")' in plan and "==" in plan and "is_in" not in plan
        else:
            assert "is_between" in plan and "is_in" in plan
    for plan, size in zip(rehydrates, [result._edges.height, result._nodes.height]):
        if size <= 16:
            assert "==" in plan and "is_in" not in plan
        else:
            assert "is_between" in plan and "is_in" in plan


@pytest.mark.parametrize("seeds", [[5, 0, 0, 99, None, 6], [99, None, 6]])
def test_sparse_frontier_preserves_bound_columns_and_file_order(
    tmp_path: Path, frames: tuple["pl.DataFrame", "pl.DataFrame"], seeds: list[int | None],
) -> None:
    from polars.testing import assert_frame_equal

    nodes, edges = frames
    nodes = nodes.rename({"id": "vertex"}).select("score", "vertex", "property").reverse()
    edges = edges.rename({"src": "from", "dst": "to", "eid": "relationship"}).select(
        "property", "to", "relationship", "from",
    ).with_columns(pl.col("relationship").reverse())
    node_path = tmp_path / "nodes.parquet"
    nodes.write_parquet(node_path)
    edge_paths = [tmp_path / "z.parquet", tmp_path / "a.parquet"]
    edges.head(8).write_parquet(edge_paths[0], row_group_size=2)
    edges.tail(8).write_parquet(edge_paths[1], row_group_size=2)
    graph = graphistry.nodes(pl.scan_parquet(node_path), "vertex").edges(
        pl.scan_parquet(edge_paths), "from", "to", "relationship",
    )
    result = graph.hop(pl.DataFrame({"vertex": seeds}, schema={"vertex": pl.Int64}), limits=HopLimits())
    if 0 in seeds:
        expected_nodes = nodes[[1, 3, 5, 6]].with_columns(pl.col("score").fill_nan(None))
        expected_edges = edges[[0, 1, 2, 10]]
    else:
        expected_nodes, expected_edges = nodes.clear(), edges.clear()
    assert_frame_equal(result._nodes, expected_nodes)
    assert_frame_equal(result._edges, expected_edges)
    assert (result._node, result._source, result._destination, result._edge) == (
        "vertex", "from", "to", "relationship",
    )


@pytest.mark.parametrize("source,decoy,expected_error", [
    pytest.param(r"^(?:\^.*|s)$", [0, 8, 8], pl.exceptions.ComputeError, id="ambiguous-regex"),
    pytest.param("^unbound$", [0, 8, 8], pl.exceptions.ComputeError, id="unmatched-regex"),
    pytest.param("*", [0, 8, 8], pl.exceptions.ComputeError, id="wildcard"),
    pytest.param("^s$", [False, False, False], pl.exceptions.InvalidOperationError, id="different-dtype-regex"),
])
@pytest.mark.parametrize("frontier_size", [1, 2, 16, 17])
def test_parquet_hop_rejects_source_selectors(
    tmp_path: Path, source: str, decoy: list[int] | list[bool], expected_error: type[pl.exceptions.PolarsError],
    frontier_size: int,
) -> None:
    seeds = [0, *range(100, 99 + frontier_size)]
    nodes = pl.DataFrame({"id": [*seeds, 1, 2, 8]})
    edges = pl.DataFrame({source: [8, 0, 8], "s": decoy, "dst": [2, 1, 1], "eid": [30, 20, 10]})
    node_path = tmp_path / "nodes.parquet"
    edge_path = tmp_path / "edges.parquet"
    nodes.write_parquet(node_path)
    edges.write_parquet(edge_path, row_group_size=1)
    graph = graphistry.nodes(pl.scan_parquet(node_path), "id").edges(
        pl.scan_parquet(edge_path), source, "dst", "eid",
    )

    with pytest.raises(expected_error):
        graph.hop(pl.DataFrame({"id": seeds}), limits=HopLimits())


@pytest.mark.parametrize("case", [
    {"direction": "reverse"}, {"direction": "undirected"}, {"min_hops": 1},
    {"max_hops": 2}, {"output_min_hops": 0}, {"output_max_hops": 1},
    {"label_node_hops": "hop"}, {"label_edge_hops": "hop"}, {"label_seeds": True},
    {"to_fixed_point": True}, {"return_as_wave_front": True}, {"include_zero_hop_seed": True},
    {"edge_match": {}}, {"source_node_match": {}}, {"destination_node_match": {}},
    {"source_node_query": "id == 0"}, {"destination_node_query": "id == 1"},
    {"edge_query": "eid == 0"}, {"target_wave_front": "placeholder"},
    {"engine": "pandas"}, {"engine": "cudf"}, {"engine": "polars-gpu"}, {"hops": None}, {"hops": 0},
])
def test_unsupported_opt_in_declines_before_collection(
    tmp_path: Path, frames: tuple["pl.DataFrame", "pl.DataFrame"], monkeypatch: pytest.MonkeyPatch,
    case: dict[str, object],
) -> None:
    nodes, edges = frames
    g = _scan_graph(tmp_path, nodes, edges)

    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("unsupported opt-in query should decline before collecting")

    monkeypatch.setattr(pl.LazyFrame, "collect", unexpected)
    with pytest.raises(NotImplementedError, match="Parquet hop"):
        g.hop(nodes.head(1), limits=HopLimits(), **case)


def test_missing_seeds_and_existing_reverse_route(tmp_path: Path, frames: tuple["pl.DataFrame", "pl.DataFrame"]) -> None:
    from polars.testing import assert_frame_equal

    nodes, edges = frames
    g = _scan_graph(tmp_path, nodes, edges)
    with pytest.raises(NotImplementedError, match="explicit seeds"):
        g.hop(limits=HopLimits())
    expected = _graph(nodes, edges).hop(nodes.head(1), direction="reverse", engine="polars")
    actual = g.hop(nodes.head(1), direction="reverse", engine="polars")
    assert_frame_equal(actual._nodes.sort("id"), expected._nodes.sort("id"))
    assert_frame_equal(actual._edges.sort("eid"), expected._edges.sort("eid"))


@pytest.mark.parametrize("limit, value, hops", [
    ("max_nodes", 1, 1), ("max_edges", 2, 1), ("max_edges", 4, 2),
    ("max_hops", 1, 2), ("max_result_bytes", 1, 1),
])
def test_decline_result_instead_of_truncating(
    tmp_path: Path, frames: tuple["pl.DataFrame", "pl.DataFrame"], limit: str, value: int, hops: int,
) -> None:
    nodes, edges = frames
    g = _scan_graph(tmp_path, nodes, edges)
    with pytest.raises(HopLimitError, match=limit):
        g.hop(nodes.head(1), hops=hops, limits=HopLimits(**{limit: value}))
    assert isinstance(g._edges, pl.LazyFrame) and isinstance(g._nodes, pl.LazyFrame)


@pytest.mark.parametrize("kind", ["duplicate_node", "duplicate_edge", "duplicate_matched_edge", "null_edge", "seed_dtype", "edge_binding"])
def test_identity_contract(tmp_path: Path, frames: tuple["pl.DataFrame", "pl.DataFrame"], kind: str) -> None:
    nodes, edges = frames
    starts = nodes.head(1)
    if kind == "duplicate_node":
        nodes = pl.concat([nodes, nodes.slice(1, 1)])
    if kind == "duplicate_edge":
        edges = edges.with_columns(pl.when(pl.col("eid") == 14).then(0).otherwise(pl.col("eid")).alias("eid"))
    if kind == "duplicate_matched_edge":
        edges = edges.with_columns(pl.when(pl.col("eid") == 1).then(0).otherwise(pl.col("eid")).alias("eid"))
    if kind == "null_edge":
        edges = edges.with_columns(pl.when(pl.col("eid") == 0).then(None).otherwise(pl.col("eid")).alias("eid"))
    if kind == "seed_dtype":
        starts = starts.with_columns(pl.col("id").cast(pl.Int32))
    g = _scan_graph(tmp_path, nodes, edges)
    if kind == "edge_binding":
        g = _graph(g._nodes, g._edges.drop("eid"))
    with pytest.raises((ValueError, HopLimitError), match="Parquet hop"):
        g.hop(starts, limits=HopLimits())


@pytest.mark.parametrize("limit_stage", ["before_scan", "during_rehydration", "timeout"])
def test_cancellation_and_timeout(
    tmp_path: Path, frames: tuple["pl.DataFrame", "pl.DataFrame"], monkeypatch: pytest.MonkeyPatch,
    limit_stage: str,
) -> None:
    nodes, edges = frames
    g = _scan_graph(tmp_path, nodes, edges)
    event = Event()
    original_collect = pl.LazyFrame.collect

    def collect(frame: "pl.LazyFrame", *args: object, **kwargs: object) -> "pl.DataFrame":
        result = original_collect(frame, *args, **kwargs)
        if "Parquet SCAN" in frame.explain() and "PROJECT */" in frame.explain():
            event.set()
        return result

    if limit_stage == "before_scan":
        event.set()
    monkeypatch.setattr(pl.LazyFrame, "collect", collect)
    if limit_stage == "timeout":
        times = iter([0.0, 0.0, 1.0])
        monkeypatch.setattr(hop_parquet, "monotonic", lambda: next(times))
        with pytest.raises(HopLimitError, match="timeout_seconds"):
            g.hop(nodes.head(1), limits=HopLimits(cancel_event=event, timeout_seconds=0.5))
    else:
        with pytest.raises(CancelledError):
            g.hop(nodes.head(1), limits=HopLimits(cancel_event=event))
    assert isinstance(g._edges, pl.LazyFrame) and isinstance(g._nodes, pl.LazyFrame)


def test_scan_failure_surfaces_without_a_partial_result(tmp_path: Path, frames: tuple["pl.DataFrame", "pl.DataFrame"]) -> None:
    nodes, edges = frames
    g = _scan_graph(tmp_path, nodes, edges)
    (tmp_path / "edges.parquet").unlink()
    with pytest.raises(FileNotFoundError):
        g.hop(nodes.head(1), limits=HopLimits())
    assert isinstance(g._edges, pl.LazyFrame)


@pytest.mark.parametrize("options", [
    {"max_nodes": 0}, {"max_edges": -1}, {"max_hops": True}, {"max_result_bytes": 0},
    {"timeout_seconds": 0.0}, {"timeout_seconds": float("inf")}, {"timeout_seconds": True},
])
def test_invalid_limits(options: dict[str, int | float]) -> None:
    with pytest.raises(ValueError, match="positive"):
        HopLimits(**options)


def test_cancel_event_requires_threading_event() -> None:
    with pytest.raises(TypeError, match="cancel_event must be a threading.Event"):
        HopLimits(cancel_event=123)


def test_invalid_limits_type_takes_precedence_over_unsupported_options(
    frames: tuple["pl.DataFrame", "pl.DataFrame"],
) -> None:
    graph = _graph(*frames)
    with pytest.raises(TypeError, match="limits must be a HopLimits instance"):
        graph.hop(frames[0].head(1), limits={}, direction="reverse", engine="pandas")


def test_index_policies_decline(tmp_path: Path, frames: tuple["pl.DataFrame", "pl.DataFrame"]) -> None:
    nodes, edges = frames
    graph = _scan_graph(tmp_path, nodes, edges)
    for policy in ("auto", "force"):
        with pytest.raises(NotImplementedError, match="without resident indexes"):
            with_index_policy(graph, policy).hop(nodes.head(1), limits=HopLimits())

    indexed = _graph(nodes, edges).gfql_index_edges(direction="forward", engine="polars")
    with pytest.raises(NotImplementedError, match="without resident indexes"):
        indexed.hop(nodes.head(1), limits=HopLimits())
    assert indexed.hop(nodes.head(1), engine="polars")._edges.height == 3


def test_exact_limits_succeed(tmp_path: Path, frames: tuple["pl.DataFrame", "pl.DataFrame"]) -> None:
    nodes, edges = frames
    graph = _scan_graph(tmp_path, nodes, edges)
    result = graph.hop(nodes.head(1), limits=HopLimits(max_nodes=2, max_edges=3, max_hops=1))
    assert result._nodes.height == 2 and result._edges.height == 3


@pytest.mark.parametrize("property_table", ["nodes", "edges"])
def test_result_byte_limit_after_wide_property_collection(tmp_path: Path, property_table: str) -> None:
    from polars.testing import assert_frame_equal

    nodes = pl.DataFrame({"id": [1, 2], "label": [None, "x"]})
    edges = pl.DataFrame({"eid": [100], "src": [1], "dst": [2]})
    payload = "wide" * (256 * 1024)
    if property_table == "nodes":
        nodes = nodes.with_columns(pl.Series("payload", [payload, None]))
    else:
        edges = edges.with_columns(pl.lit(payload).alias("payload"))
    starts = nodes.head(1).select("id")
    graph = _scan_graph(tmp_path, nodes, edges)
    with pytest.raises(HopLimitError, match=f"max_result_bytes in {property_table[:-1]} rehydration"):
        graph.hop(starts, limits=HopLimits(max_result_bytes=1024))

    expected = _graph(nodes, edges).hop(starts, engine="polars")
    exact_bytes = expected._nodes.estimated_size() + expected._edges.estimated_size()
    actual = graph.hop(starts, limits=HopLimits(max_result_bytes=exact_bytes))
    assert_frame_equal(actual._nodes.sort("id"), expected._nodes.sort("id"))
    assert_frame_equal(actual._edges, expected._edges)


def test_high_degree_missing_endpoints_still_count_toward_candidate_limit(tmp_path: Path) -> None:
    from polars.testing import assert_frame_equal

    nodes = pl.DataFrame({"id": [0, 1]})
    size = 4096
    edges = pl.DataFrame({"eid": range(size), "src": [0] * size, "dst": range(1, size + 1)})
    graph = _scan_graph(tmp_path, nodes, edges)
    starts = nodes.head(1)
    with pytest.raises(HopLimitError, match="max_edges in frontier scan"):
        graph.hop(starts, limits=HopLimits(max_edges=size - 1, max_nodes=2))
    expected = _graph(nodes, edges).hop(starts, engine="polars")
    actual = graph.hop(starts, limits=HopLimits(max_edges=size, max_nodes=2))
    assert_frame_equal(actual._nodes.sort("id"), expected._nodes.sort("id"))
    assert_frame_equal(actual._edges, expected._edges)


def test_seed_limit_counts_rows_before_deduplication(tmp_path: Path, frames: tuple["pl.DataFrame", "pl.DataFrame"]) -> None:
    graph = _scan_graph(tmp_path, *frames)
    starts = pl.DataFrame({"id": [0, 0, 0]})
    with pytest.raises(HopLimitError, match="seeds exceeded max_nodes"):
        graph.hop(starts, limits=HopLimits(max_nodes=2))


@pytest.mark.parametrize("limit", ["max_nodes", "max_edges"])
def test_row_limit_reserves_probe_slot(
    tmp_path: Path, frames: tuple["pl.DataFrame", "pl.DataFrame"], limit: str,
) -> None:
    graph = _scan_graph(tmp_path, *frames)
    max_slice = (1 << 32) - 1 if pl.get_index_type() == pl.UInt32 else (1 << 63) - 1
    with pytest.raises(ValueError, match="max_nodes and max_edges"):
        graph.hop(frames[0].head(1), limits=HopLimits(**{limit: max_slice}))


def test_schema_timeout_stops_before_second_schema_read(
    tmp_path: Path, frames: tuple["pl.DataFrame", "pl.DataFrame"], monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = _scan_graph(tmp_path, *frames)
    original_schema = pl.LazyFrame.collect_schema
    schema_reads = []

    def schema(frame: "pl.LazyFrame") -> "pl.Schema":
        schema_reads.append(frame)
        return original_schema(frame)

    monkeypatch.setattr(pl.LazyFrame, "collect_schema", schema)
    times = iter([0., 0., 1.])
    monkeypatch.setattr(hop_parquet, "monotonic", lambda: next(times))
    with pytest.raises(HopLimitError, match="timeout_seconds"):
        graph.hop(frames[0].head(1), limits=HopLimits(timeout_seconds=0.5))
    assert len(schema_reads) == 1 and schema_reads[0] is graph._nodes


def test_rehydration_rejects_a_missing_selected_identity(
    tmp_path: Path, frames: tuple["pl.DataFrame", "pl.DataFrame"], monkeypatch: pytest.MonkeyPatch,
) -> None:
    nodes, edges = frames
    graph = _scan_graph(tmp_path, nodes, edges)
    changed_edges = tmp_path / "replacement.parquet"
    edges.filter(pl.col("eid") != 0).write_parquet(changed_edges)
    original_rehydrate = hop_parquet._rehydrate

    def rehydrate(
        source: "pl.LazyFrame", schema: "pl.Schema", key: str, ids: "pl.Series",
        limits: HopLimits, deadline: float,
    ) -> "pl.DataFrame":
        # Reopen the new snapshot so stale reader metadata cannot mask the identity check.
        if key == "eid":
            source = pl.scan_parquet(changed_edges)
        return original_rehydrate(source, schema, key, ids, limits, deadline)

    monkeypatch.setattr(hop_parquet, "_rehydrate", rehydrate)
    with pytest.raises(ValueError, match="stable, unique identities"):
        graph.hop(nodes.head(1), limits=HopLimits())
    assert isinstance(graph._nodes, pl.LazyFrame) and isinstance(graph._edges, pl.LazyFrame)


@pytest.mark.parametrize("dtype,values", [
    ("Int32", []), ("Int64", [None]), ("Int64", [-(2**63), None, 2**63 - 1]),
    ("UInt32", [0, 2**32 - 1]), ("UInt64", [0, 2**64 - 1]),
])
def test_frontier_predicate_empty_null_and_extremes(dtype: str, values: list[int | None]) -> None:
    key_type = getattr(pl, dtype)
    ids = pl.Series("id", values, dtype=key_type)
    expr = hop_parquet._frontier_predicate("src", ids)
    non_null = [v for v in values if v is not None]
    sample = pl.DataFrame({"src": pl.Series("src", [0, *non_null, None], dtype=key_type)})
    actual = sample.filter(expr)
    expected = sample.filter(hop_parquet._range_membership("src", ids))
    assert actual["src"].to_list() == expected["src"].to_list()


@pytest.mark.parametrize("n_seeds", [2, 16, 17])
def test_sparse_frontier_clustered_multi_row_group_parity(tmp_path: Path, n_seeds: int) -> None:
    from polars.testing import assert_frame_equal

    # 16 sorted clusters (1 row group per cluster of 10 nodes) with distant seeds across ends
    n_nodes = 160
    nodes = pl.DataFrame({"id": pl.Series(range(n_nodes), dtype=pl.Int64), "grp": [i // 10 for i in range(n_nodes)]})
    edges = pl.DataFrame({
        "eid": pl.Series(range(n_nodes), dtype=pl.Int64),
        "src": pl.Series(range(n_nodes), dtype=pl.Int64),
        "dst": pl.Series([(i // 10) * 10 + ((i + 1) % 10) for i in range(n_nodes)], dtype=pl.Int64),
    })
    node_path, edge_path = tmp_path / "nodes.parquet", tmp_path / "edges.parquet"
    nodes.write_parquet(node_path, row_group_size=10)
    edges.write_parquet(edge_path, row_group_size=10)
    seeds_list = [0, n_nodes - 1] if n_seeds == 2 else [0, *range(1, n_seeds - 1), n_nodes - 1]
    starts = pl.DataFrame({"id": pl.Series(seeds_list, dtype=pl.Int64)})
    lazy_g = _graph(pl.scan_parquet(node_path), pl.scan_parquet(edge_path))
    actual = lazy_g.hop(starts, hops=1, limits=HopLimits())
    expected = _graph(nodes, edges).hop(starts, hops=1, engine="polars")
    assert_frame_equal(actual._nodes.sort("id"), expected._nodes.sort("id"))
    assert_frame_equal(actual._edges.sort("eid"), expected._edges.sort("eid"))


@pytest.mark.parametrize("role", ["node", "edge"])
@pytest.mark.parametrize("colname,decoy", [
    pytest.param(r"^(?:\^.*|s)$", [0, 8, 8], id="ambiguous-regex"),
    pytest.param("^unbound$", [0, 8, 8], id="unmatched-regex"),
    pytest.param("*", [0, 8, 8], id="wildcard"),
    pytest.param("^s$", [False, False, False], id="different-dtype-regex"),
])
@pytest.mark.parametrize("frontier_size", [1, 16, 17])
def test_parquet_hop_node_and_edge_selectors_match_range_membership(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, role: str, colname: str,
    decoy: list[int] | list[bool], frontier_size: int,
) -> None:
    seeds = [0, *range(100, 99 + frontier_size)]
    if role == "node":
        nodes = pl.DataFrame({colname: [*seeds, 1, 2, 8], "s": [decoy[0]] * (len(seeds) + 3)})
        edges = pl.DataFrame({"src": [8, 0, 8], "dst": [2, 1, 1], "eid": [30, 20, 10]})
        n_col, e_col, seed_df = colname, "eid", pl.DataFrame({colname: seeds})
    else:
        nodes = pl.DataFrame({"id": [*seeds, 1, 2, 8]})
        edges = pl.DataFrame({"src": [8, 0, 8], "dst": [2, 1, 1], colname: [30, 20, 10], "s": decoy})
        n_col, e_col, seed_df = "id", colname, pl.DataFrame({"id": seeds})
    node_path, edge_path = tmp_path / "nodes.parquet", tmp_path / "edges.parquet"
    nodes.write_parquet(node_path, row_group_size=1)
    edges.write_parquet(edge_path, row_group_size=1)
    graph = graphistry.nodes(pl.scan_parquet(node_path), n_col).edges(
        pl.scan_parquet(edge_path), "src", "dst", e_col,
    )
    with pytest.raises(Exception) as sparse_exc:
        graph.hop(seed_df, limits=HopLimits())
    monkeypatch.setattr(hop_parquet, "_scan_membership", hop_parquet._range_membership)
    with pytest.raises(type(sparse_exc.value)):
        graph.hop(seed_df, limits=HopLimits())


@pytest.mark.parametrize("dtype_name,extrema", [
    ("Int32", [-(2**31), -100, -1, 0, 1, 100, 2**31 - 1]),
    ("Int64", [-(2**63), -(2**40), -1, 0, 1, 2**40, 2**63 - 1]),
    ("UInt32", [0, 1, 100, 2**31, 2**32 - 2, 2**32 - 1]),
    ("UInt64", [0, 1, 2**32, 2**63 - 1, 2**63, 2**64 - 2, 2**64 - 1]),
])
def test_sparse_extremes_multi_row_group_and_explicit_polars_engine(
    tmp_path: Path, dtype_name: str, extrema: list[int],
) -> None:
    from polars.testing import assert_frame_equal

    dt = getattr(pl, dtype_name)
    all_ids = sorted(set(extrema + list(range(10, 35))))
    nodes = pl.DataFrame({"id": pl.Series(all_ids, dtype=dt), "v": list(range(len(all_ids)))})
    edges = pl.DataFrame({
        "src": pl.Series(all_ids, dtype=dt),
        "dst": pl.Series(all_ids[1:] + all_ids[:1], dtype=dt),
        "eid": pl.Series(all_ids, dtype=dt),
    })
    node_path, edge_path = tmp_path / "nodes.parquet", tmp_path / "edges.parquet"
    nodes.write_parquet(node_path, row_group_size=2)
    edges.write_parquet(edge_path, row_group_size=2)
    lazy_g = _graph(pl.scan_parquet(node_path), pl.scan_parquet(edge_path))
    eager_g = _graph(nodes, edges)
    for seed_list in ([all_ids[0], all_ids[-1]], all_ids[:16], all_ids[:17]):
        starts = pl.DataFrame({"id": pl.Series(seed_list, dtype=dt)})
        for hops in (1, 2):
            actual = lazy_g.hop(starts, hops=hops, engine="polars", limits=HopLimits())
            expected = eager_g.hop(starts, hops=hops, engine="polars")
            assert_frame_equal(actual._nodes.sort("id"), expected._nodes.sort("id"))
            assert_frame_equal(actual._edges.sort("eid"), expected._edges.sort("eid"))


def test_sparse_multifile_nulls_and_nan_parity(tmp_path: Path) -> None:
    from polars.testing import assert_frame_equal

    nodes = pl.DataFrame({
        "id": pl.Series(list(range(40)), dtype=pl.Int64),
        "val": [float("nan") if i % 5 == 0 else (None if i % 7 == 0 else float(i)) for i in range(40)],
    })
    edges = pl.DataFrame({
        "src": pl.Series([None if i % 9 == 0 else i for i in range(40)], dtype=pl.Int64),
        "dst": pl.Series([None if i % 11 == 0 else (i + 1) % 40 for i in range(40)], dtype=pl.Int64),
        "eid": pl.Series(list(range(100, 140)), dtype=pl.Int64),
        "w": [float("nan") if i % 4 == 0 else float(i) for i in range(40)],
    })
    node_path = tmp_path / "nodes.parquet"
    edge_z, edge_a = tmp_path / "z.parquet", tmp_path / "a.parquet"
    nodes.write_parquet(node_path, row_group_size=3)
    edges.slice(0, 20).write_parquet(edge_z, row_group_size=3)
    edges.slice(20, 20).write_parquet(edge_a, row_group_size=3)
    lazy_g = _graph(pl.scan_parquet(node_path), pl.scan_parquet([edge_z, edge_a]))
    eager_g = _graph(nodes, edges)
    for seed_list in ([], [None], [999], [0, 39], list(range(16)), list(range(17)), [0, 0, None, 39, 999]):
        starts = pl.DataFrame({"id": pl.Series(seed_list, dtype=pl.Int64)})
        for hops in (1, 2, 3):
            actual = lazy_g.hop(starts, hops=hops, engine="polars", limits=HopLimits())
            expected = eager_g.hop(starts, hops=hops, engine="polars")
            assert_frame_equal(actual._nodes.sort("id"), expected._nodes.sort("id"))
            assert_frame_equal(actual._edges.sort("eid"), expected._edges.sort("eid"))
