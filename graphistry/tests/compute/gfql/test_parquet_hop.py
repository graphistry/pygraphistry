from __future__ import annotations

import importlib.util
import re
from concurrent.futures import CancelledError
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, Optional
from unittest.mock import patch

import pytest
from packaging.version import Version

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


@pytest.mark.parametrize("frontier_size", [1, 15, 16, 17])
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
    limits = HopLimits(max_nodes=32, max_edges=32)
    original_collect = pl.LazyFrame.collect
    plans: list[str] = []

    def collect(frame: "pl.LazyFrame", *args: object, **kwargs: object) -> "pl.DataFrame":
        # Eager Polars methods also use LazyFrame.collect internally.
        plan = frame.explain()
        if "Parquet SCAN" in plan:
            plans.append(plan)
            assert "SELECTION:" in plan
            bound = re.search(r"SLICE\[offset: 0, len: (\d+)\]", frame.explain(optimized=False))
            assert bound and int(bound[1]) <= max(limits.max_nodes, limits.max_edges) + 1
            assert kwargs["engine"] == "streaming"
        return original_collect(frame, *args, **kwargs)

    monkeypatch.setattr(pl.LazyFrame, "collect", collect)
    result = g.hop(starts, hops=1, limits=limits)
    assert result._edges["eid"].to_list() == [0, 1, 2, *range(16, 16 + frontier_size - 1)]
    selections = [line for plan in plans for line in plan.splitlines() if "SELECTION:" in line]
    adjacency = [line for line in selections if 'col("src")' in line and 'col("dst").is_not_null()' in line]
    assert adjacency
    for predicate in adjacency:
        if Version(pl.__version__) >= Version("2.1.0") and frontier_size <= 16:
            assert "==" in predicate and "is_in" not in predicate
        else:
            assert "is_between" in predicate and "is_in" in predicate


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


@pytest.mark.parametrize("kind", [
    "duplicate_node", "duplicate_matched_edge", "duplicate_unmatched_sibling_edge", "null_edge", "seed_dtype", "edge_binding",
])
def test_identity_contract(tmp_path: Path, frames: tuple["pl.DataFrame", "pl.DataFrame"], kind: str) -> None:
    nodes, edges = frames
    starts = nodes.head(1)
    if kind == "duplicate_node":
        nodes = pl.concat([nodes, nodes.slice(1, 1)])
    if kind == "duplicate_unmatched_sibling_edge":
        edges = pl.concat([edges, pl.DataFrame({"eid": [0], "src": [0], "dst": [None], "property": ["dangling"]})])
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


@pytest.mark.parametrize("dst", [99, None])
def test_duplicate_edge_identity_on_expanded_source_without_returned_edges(tmp_path: Path, dst: Optional[int]) -> None:
    nodes = pl.DataFrame({"id": [0, 1, 2]})
    edges = pl.DataFrame({"eid": [0, 0], "src": [0, 1], "dst": [1, dst], "property": ["real", "decoy"]})
    g = _scan_graph(tmp_path, nodes, edges)
    assert g.hop(nodes.head(1), hops=1, limits=HopLimits())._edges["property"].to_list() == ["real"]
    with pytest.raises((ValueError, HopLimitError), match="Parquet hop"):
        g.hop(nodes.head(1), hops=2, limits=HopLimits())


def _interleaved_edge_files(tmp_path: Path, edges: "pl.DataFrame", files: int = 3) -> "pl.LazyFrame":
    paths = []
    for part in range(files):
        paths.append(tmp_path / f"edges-{part}.parquet")
        edges.filter(pl.col("eid") % files == part).sort("src").write_parquet(paths[-1], row_group_size=2)
    return pl.scan_parquet(paths)


@pytest.mark.parametrize("hops", [1, 2, 4])
def test_edge_rehydration_scans_only_traversed_sources(
    tmp_path: Path, frames: tuple["pl.DataFrame", "pl.DataFrame"], monkeypatch: pytest.MonkeyPatch, hops: int,
) -> None:
    from polars.testing import assert_frame_equal

    nodes, edges = frames
    edges = edges.filter(pl.col("src").is_not_null())
    nodes.write_parquet(tmp_path / "nodes.parquet", row_group_size=2)
    graph = _graph(pl.scan_parquet(tmp_path / "nodes.parquet"), _interleaved_edge_files(tmp_path, edges))
    expected = _graph(nodes, edges).hop(nodes.head(1), hops=hops, engine="polars")
    original_collect = pl.LazyFrame.collect
    selections: list[str] = []

    def collect(frame: "pl.LazyFrame", *args: object, **kwargs: object) -> "pl.DataFrame":
        selections.extend(line for line in frame.explain().splitlines() if "SELECTION:" in line)
        return original_collect(frame, *args, **kwargs)

    monkeypatch.setattr(pl.LazyFrame, "collect", collect)
    result = graph.hop(nodes.head(1), hops=hops, limits=HopLimits())
    monkeypatch.undo()
    assert expected._edges.height == {1: 3, 2: 5, 4: 12}[hops]
    assert_frame_equal(result._edges.sort("eid"), expected._edges.sort("eid"))
    assert_frame_equal(result._nodes.sort("id"), expected._nodes.sort("id"))
    by_edge_identity = [line for line in selections if 'col("eid")' in line]
    assert by_edge_identity and all('col("src")' in line for line in by_edge_identity)


@pytest.mark.parametrize("hops", [1, 2])
def test_duplicate_edge_identity_outside_traversal_returns_traversed_rows(
    tmp_path: Path, frames: tuple["pl.DataFrame", "pl.DataFrame"], hops: int,
) -> None:
    from polars.testing import assert_frame_equal

    nodes, edges = frames
    untraversed = pl.DataFrame({"eid": [0, 3], "src": [6, 6], "dst": [6, 0], "property": ["decoy A", "decoy B"]})
    expected = _graph(nodes, edges).hop(nodes.head(1), hops=hops, engine="polars")
    result = _scan_graph(tmp_path, nodes, pl.concat([edges, untraversed])).hop(nodes.head(1), hops=hops, limits=HopLimits())
    assert expected._edges.height == {1: 3, 2: 5}[hops]
    assert_frame_equal(result._edges.sort("eid"), expected._edges.sort("eid"))
    assert_frame_equal(result._nodes.sort("id"), expected._nodes.sort("id"))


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
        limits: HopLimits, deadline: float, scalar_ids: bool = False, *, gpu: bool = False,
    ) -> "pl.DataFrame":
        # Reopen the new snapshot so stale reader metadata cannot mask the identity check.
        if key == "eid":
            source = pl.scan_parquet(changed_edges)
        return original_rehydrate(source, schema, key, ids, limits, deadline, scalar_ids, gpu=gpu)

    monkeypatch.setattr(hop_parquet, "_rehydrate", rehydrate)
    with pytest.raises(ValueError, match="stable, unique identities"):
        graph.hop(nodes.head(1), limits=HopLimits())
    assert isinstance(graph._nodes, pl.LazyFrame) and isinstance(graph._edges, pl.LazyFrame)


def test_polars_gpu_parquet_requires_explicit_opt_in(
    tmp_path: Path, frames: tuple["pl.DataFrame", "pl.DataFrame"],
) -> None:
    nodes, edges = frames
    graph = _scan_graph(tmp_path, nodes, edges)
    with pytest.raises(NotImplementedError, match=r"HopLimits\(enable_gpu=True\)"):
        graph.hop(nodes.head(1), engine="polars-gpu", limits=HopLimits())


def test_polars_gpu_parquet_declines_when_cudf_polars_is_missing(
    tmp_path: Path, frames: tuple["pl.DataFrame", "pl.DataFrame"], monkeypatch: pytest.MonkeyPatch,
) -> None:
    from importlib.machinery import ModuleSpec

    nodes, edges = frames
    graph = _scan_graph(tmp_path, nodes, edges)
    real_find_spec = importlib.util.find_spec

    def find_spec(name: str, package: str | None = None) -> ModuleSpec | None:
        if name == "cudf_polars":
            return None
        return real_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    with pytest.raises(ImportError, match="requires the RAPIDS cudf_polars stack"):
        graph.hop(nodes.head(1), engine="polars-gpu", limits=HopLimits(enable_gpu=True))


def test_polars_gpu_parquet_does_not_fallback_after_gpu_collect_failure(
    tmp_path: Path, frames: tuple["pl.DataFrame", "pl.DataFrame"], monkeypatch: pytest.MonkeyPatch,
) -> None:
    from importlib.machinery import ModuleSpec

    nodes, edges = frames
    graph = _scan_graph(tmp_path, nodes, edges)
    real_find_spec = importlib.util.find_spec

    def find_spec(name: str, package: str | None = None) -> ModuleSpec | None:
        if name == "cudf_polars":
            return ModuleSpec("cudf_polars", loader=None)
        return real_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    gpu_collects: list[object] = []
    original_collect = pl.LazyFrame.collect

    def collect(frame: "pl.LazyFrame", *args: object, **kwargs: object) -> "pl.DataFrame":
        engine = kwargs.get("engine")
        plan = frame.explain()
        if isinstance(engine, pl.GPUEngine) and "Parquet SCAN" in plan:
            gpu_collects.append(engine)
            raise RuntimeError("GPU plan sentinel")
        if "Parquet SCAN" in plan:
            pytest.fail("GPU failure must not retry a Parquet scan with a CPU collector")
        return original_collect(frame, *args, **kwargs)

    monkeypatch.setattr(pl.LazyFrame, "collect", collect)
    with pytest.raises(NotImplementedError, match="not fully GPU-executable") as error:
        graph.hop(nodes.head(1), engine="polars-gpu", limits=HopLimits(enable_gpu=True))
    assert len(gpu_collects) == 1
    assert isinstance(error.value.__cause__, RuntimeError)
    assert str(error.value.__cause__) == "GPU plan sentinel"


def test_gpu_literal_parquet_membership_matches_cpu(
    tmp_path: Path, frames: tuple["pl.DataFrame", "pl.DataFrame"],
) -> None:
    from polars.testing import assert_frame_equal

    _, edges = frames
    path = tmp_path / "edges.parquet"
    edges.write_parquet(path)
    scan = pl.scan_parquet(path)
    ids = pl.Series("src", [0, 3], dtype=pl.Int64)
    cpu = scan.filter(hop_parquet._scan_membership("src", ids)).collect().sort("eid")
    candidate = scan.filter(hop_parquet._scan_membership("src", ids, gpu_literal=True)).collect().sort("eid")
    assert_frame_equal(candidate, cpu)


def _polars_gpu_probe_error() -> str | None:
    try:
        pl.DataFrame({"value": [1]}).lazy().select(pl.col("value")).collect(
            engine=pl.GPUEngine(raise_on_fail=True),
        )
    except ImportError as error:
        return f"{type(error).__name__}: {error}"
    except Exception as error:
        raise RuntimeError(f"unexpected polars-gpu probe failure: {type(error).__name__}: {error}") from error
    return None


@pytest.fixture
def polars_gpu_available():
    error = _polars_gpu_probe_error()
    if error is not None:
        pytest.skip(f"polars-gpu unavailable: {error}")


def test_polars_gpu_parquet_hop_engages_and_matches_cpu(
    tmp_path: Path, frames: tuple["pl.DataFrame", "pl.DataFrame"], monkeypatch: pytest.MonkeyPatch,
    polars_gpu_available: None,
) -> None:
    from polars.testing import assert_frame_equal

    nodes, edges = frames
    graph = _scan_graph(tmp_path, nodes, edges)
    starts = nodes.filter(pl.col("id").is_in([0, 6]))
    limits = HopLimits(max_nodes=32, max_edges=32, enable_gpu=True)
    cpu = graph.hop(starts, hops=2, engine="polars", limits=limits)
    original_collect = pl.LazyFrame.collect
    gpu_parquet_scans: list[str] = []

    def collect(frame: "pl.LazyFrame", *args: object, **kwargs: object) -> "pl.DataFrame":
        engine = kwargs.get("engine")
        plan = frame.explain()
        if isinstance(engine, pl.GPUEngine) and "Parquet SCAN" in plan:
            gpu_parquet_scans.append(plan)
        return original_collect(frame, *args, **kwargs)

    monkeypatch.setattr(pl.LazyFrame, "collect", collect)
    try:
        gpu = graph.hop(starts, hops=2, engine="polars-gpu", limits=limits)
    except NotImplementedError as error:
        cause = error.__cause__
        rejected_node = f"{type(cause).__name__}: {cause}" if cause is not None else "no chained GPU cause"
        pytest.fail(
            "polars-gpu declined the bounded Parquet hop; rejected plan node/reason: "
            f"{rejected_node}\nEdge scan plan:\n{graph._edges.explain()}"
        )
    assert cpu._nodes.height > 0 and cpu._edges.height > 0
    assert gpu._nodes.height > 0 and gpu._edges.height > 0
    assert gpu_parquet_scans, "polars-gpu returned rows without collecting a Parquet hop scan"
    assert 6 not in cpu._nodes["id"].to_list()
    assert any("SELECTION:" in plan and "is_between" in plan for plan in gpu_parquet_scans)
    assert_frame_equal(gpu._nodes.sort("id"), cpu._nodes.sort("id"))
    assert_frame_equal(gpu._edges.sort("eid"), cpu._edges.sort("eid"))


@pytest.mark.parametrize("frontier_size", [16_384, 16_385])
def test_polars_gpu_membership_cutoff_matches_cpu(
    tmp_path: Path, frontier_size: int,
    polars_gpu_available: None,
) -> None:
    from polars.testing import assert_frame_equal

    nodes = pl.DataFrame({"id": pl.int_range(0, frontier_size + 1, dtype=pl.Int64, eager=True)})
    edges = pl.DataFrame({
        "src": pl.int_range(0, frontier_size, dtype=pl.Int64, eager=True),
        "dst": pl.int_range(1, frontier_size + 1, dtype=pl.Int64, eager=True),
        "eid": pl.int_range(0, frontier_size, dtype=pl.Int64, eager=True),
    })
    node_path, edge_path = tmp_path / "cutoff-nodes.parquet", tmp_path / "cutoff-edges.parquet"
    nodes.write_parquet(node_path)
    edges.write_parquet(edge_path)
    graph = graphistry.nodes(pl.scan_parquet(node_path), "id").edges(
        pl.scan_parquet(edge_path), "src", "dst", edge="eid"
    )
    seeds = nodes.head(frontier_size)
    limits = HopLimits(max_nodes=frontier_size + 1, max_edges=frontier_size + 1, enable_gpu=True)
    cpu = graph.hop(seeds, hops=1, engine="polars", limits=limits)
    gpu = graph.hop(seeds, hops=1, engine="polars-gpu", limits=limits)
    assert_frame_equal(gpu._nodes.sort("id"), cpu._nodes.sort("id"))
    assert_frame_equal(gpu._edges.sort("eid"), cpu._edges.sort("eid"))


def test_polars_gpu_parquet_high_ids_and_dangling_matches_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, polars_gpu_available: None,
) -> None:
    from polars.testing import assert_frame_equal

    high = 2**64 - 1
    nodes = pl.DataFrame({"id": pl.Series([0, high], dtype=pl.UInt64)})
    edges = pl.DataFrame({
        "eid": pl.Series([0, 1, 999_999], dtype=pl.UInt64),
        "src": pl.Series([0, 0, 0], dtype=pl.UInt64),
        "dst": pl.Series([high, high, 999_999], dtype=pl.UInt64),
        "property": ["first", "second", "dangling"],
    })
    graph = _scan_graph(tmp_path, nodes, edges)
    starts = nodes.head(1)
    limits = HopLimits(enable_gpu=True)
    original_collect = pl.LazyFrame.collect
    cpu_parquet_scans: list[str] = []
    gpu_parquet_scans: list[str] = []

    def collect(frame: "pl.LazyFrame", *args: object, **kwargs: object) -> "pl.DataFrame":
        engine = kwargs.get("engine")
        plan = frame.explain()
        if "Parquet SCAN" in plan:
            (gpu_parquet_scans if isinstance(engine, pl.GPUEngine) else cpu_parquet_scans).append(plan)
        return original_collect(frame, *args, **kwargs)

    monkeypatch.setattr(pl.LazyFrame, "collect", collect)
    cpu = graph.hop(starts, hops=1, engine="polars", limits=limits)
    gpu = graph.hop(starts, hops=1, engine="polars-gpu", limits=limits)
    assert cpu._nodes.height == gpu._nodes.height == 2
    assert cpu._edges.height == gpu._edges.height == 2
    assert 999_999 not in cpu._edges["eid"].to_list()
    assert 999_999 not in gpu._edges["eid"].to_list()
    assert gpu_parquet_scans
    assert_frame_equal(gpu._nodes.sort("id"), cpu._nodes.sort("id"))
    assert_frame_equal(gpu._edges.sort("eid"), cpu._edges.sort("eid"))


def test_polars_gpu_duplicate_identity_declines_without_cpu_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, polars_gpu_available: None,
) -> None:
    high = 2**64 - 1
    nodes = pl.DataFrame({"id": pl.Series([0, high], dtype=pl.UInt64)})
    edges = pl.DataFrame({
        "eid": pl.Series([0, 0, 999_999], dtype=pl.UInt64),
        "src": pl.Series([0, 0, 0], dtype=pl.UInt64),
        "dst": pl.Series([high, high, high], dtype=pl.UInt64),
        "property": ["first", "duplicate", "dangling"],
    })
    graph = _scan_graph(tmp_path, nodes, edges)
    starts = nodes.head(1)
    limits = HopLimits(enable_gpu=True)
    original_collect = pl.LazyFrame.collect
    cpu_parquet_scans: list[str] = []
    gpu_parquet_scans: list[str] = []

    def collect(frame: "pl.LazyFrame", *args: object, **kwargs: object) -> "pl.DataFrame":
        engine = kwargs.get("engine")
        plan = frame.explain()
        if isinstance(engine, pl.GPUEngine):
            gpu_parquet_scans.append(plan)
        else:
            cpu_parquet_scans.append(plan)
        return original_collect(frame, *args, **kwargs)

    monkeypatch.setattr(pl.LazyFrame, "collect", collect)
    with pytest.raises(ValueError, match="identities") as cpu:
        graph.hop(starts, hops=1, engine="polars", limits=limits)
    with pytest.raises(ValueError, match="identities") as gpu:
        graph.hop(starts, hops=1, engine="polars-gpu", limits=limits)
    assert str(cpu.value) == str(gpu.value)
    assert gpu_parquet_scans and cpu_parquet_scans


def test_polars_gpu_multifile_hop_matches_cpu(
    tmp_path: Path, frames: tuple["pl.DataFrame", "pl.DataFrame"], polars_gpu_available: None,
) -> None:
    from polars.testing import assert_frame_equal

    nodes, edges = frames
    node_path = tmp_path / "nodes.parquet"
    edge_dir = tmp_path / "edges"
    edge_dir.mkdir()
    edge_paths = [edge_dir / "a.parquet", edge_dir / "b.parquet"]
    nodes.write_parquet(node_path)
    edges.head(8).write_parquet(edge_paths[0])
    edges.tail(8).write_parquet(edge_paths[1])
    graph = graphistry.nodes(pl.scan_parquet(node_path), "id").edges(
        pl.scan_parquet(edge_paths), "src", "dst", "eid",
    )
    starts = nodes.filter(pl.col("id").is_in([0, 4]))
    limits = HopLimits(max_nodes=32, max_edges=32, enable_gpu=True)
    cpu = graph.hop(starts, hops=2, engine="polars", limits=limits)
    original_collect = pl.LazyFrame.collect
    gpu_parquet_scans: list[str] = []

    def collect(frame: "pl.LazyFrame", *args: object, **kwargs: object) -> "pl.DataFrame":
        engine = kwargs.get("engine")
        plan = frame.explain()
        if isinstance(engine, pl.GPUEngine) and "Parquet SCAN" in plan:
            gpu_parquet_scans.append(plan)
        return original_collect(frame, *args, **kwargs)

    with patch.object(pl.LazyFrame, "collect", collect):
        gpu = graph.hop(starts, hops=2, engine="polars-gpu", limits=limits)
    assert cpu._nodes.height > 0 and cpu._edges.height > 0
    assert gpu._nodes.height > 0 and gpu._edges.height > 0
    assert gpu_parquet_scans
    assert_frame_equal(gpu._nodes.sort("id"), cpu._nodes.sort("id"))
    assert_frame_equal(gpu._edges.sort("eid"), cpu._edges.sort("eid"))


def test_hop_limits_reject_invalid_gpu_opt_in() -> None:
    with pytest.raises(TypeError, match="enable_gpu must be a bool"):
        HopLimits(enable_gpu="yes")


@pytest.mark.parametrize("dtype,values", [
    ("Int32", []), ("Int64", [None]), ("Int64", [-(2**63), None, 2**63 - 1]),
    ("UInt32", [0, 0, 2**32 - 1]), ("UInt64", [0, 2**64 - 1]),
])
def test_frontier_predicate_empty_null_and_extremes(dtype: str, values: list[int | None]) -> None:
    key_type = getattr(pl, dtype)
    ids = pl.Series("id", values, dtype=key_type)
    expr = hop_parquet._frontier_predicate("src", ids)
    non_null = [v for v in values if v is not None]
    sample = pl.DataFrame({"src": pl.Series("src", [0, *non_null, None], dtype=key_type)})
    actual = sample.filter(expr)
    expected = sample.filter(hop_parquet._scan_membership("src", ids))
    assert actual["src"].to_list() == expected["src"].to_list()


@pytest.mark.parametrize("version,uses_equality", [
    ("1.43.2", False), ("2.0.0", False), ("2.1.0", True), ("2.1.1", True),
])
def test_frontier_predicate_polars_version_floor(
    monkeypatch: pytest.MonkeyPatch, version: str, uses_equality: bool,
) -> None:
    monkeypatch.setattr(pl, "__version__", version)
    ids = pl.Series("src", [1, 5], dtype=pl.Int64)
    plan = pl.LazyFrame({"src": ids}).filter(hop_parquet._frontier_predicate("src", ids)).explain()
    if uses_equality:
        assert "==" in plan and "is_in" not in plan
    else:
        assert "is_in" in plan and "is_between" in plan


@pytest.mark.parametrize("hops", [1, 2, 3])
@pytest.mark.parametrize("cutoff,joins", [(0, True), (16_384, False)])
def test_large_id_sets_use_semi_join_with_same_result(
    tmp_path: Path, frames: tuple["pl.DataFrame", "pl.DataFrame"], monkeypatch: pytest.MonkeyPatch,
    hops: int, cutoff: int, joins: bool,
) -> None:
    from polars.testing import assert_frame_equal

    g = _scan_graph(tmp_path, *frames)
    starts = pl.DataFrame({"id": [0, 5]})
    expected = g.hop(starts, hops=hops, limits=HopLimits())
    monkeypatch.setattr(hop_parquet, "_MAX_PREDICATE_IDS", cutoff)
    original_collect = pl.LazyFrame.collect
    plans: list[str] = []

    def collect(frame: "pl.LazyFrame", *args: object, **kwargs: object) -> "pl.DataFrame":
        plan = frame.explain()
        if "Parquet SCAN" in plan:
            plans.append(plan)
            assert "SELECTION:" in plan
        return original_collect(frame, *args, **kwargs)

    monkeypatch.setattr(pl.LazyFrame, "collect", collect)
    result = g.hop(starts, hops=hops, limits=HopLimits())
    monkeypatch.undo()
    assert plans and all(("SEMI JOIN" in plan) == joins for plan in plans)
    assert_frame_equal(result._nodes, expected._nodes)
    assert_frame_equal(result._edges, expected._edges)
    assert result._edges.height > 0


def test_semi_join_lookup_keeps_limits_and_identity_checks(
    tmp_path: Path, frames: tuple["pl.DataFrame", "pl.DataFrame"], monkeypatch: pytest.MonkeyPatch,
) -> None:
    nodes, edges = frames
    monkeypatch.setattr(hop_parquet, "_MAX_PREDICATE_IDS", 0)
    starts = pl.DataFrame({"id": [0]})
    g = _scan_graph(tmp_path, nodes, edges)
    with pytest.raises(HopLimitError, match="max_nodes"):
        g.hop(starts, hops=2, limits=HopLimits(max_nodes=2))
    with pytest.raises(HopLimitError, match="max_edges"):
        g.hop(starts, hops=2, limits=HopLimits(max_edges=2))
    duplicated = _scan_graph(tmp_path, pl.concat([nodes, nodes.head(2)]), edges)
    with pytest.raises((ValueError, HopLimitError), match="identities"):
        duplicated.hop(starts, hops=1, limits=HopLimits())


def test_semi_join_lookup_drops_dangling_edges(
    tmp_path: Path, frames: tuple["pl.DataFrame", "pl.DataFrame"], monkeypatch: pytest.MonkeyPatch,
) -> None:
    from polars.testing import assert_frame_equal

    nodes, edges = frames
    dangling = pl.DataFrame({"eid": [999_999], "src": [0], "dst": [999_999], "property": ["dangling"]})
    g = _scan_graph(tmp_path, nodes, pl.concat([edges, dangling]))
    starts = pl.DataFrame({"id": [0]})
    expected = g.hop(starts, hops=1, limits=HopLimits())
    monkeypatch.setattr(hop_parquet, "_MAX_PREDICATE_IDS", 0)
    result = g.hop(starts, hops=1, limits=HopLimits())
    assert_frame_equal(result._nodes, expected._nodes)
    assert_frame_equal(result._edges, expected._edges)
    assert 999_999 not in result._edges["dst"].to_list()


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


@pytest.mark.parametrize("dtype,base", [
    ("Int32", -100), ("UInt32", 2**31 + 7), ("Int64", -(2**54)), ("UInt64", 2**63 + 7),
])
@pytest.mark.parametrize("layout", ["disjoint", "overlap", "no-stats"])
def test_sparse_relationship_return_uses_typed_scalar(tmp_path, monkeypatch, dtype, base, layout):
    import polars as pl
    import pyarrow.parquet as pq
    from polars.testing import assert_frame_equal
    import graphistry
    from graphistry.compute.gfql.hop_limits import HopLimitError, HopLimits

    # Node and relationship identities deliberately share a name and type.
    type_ = {"Int32": pl.Int32, "UInt32": pl.UInt32, "Int64": pl.Int64, "UInt64": pl.UInt64}[dtype]
    nodes = pl.DataFrame({"id": pl.Series([base+1,base,base+2], dtype=type_), "value": [17, None, 41]})
    ids = [base+10, base+11, base+20, base+21, base+30, base+31]
    if layout == "overlap":
        ids = [base+10, base+30, base+11, base+31, base+20, base+21]
    edges = pl.DataFrame({"src": pl.Series([base,None,base+2,base+2,base,base+2], dtype=type_),
                          "dst": pl.Series([base+1,None,base,base,base+1,base], dtype=type_),
                          "id": pl.Series(ids, dtype=type_), "value": [18.5,None,2.,3.,float("nan"),1.]})
    nfile, efile = tmp_path/"nodes.parquet", tmp_path/"edges.parquet"
    pq.write_table(nodes.to_arrow(), nfile)
    def write_edges(table):
        pq.write_table(table.to_arrow(), efile, row_group_size=2, write_statistics=layout != "no-stats")
    write_edges(edges)
    def graph_from_files():
        return graphistry.nodes(pl.scan_parquet(nfile), "id").edges(pl.scan_parquet(efile), "src", "dst", "id")

    graph = graph_from_files()
    starts = nodes.select("id").slice(1, 1)
    literals = []
    original_lit = pl.lit

    def observe(value, *args, **kwargs):
        if isinstance(value, list) and kwargs.get("dtype") == pl.List(type_):
            literals.append(value)
        return original_lit(value, *args, **kwargs)

    monkeypatch.setattr(pl, "lit", observe)
    out = graph.hop(starts, hops=1, limits=HopLimits())
    assert_frame_equal(out._edges, edges[[0,4]].with_columns(pl.col("value").fill_nan(None)))
    assert_frame_equal(out._nodes, nodes[:2])
    if Version("1.41.0") <= Version(pl.__version__) < Version("2.2.0"):
        assert len(literals) == 1 and sorted(literals[0]) == sorted([ids[0], ids[4]])
    else:
        assert not literals
    size = out._edges.estimated_size() + out._nodes.estimated_size()
    literals.clear()
    assert_frame_equal(graph.hop(starts, hops=1, limits=HopLimits(max_result_bytes=size))._edges, out._edges)
    assert not literals
    with pytest.raises(HopLimitError, match="max_result_bytes"):
        graph.hop(starts, hops=1, limits=HopLimits(max_result_bytes=size-1))
    # The extra relationship never enters the frontier but shares a returned identity.
    write_edges(edges.with_columns(pl.Series("id", [ids[0],ids[1],ids[0],*ids[3:]], dtype=type_)))
    assert_frame_equal(graph_from_files().hop(starts, hops=1, limits=HopLimits())._edges, out._edges)
    write_edges(edges.with_columns(
        pl.Series("src", [base,base,base+2,base+2,base,base+2], dtype=type_),
        pl.Series("id", [ids[0],ids[0],*ids[2:]], dtype=type_),
    ))
    with pytest.raises(HopLimitError, match="rehydration rows"):
        graph_from_files().hop(starts, hops=1, limits=HopLimits())
    write_edges(edges.with_columns(pl.Series("id", [*ids[:4],ids[0],ids[5]], dtype=type_)))
    with pytest.raises((ValueError, HopLimitError), match="rehydrat|identit"):
        graph_from_files().hop(starts, hops=1, limits=HopLimits())


@pytest.mark.parametrize("edge_count,budget,node_value,edge_value,eligible", [
    pytest.param(1, 4096, pl.Float32, pl.Boolean, False, id="single-edge"),
    pytest.param(2, 238, pl.Float32, pl.Boolean, True, id="exact-budget"),
    pytest.param(2, 237, pl.Float32, pl.Boolean, False, id="one-byte-short"),
    pytest.param(16, 4096, pl.Float32, pl.Boolean, True, id="sixteen-edges"),
    pytest.param(17, 4096, pl.Float32, pl.Boolean, False, id="seventeen-edges"),
    pytest.param(2, 4096, pl.String, pl.Boolean, False, id="variable-width-node"),
    pytest.param(2, 4096, pl.Float32, pl.String, False, id="variable-width-edge"),
])
def test_sparse_relationship_return_eligibility(
    monkeypatch: pytest.MonkeyPatch, edge_count: int, budget: int,
    node_value: type[pl.DataType], edge_value: type[pl.DataType], eligible: bool,
) -> None:
    nodes = pl.Schema({"id": pl.UInt64, "score": node_value})
    edges = pl.Schema({"src": pl.UInt64, "dst": pl.UInt64, "eid": pl.Int32, "flag": edge_value})
    # Three node rows and two edge rows need (3 * 2 + 2 * 4) * 17 = 238 bytes.
    monkeypatch.setattr(pl, "__version__", "2.1.0")
    assert hop_parquet._use_scalar_edge_ids(nodes, edges, 3, edge_count, budget) is eligible


@pytest.mark.parametrize(
    "version,eligible",
    [
        ("1.40.3", False),
        ("1.41.0", True),
        ("2.1.0", True),
        ("2.1.9", True),
        ("2.2.0", False),
    ],
)
def test_sparse_relationship_return_version_gate(monkeypatch: pytest.MonkeyPatch, version: str, eligible: bool) -> None:
    nodes = pl.Schema({"id": pl.UInt64, "score": pl.Float32})
    edges = pl.Schema({"src": pl.UInt64, "dst": pl.UInt64, "eid": pl.Int32, "flag": pl.Boolean})
    monkeypatch.setattr(pl, "__version__", version)
    assert hop_parquet._use_scalar_edge_ids(nodes, edges, 3, 2, 4096) is eligible


@pytest.mark.parametrize("key,uses_fallback", [
    pytest.param("eid", False, id="literal"),
    pytest.param(r"^\^.*$", True, id="regex-matching-its-own-name"),
])
def test_sparse_relationship_rehydration_preserves_uint64_rows(
    tmp_path: Path, key: str, uses_fallback: bool,
) -> None:
    from polars.testing import assert_frame_equal

    low, high = 2**63, 2**64 - 1
    edges = pl.DataFrame({
        key: pl.Series([high, None, low + 1, low], dtype=pl.UInt64),
        "src": [4, 4, 5, 4], "dst": [9, 9, 8, 9], "weight": [None, 7.5, 0.0, 9.0],
    })
    path = tmp_path / "edges.parquet"
    edges.write_parquet(path, row_group_size=1)
    scan = pl.scan_parquet(path)
    ids = pl.Series(key, [low, high], dtype=pl.UInt64)

    with patch.object(hop_parquet, "_scan_membership", wraps=hop_parquet._scan_membership) as fallback:
        actual = hop_parquet._rehydrate(
            scan, scan.collect_schema(), key, ids, HopLimits(), deadline=float("inf"), scalar_ids=True,
        )
    assert_frame_equal(actual, edges[[0, 3]])
    if uses_fallback:
        fallback.assert_called_once_with(key, ids)
    else:
        fallback.assert_not_called()
