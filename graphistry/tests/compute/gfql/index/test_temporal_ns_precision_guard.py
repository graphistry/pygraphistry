"""Polars keeps exact ns equality across canonical, dense and indexed routes."""

from __future__ import annotations

import importlib.util

import pytest

import graphistry
from graphistry.compute import eq
from graphistry.compute.gfql.index import with_index_policy
from graphistry.tests.gpu_lanes import POLARS_GPU_LANE


ROUTES = ("canonical", "use", "force")
ENGINES = (
    "polars",
    pytest.param("polars-gpu", marks=pytest.mark.skipif(
        not POLARS_GPU_LANE, reason="requires actual polars-gpu execution"
    )),
)


def _graph(ticks: list[int | None], engine: str, kind: str):
    pl = pytest.importorskip("polars")
    if engine == "polars-gpu":
        pytest.importorskip("cudf", reason="polars-gpu coverage requires the GPU image")
        if importlib.util.find_spec("cudf_polars") is None:
            pytest.skip("polars-gpu coverage requires cudf_polars")
    timestamps = pl.Series("ticks", ticks, dtype=pl.Int64).cast(pl.Datetime("ns"))
    frame = pl.DataFrame(
        {
            "id": range(len(ticks)),
            "s": range(len(ticks)),
            "d": range(len(ticks)),
            "ts": timestamps,
        }
    )
    return graphistry.nodes(frame, "id") if kind == "nodes" else graphistry.edges(frame, "s", "d")


def _filter_ids(graph, kind: str, route: str, literal: str, engine: str) -> list[int]:
    if route == "canonical":
        selected = graph
    else:
        index_type = "node_prop" if kind == "nodes" else "edge_prop"
        selected = graph.create_index(index_type, column="ts", engine=engine)
        selected = with_index_policy(selected, route)
    if kind == "nodes":
        result = selected.filter_nodes_by_dict({"ts": literal}, engine=engine)._nodes
    else:
        result = selected.filter_edges_by_dict({"ts": literal}, engine=engine)._edges
    return [int(value) for value in result.get_column("id").to_list()]


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("kind", ["nodes", "edges"])
def test_ns_string_equality_preserves_exact_rows(route, engine, kind):
    graph = _graph([0, 1] * 200, engine, kind)
    assert _filter_ids(graph, kind, route, "1970-01-01T00:00:00", engine) == list(range(0, 400, 2))


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("kind", ["nodes", "edges"])
def test_microsecond_aligned_ns_values_remain_supported(route, engine, kind):
    ticks = [0, 1000] * 200
    graph = _graph(ticks, engine, kind)
    assert _filter_ids(graph, kind, route, "1970-01-01T00:00:00", engine) == list(range(0, 400, 2))


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("kind", ["nodes", "edges"])
def test_unaligned_ns_values_outside_literal_bucket_remain_supported(route, engine, kind):
    ticks = [0, 2001] * 200
    graph = _graph(ticks, engine, kind)
    assert _filter_ids(graph, kind, route, "1970-01-01T00:00:00", engine) == list(range(0, 400, 2))


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("kind", ["nodes", "edges"])
def test_null_ns_values_remain_nonmatches_when_other_values_are_aligned(route, engine, kind):
    ticks = [0, None, 1000, None] * 100
    graph = _graph(ticks, engine, kind)
    assert _filter_ids(graph, kind, route, "1970-01-01T00:00:00", engine) == list(range(0, 400, 4))


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("kind", ["nodes", "edges"])
def test_negative_epoch_microsecond_aligned_ns_values_remain_supported(route, engine, kind):
    ticks = [-1000, -2000] * 200
    graph = _graph(ticks, engine, kind)
    assert _filter_ids(graph, kind, route, "1969-12-31T23:59:59.999999", engine) == list(range(0, 400, 2))


@pytest.mark.parametrize("route", ["canonical", "force"])
@pytest.mark.parametrize("column_name", ["^ts$", "*"])
@pytest.mark.parametrize("engine", ENGINES)
def test_wildcard_property_name_is_resolved_literally(route, column_name, engine):
    pl = pytest.importorskip("polars")
    target = pl.Series(column_name, [0, 1], dtype=pl.Int64).cast(pl.Datetime("ns"))
    decoy = pl.Series("ticks", [0, 0], dtype=pl.Int64).cast(pl.Datetime("ns"))
    frame = pl.DataFrame({"id": [0, 1], column_name: target, "ts": decoy})
    graph = graphistry.nodes(frame, "id")
    if route == "force":
        graph = graph.create_index("node_prop", column=column_name, engine=engine)
        graph = with_index_policy(graph, "force")

    result = graph.filter_nodes_by_dict({column_name: "1970-01-01T00:00:00"}, engine=engine)

    assert result._nodes.get_column("id").to_list() == [0]
    assert result._nodes.schema == frame.schema


@pytest.mark.parametrize("route", ["canonical", "force"])
@pytest.mark.parametrize("engine", ENGINES)
def test_temporal_eq_predicate_keeps_regex_like_column_literal(route, engine):
    pl = pytest.importorskip("polars")
    target = pl.Series("^ts$", [0, 1], dtype=pl.Int64).cast(pl.Datetime("ns"))
    decoy = pl.Series("ts", [0, 0], dtype=pl.Int64).cast(pl.Datetime("ns"))
    graph = graphistry.nodes(pl.DataFrame({"id": [0, 1], "^ts$": target, "ts": decoy}), "id")
    if route == "force":
        graph = graph.create_index("node_prop", column="^ts$", engine=engine)
        graph = with_index_policy(graph, "force")

    result = graph.filter_nodes_by_dict(
        {"^ts$": eq("1970-01-01T00:00:00")}, engine=engine
    )

    assert result._nodes.get_column("id").to_list() == [0]
    assert result._nodes.schema == graph._nodes.schema


def test_year_2500_temporal_string_returns_empty_for_eager_lazy_and_indexed_frames():
    pl = pytest.importorskip("polars")
    literal = "2500-01-01T00:00:00"
    eager = pl.DataFrame(
        {
            "id": [0, 1],
            "ts": pl.Series("ticks", [0, 1], dtype=pl.Int64).cast(pl.Datetime("ns")),
        }
    )
    graph = graphistry.nodes(eager, "id")
    result = graph.filter_nodes_by_dict({"ts": literal}, engine="polars")
    assert result._nodes.height == 0

    from graphistry.compute.gfql.lazy.engine.polars.predicates import filter_expr_by_dict_polars

    expr = filter_expr_by_dict_polars(eager.lazy(), {"ts": literal})
    assert expr is not None
    assert eager.lazy().filter(expr).collect().height == 0

    indexed = graph.create_index("node_prop", column="ts", engine="polars")
    indexed = with_index_policy(indexed, "force")
    indexed_result = indexed.filter_nodes_by_dict({"ts": literal}, engine="polars")
    assert indexed_result._nodes.height == 0


def test_lazy_in_range_negative_microsecond_text_equality_is_exact():
    pl = pytest.importorskip("polars")
    frame = pl.DataFrame(
        {
            "id": [0, 1, 2],
            "ts": pl.Series("ticks", [-1001, -1000, -999], dtype=pl.Int64).cast(
                pl.Datetime("ns")
            ),
        }
    )
    from graphistry.compute.gfql.lazy.engine.polars.predicates import filter_expr_by_dict_polars

    expr = filter_expr_by_dict_polars(
        frame.lazy(), {"ts": "1969-12-31T23:59:59.999999"}
    )
    assert expr is not None
    selected = frame.lazy().filter(expr).collect()
    assert selected.get_column("id").to_list() == [1]


@pytest.mark.parametrize("filter_dict", [
    {"ts": "1970-01-01T00:00:00", "category": 1},
    {"category": 1, "ts": "1970-01-01T00:00:00"},
])
@pytest.mark.parametrize("policy", ["use", "force"])
def test_indexed_safe_conjunction_ignores_discarded_submicrosecond_rows(filter_dict, policy):
    pl = pytest.importorskip("polars")
    frame = pl.DataFrame(
        {
            "id": [0, 1],
            "ts": pl.Series("ticks", [0, 1], dtype=pl.Int64).cast(pl.Datetime("ns")),
            "category": [1, 2],
        }
    )
    graph = graphistry.nodes(frame, "id").create_index("node_prop", column="category", engine="polars")
    graph = with_index_policy(graph, policy)

    result = graph.filter_nodes_by_dict(filter_dict, engine="polars")

    assert result._nodes.get_column("id").to_list() == [0]


@pytest.mark.parametrize("route", ROUTES)
def test_ns_string_equality_preserves_null_nonmatch_semantics(route):
    pl = pytest.importorskip("polars")
    frame = pl.DataFrame(
        {
            "id": [0, 1],
            "ts": pl.Series("ticks", [None, None], dtype=pl.Int64).cast(pl.Datetime("ns")),
        }
    )
    graph = graphistry.nodes(frame, "id")
    if route != "canonical":
        graph = graph.create_index("node_prop", column="ts", engine="polars")
        graph = with_index_policy(graph, route)

    result = graph.filter_nodes_by_dict({"ts": "1970-01-01T00:00:00"}, engine="polars")

    assert result._nodes.get_column("id").to_list() == []


@pytest.mark.parametrize("route", ["canonical", "force"])
@pytest.mark.parametrize(
    "literal,expected_id",
    [
        ("1677-09-21T00:12:43.145225", 1),
        ("1677-09-21T00:12:43.145224", None),
        ("2262-04-11T23:47:16.854775", 2),
        ("2262-04-11T23:47:16.854776", None),
    ],
)
def test_ns_string_equality_respects_int64_epoch_bounds(route, literal, expected_id):
    pl = pytest.importorskip("polars")
    ticks = [-(2**63), -9223372036854775000, 9223372036854775000, 2**63 - 1]
    frame = pl.DataFrame(
        {
            "id": range(4),
            "ts": pl.Series("ticks", ticks, dtype=pl.Int64).cast(pl.Datetime("ns")),
        }
    )
    graph = graphistry.nodes(frame, "id")
    if route == "force":
        graph = graph.create_index("node_prop", column="ts", engine="polars")
        graph = with_index_policy(graph, "force")

    result = graph.filter_nodes_by_dict({"ts": literal}, engine="polars")

    expected = [] if expected_id is None else [expected_id]
    assert result._nodes.get_column("id").to_list() == expected


@pytest.mark.parametrize(
    "ticks,literal,expected_ids",
    [
        ([0], "1970-01-01T00:00:00", [0]),
        ([1], "1970-01-01T00:00:00", []),
        ([None], "1970-01-01T00:00:00", []),
    ],
    ids=["hit", "one-ns-miss", "null"],
)
@pytest.mark.parametrize("call_route", ["indexed-candidates", "direct-helper"])
def test_singleton_ns_native_filter_routes_match_scan(
    ticks, literal, expected_ids, call_route,
):
    from graphistry.compute.filter_by_dict import _filter_native_property_scalar

    pl = pytest.importorskip("polars")
    frame = pl.DataFrame(
        {
            "id": [0],
            "ts": pl.Series("ticks", ticks, dtype=pl.Int64).cast(pl.Datetime("ns")),
        }
    )
    graph = graphistry.nodes(frame, "id")
    scan = graph.filter_nodes_by_dict({"ts": literal}, engine="polars")._nodes
    assert scan.get_column("id").to_list() == expected_ids

    if call_route == "indexed-candidates":
        indexed = graph.create_index("node_prop", column="ts", engine="polars")
        indexed = with_index_policy(indexed, "force")
        result = indexed.filter_nodes_by_dict({"ts": literal}, engine="polars")._nodes
    else:
        result = _filter_native_property_scalar(frame, "ts", literal)

    if call_route == "direct-helper" and expected_ids:
        assert result is frame
    assert result.get_column("id").to_list() == scan.get_column("id").to_list()
    assert result.schema == scan.schema == frame.schema
