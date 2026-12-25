"""The single-pass hop on awkward inputs.

Every case is compared exactly with the plan the route replaces, its rows are stated here, and gfql_explain's
steps say which path served."""
import pytest

pl = pytest.importorskip("polars")
graphistry = pytest.importorskip("graphistry")
hop_eager = pytest.importorskip("graphistry.compute.gfql.lazy.engine.polars.hop_eager")

from polars.testing import assert_frame_equal  # noqa: E402

from graphistry.compute.gfql.index.api import gfql_index_all, index_trace  # noqa: E402

HELPER = "_single_hop_checking_matched_nodes"
ROUTE = "polars-single-pass-hop"
PAD = [(90, 91)] * 64  # edges no seed touches, so that a few matched edges stay under one in 16


@pytest.fixture(autouse=True)
def small_node_tables_try_the_route(monkeypatch):
    monkeypatch.setattr(hop_eager, "SINGLE_PASS_MIN_NODE_ROWS", 0)
    monkeypatch.setattr(hop_eager, "SINGLE_PASS_MIN_NODES_PER_EDGE", 0)


def _graph(ids, pairs, id_type=pl.Int64, edge_type=pl.Int64, **node_columns):
    nodes = pl.DataFrame({"id": pl.Series(ids, dtype=id_type), **node_columns})
    edges = pl.DataFrame({"s": pl.Series([s for s, _ in pairs], dtype=edge_type),
                          "d": pl.Series([d for _, d in pairs], dtype=edge_type)})
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _seeds(values, dtype=pl.Int64):
    return pl.DataFrame({"id": pl.Series(values, dtype=dtype)})


def _steps(graph, seeds, monkeypatch, **kwargs):
    """(result, trace steps); the result must equal the old plan's, rows and order."""
    with index_trace() as steps:
        new = graph.hop(nodes=seeds, hops=1, engine="polars", **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(hop_eager, HELPER, lambda *args: None)
        old = graph.hop(nodes=seeds, hops=1, engine="polars", **kwargs)
    assert_frame_equal(new._edges, old._edges)
    assert_frame_equal(new._nodes, old._nodes)
    return new, steps


def _single_pass(steps):
    return [step["served"] for step in steps if step.get("seam") == "hop_single_pass"]


def _wave(graph, seeds, monkeypatch, **kwargs):
    out, steps = _steps(graph, seeds, monkeypatch, return_as_wave_front=True, **kwargs)
    assert _single_pass(steps) == [True]
    return out


@pytest.mark.route_engaged(ROUTE)
@pytest.mark.parametrize("direction, edges, nodes", [
    ("forward", [(0, 1)], [1]), ("reverse", [(1, 0)], [1]), ("undirected", [(0, 1), (1, 0)], [1])])
def test_dangling_edges(direction, edges, nodes, monkeypatch):
    graph = _graph([0, 1, 2, 90, 91], [(0, 1), (0, 500), (600, 0), (1, 0)] + PAD)
    out = _wave(graph, _seeds([0]), monkeypatch, direction=direction)
    assert out._edges.rows() == edges and out._nodes["id"].to_list() == nodes


@pytest.mark.route_engaged(ROUTE)
def test_null_ids_in_nodes_edges_and_seeds(monkeypatch):
    graph = _graph([0, 1, 2, None, 90, 91], [(0, 1), (0, None), (None, 2), (0, 2)] + PAD)
    out = _wave(graph, _seeds([0, None]), monkeypatch)
    assert out._edges.rows() == [(0, 1), (0, 2)] and out._nodes["id"].to_list() == [1, 2]


@pytest.mark.route_engaged(ROUTE)
def test_duplicate_node_rows_keep_the_first(monkeypatch):
    graph = _graph([0, 1, 1, 2, 90, 91], [(0, 1), (0, 2), (0, 1)] + PAD, row=list(range(6)))
    out = _wave(graph, _seeds([0]), monkeypatch)
    assert out._edges.rows() == [(0, 1), (0, 2), (0, 1)] and out._nodes["row"].to_list() == [1, 3]


@pytest.mark.route_engaged(ROUTE)
def test_one_column_bound_as_source_and_destination(monkeypatch):
    graph = graphistry.nodes(pl.DataFrame({"id": [0, 3, 90]}), "id").edges(
        pl.DataFrame({"x": [0, 3, 500] + [90] * 64}), "x", "x")
    out = _wave(graph, _seeds([0, 500]), monkeypatch)
    assert out._edges["x"].to_list() == [0] and out._nodes["id"].to_list() == [0]


@pytest.mark.route_engaged(ROUTE)
def test_id_types_that_differ_between_nodes_edges_and_seeds(monkeypatch):
    graph = _graph([0, 1, 2, 90, 91], [(0, 1), (0, 500)] + PAD, id_type=pl.Int32, edge_type=pl.Int64)
    out = _wave(graph, _seeds([0], dtype=pl.UInt32), monkeypatch)
    assert out._edges.rows() == [(0, 1)] and out._nodes["id"].to_list() == [1]
    assert out._edges.dtypes == [pl.Int64, pl.Int64] and out._nodes.schema["id"] == pl.Int32


@pytest.mark.route_engaged(ROUTE)
@pytest.mark.parametrize("lazy", ["nodes", "edges", "both", "seeds"])
def test_lazy_inputs(lazy, monkeypatch):
    eager = _graph([0, 1, 2, 90, 91], [(0, 1), (0, 2)] + PAD)
    graph, seeds = eager, _seeds([0])
    if lazy in ("nodes", "both"):
        graph = graph.nodes(eager._nodes.lazy(), "id")
    if lazy in ("edges", "both"):
        graph = graph.edges(eager._edges.lazy(), "s", "d")
    if lazy == "seeds":
        seeds = seeds.lazy()
    out = _wave(graph, seeds, monkeypatch)
    assert out._edges.rows() == [(0, 1), (0, 2)] and out._nodes["id"].to_list() == [1, 2]


@pytest.mark.route_engaged(ROUTE, "index-hop")
@pytest.mark.parametrize("seeds, index_serves", [([0], True), (list(range(5)), False)])
def test_with_a_resident_index(seeds, index_serves, monkeypatch):
    """100 sources: one seed is under the index's 2 percent gate, five are over it and fall to the scan."""
    graph = gfql_index_all(_graph(list(range(200)), [(i, 100 + i) for i in range(100)]), engine="polars")
    out, steps = _steps(graph, _seeds(seeds), monkeypatch, return_as_wave_front=True)
    indexed = [step for step in steps if step.get("op") == "hop" and step.get("path") == "index"]
    assert bool(indexed) is index_serves
    assert _single_pass(steps) == ([] if index_serves else [True])
    assert sorted(out._nodes["id"].to_list()) == [100 + s for s in seeds]
