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


@pytest.mark.route_engaged(ROUTE)
@pytest.mark.parametrize("direction, edges, nodes", [
    ("forward", [(0, 1, "a")], [1]), ("reverse", [(2, 0, "a")], [2]),
    ("undirected", [(0, 1, "a"), (2, 0, "a")], [1, 2])])
def test_edge_match_is_applied_before_the_route(direction, edges, nodes, monkeypatch):
    graph = graphistry.nodes(pl.DataFrame({"id": [0, 1, 2, 90, 91]}), "id").edges(
        pl.DataFrame({"s": [0, 0, 2, 1] + [90] * 64, "d": [1, 2, 0, 0] + [91] * 64,
                      "kind": ["a", "b", "a", "b"] + ["a"] * 64}), "s", "d")
    out = _wave(graph, _seeds([0]), monkeypatch, direction=direction, edge_match={"kind": "a"})
    assert out._edges.rows() == edges and out._nodes["id"].to_list() == nodes


@pytest.mark.route_engaged(ROUTE)
def test_empty_seed_set(monkeypatch):
    out = _wave(_graph([0, 1, 90, 91], [(0, 1)] + PAD), _seeds([]), monkeypatch)
    assert out._edges.height == 0 and out._nodes.height == 0


@pytest.mark.route_engaged(ROUTE)
def test_ids_above_the_float_integer_range(monkeypatch):
    low, high = 2 ** 53, 2 ** 53 + 1
    graph = _graph([0, low, high, 90, 91], [(high, low), (low, 0)] + PAD)
    out = _wave(graph, _seeds([high]), monkeypatch)
    assert out._edges.rows() == [(high, low)] and out._nodes["id"].to_list() == [low]


@pytest.mark.route_engaged(ROUTE)
@pytest.mark.parametrize("direction", ["forward", "reverse", "undirected"])
def test_float_nan_ids_match_the_general_plan(direction, monkeypatch):
    nan = float("nan")
    pairs = [(0.0, 1.0), (1.0, 0.0), (0.0, nan), (nan, 2.0)] + [(90.0, 91.0)] * 64
    graph = _graph([0.0, 1.0, 2.0, nan, 90.0, 91.0], pairs, id_type=pl.Float64, edge_type=pl.Float64)
    out = _wave(graph, _seeds([0.0, nan], dtype=pl.Float64), monkeypatch, direction=direction)
    assert 1.0 in out._nodes["id"].to_list()


@pytest.mark.route_engaged(ROUTE)
def test_categorical_ids_built_apart(monkeypatch):
    graph = _graph(["c", "b", "a", "y", "z"], [("a", "b"), ("c", "a")] + [("y", "z")] * 64,
                   id_type=pl.Categorical, edge_type=pl.Categorical)
    out = _wave(graph, _seeds(["a"], dtype=pl.Categorical), monkeypatch)
    assert out._edges.rows() == [("a", "b")] and out._nodes["id"].to_list() == ["b"]


# node 1 has a second row of another kind; 99 is no node; (5, 6) joins two nodes that can both be seeds
MATCH_IDS = [0, 1, 1, 2, 3, 4, 5, 6, 90, 91]
MATCH_KINDS = ["x", "y", "w", "x", "y", "x", "x", "y", "z", "z"]
MATCH_EDGES = [(0, 1), (0, 2), (3, 0), (0, 0), (4, 0), (0, 99), (None, 0), (5, 6)] + PAD * 2  # undirected stays narrow


def _match_graph():
    return _graph(MATCH_IDS, MATCH_EDGES, kind=MATCH_KINDS)


@pytest.mark.route_engaged(ROUTE)
@pytest.mark.parametrize("direction, match, edges", [
    ("forward", {"destination_node_match": {"kind": "y"}}, [(0, 1)]),
    ("reverse", {"destination_node_match": {"kind": "y"}}, [(3, 0)]),
    ("undirected", {"destination_node_match": {"kind": "y"}}, [(0, 1), (3, 0)]),
    ("forward", {"source_node_match": {"kind": "x"}}, [(0, 1), (0, 2), (0, 0)]),
    ("forward", {"source_node_match": {"kind": "y"}}, []),
    ("forward", {"source_node_match": {"kind": "x"}, "destination_node_match": {"kind": "x"}}, [(0, 2), (0, 0)]),
    ("forward", {"destination_node_match": {"kind": "nobody"}}, []),
], ids=["dest_forward", "dest_reverse", "dest_undirected", "source", "source_none", "both", "nothing"])
def test_endpoint_match_is_tested_on_the_fetched_nodes(direction, match, edges, monkeypatch):
    out = _wave(_match_graph(), _seeds([0]), monkeypatch, direction=direction, **match)
    assert out._edges.rows() == edges


@pytest.mark.route_engaged(ROUTE)
@pytest.mark.parametrize("wave", [False, True])
@pytest.mark.parametrize("direction", ["forward", "reverse", "undirected"])
@pytest.mark.parametrize("match", [
    {"source_node_match": {"kind": "y"}}, {"destination_node_match": {"kind": "w"}},
    {"source_node_match": {"kind": "x"}, "destination_node_match": {"kind": "y"}},
], ids=["source", "second_row_of_a_duplicate_id", "both"])
def test_endpoint_match_rows_and_order_equal_the_general_plan(match, direction, wave, monkeypatch):
    seeds = _seeds([0, 3, 5, 6])
    _, steps = _steps(_match_graph(), seeds, monkeypatch, direction=direction, return_as_wave_front=wave, **match)
    assert _single_pass(steps) == [True]


@pytest.mark.route_engaged(ROUTE)
@pytest.mark.parametrize("match, nodes", [
    ({"destination_node_match": {"kind": "y"}}, [6]),
    ({"source_node_match": {"kind": "x"}}, [6]),
], ids=["destination", "source"])
def test_an_undirected_edge_that_qualifies_one_way_adds_one_end(match, nodes, monkeypatch):
    out = _wave(_match_graph(), _seeds([5, 6]), monkeypatch, direction="undirected", **match)
    assert out._edges.rows() == [(5, 6)] and out._nodes["id"].to_list() == nodes


@pytest.mark.route_engaged(ROUTE)
def test_a_match_that_drops_an_edge_sharing_a_bound_id_keeps_the_general_plan(monkeypatch):
    nodes = pl.DataFrame({"id": [0, 1, 2, 90, 91], "kind": ["x", "y", "x", "z", "z"]})
    edges = pl.DataFrame({"s": [0, 0] + [90] * 64, "d": [1, 2] + [91] * 64, "eid": [7, 7] + list(range(100, 164))})
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d", edge="eid")
    out, steps = _steps(graph, _seeds([0]), monkeypatch, return_as_wave_front=True,
                        destination_node_match={"kind": "y"})
    assert _single_pass(steps) == [False]
    assert out._edges.height == 2


@pytest.mark.route_engaged(ROUTE)
def test_endpoint_match_with_nan_and_large_ids(monkeypatch):
    nan, low = float("nan"), 2 ** 53
    floats = _graph([0.0, 1.0, nan, 90.0, 91.0], [(0.0, 1.0), (0.0, nan), (nan, 1.0)] + [(90.0, 91.0)] * 64,
                    id_type=pl.Float64, edge_type=pl.Float64, kind=["x", "y", "y", "z", "z"])
    out = _wave(floats, _seeds([0.0, nan], dtype=pl.Float64), monkeypatch, destination_node_match={"kind": "y"})
    assert 1.0 in out._nodes["id"].to_list()
    big = _graph([0, low, low + 1, 90, 91], [(0, low + 1), (0, low)] + PAD, kind=["x", "x", "y", "z", "z"])
    out = _wave(big, _seeds([0]), monkeypatch, destination_node_match={"kind": "y"})
    assert out._nodes["id"].to_list() == [low + 1]


def test_the_gpu_target_leaves_endpoint_matches_to_the_general_plan():
    from graphistry.compute.gfql.lazy import ExecutionTarget, target_mode

    with target_mode(ExecutionTarget.GPU):
        helper = hop_eager._single_hop_checking_matched_nodes
        assert helper(None, None, None, None, "forward", None, None, True, {"kind": "y"}) is None
