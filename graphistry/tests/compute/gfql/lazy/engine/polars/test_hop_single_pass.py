"""One bounded Polars hop: the single-pass route, and a hop with a target set."""
import random

import pytest

import graphistry
from graphistry.compute.gfql.index.api import index_trace

pl = pytest.importorskip("polars")
hop_eager = pytest.importorskip("graphistry.compute.gfql.lazy.engine.polars.hop_eager")

from polars.testing import assert_frame_equal  # noqa: E402

ROUTE = "polars-single-pass-hop"
MIN_NODE_ROWS = hop_eager.SINGLE_PASS_MIN_NODE_ROWS
NODES_PER_EDGE = 1  # the gate's shape stays pinned; this experiment ships it at 0


@pytest.fixture(autouse=True)
def small_node_tables_try_the_route(monkeypatch):
    monkeypatch.setattr(hop_eager, "SINGLE_PASS_MIN_NODE_ROWS", 0)
    monkeypatch.setattr(hop_eager, "SINGLE_PASS_MIN_NODES_PER_EDGE", 0)


def _served(graph, seeds, **kwargs):
    with index_trace() as steps:
        out = graph.hop(nodes=seeds, hops=1, engine="polars", **kwargs)
    return out, [step["served"] for step in steps if step.get("seam") == "hop_single_pass"]


def _without_route(graph, seeds, monkeypatch, **kwargs):
    with monkeypatch.context() as patch:
        patch.setattr(hop_eager, "_single_hop_checking_matched_nodes", lambda *args: None)
        return graph.hop(nodes=seeds, hops=1, engine="polars", **kwargs)


@pytest.mark.route_engaged(ROUTE)
@pytest.mark.parametrize("kind", ["int", "narrow_nodes", "str"])
@pytest.mark.parametrize("wave", [False, True])
@pytest.mark.parametrize("direction", ["forward", "reverse", "undirected"])
def test_single_pass_hop_keeps_rows_and_order(direction, wave, kind, monkeypatch):
    rng, engaged = random.Random(7), 0
    convert = str if kind == "str" else int
    for _ in range(25):
        n, m = rng.randint(20, 200), rng.randint(50, 3000)
        ids = rng.sample(range(n * 2), n)
        ids += ids[:2]  # duplicate node ids
        pool = ids + [10_000, 10_001]  # ids with no node row
        nodes = pl.DataFrame({"id": [convert(i) for i in ids], "w": list(range(len(ids)))})
        if kind == "narrow_nodes":
            nodes = nodes.with_columns(pl.col("id").cast(pl.Int32))
        edges = pl.DataFrame({"s": [convert(rng.choice(pool)) for _ in range(m)],
                              "d": [convert(rng.choice(pool)) for _ in range(m)], "w": list(range(m))})
        seeds = pl.DataFrame({"id": [convert(rng.choice(pool)) for _ in range(rng.randint(0, 3))]},
                             schema={"id": nodes.schema["id"]})
        graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
        kwargs = {"direction": direction, "return_as_wave_front": wave}
        new, served = _served(graph, seeds, **kwargs)
        old = _without_route(graph, seeds, monkeypatch, **kwargs)
        assert_frame_equal(new._edges, old._edges)
        assert_frame_equal(new._nodes, old._nodes)
        engaged += served == [True] and new._edges.height > 0
    assert engaged >= 5, "the route rarely returned edges, so equality proves nothing"


@pytest.mark.route_engaged(ROUTE)
def test_single_pass_hop_drops_a_seed_without_a_node_and_a_dangling_end():
    nodes = pl.DataFrame({"id": [0, 1, 2]})
    edges = pl.DataFrame({"s": [0, 0, 777, 1] + [2] * 80, "d": [1, 500, 2, 2] + [2] * 80})
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    new, served = _served(graph, pl.DataFrame({"id": [0, 777]}), return_as_wave_front=True)
    assert served == [True]
    assert new._edges.rows() == [(0, 1)] and new._nodes["id"].to_list() == [1]


@pytest.mark.route_engaged(ROUTE)
@pytest.mark.parametrize("matched, served_new", [(4, True), (5, False)])  # 4 * 16 == 64 edges; 5 * 16 > 64
def test_single_pass_hop_only_for_narrow_seed_sets(matched, served_new):
    nodes = pl.DataFrame({"id": list(range(100))})
    edges = pl.DataFrame({"s": [0] * matched + [1] * (64 - matched),
                          "d": list(range(2, 2 + matched)) + list(range(2, 66 - matched))})
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    new, served = _served(graph, pl.DataFrame({"id": [0]}), return_as_wave_front=True)
    assert served == [served_new]
    assert sorted(new._nodes["id"].to_list()) == list(range(2, 2 + matched))


@pytest.mark.route_engaged(ROUTE)
@pytest.mark.parametrize("node_rows, tried", [(MIN_NODE_ROWS - 1, []), (MIN_NODE_ROWS, [True])])
def test_single_pass_hop_is_not_tried_on_a_small_node_table(node_rows, tried, monkeypatch):
    monkeypatch.setattr(hop_eager, "SINGLE_PASS_MIN_NODE_ROWS", MIN_NODE_ROWS)
    nodes = pl.DataFrame({"id": pl.arange(0, node_rows, eager=True)})
    edges = pl.DataFrame({"s": [0, 0] + [3] * 64, "d": [1, 2] + [4] * 64})
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    new, served = _served(graph, pl.DataFrame({"id": [0]}), return_as_wave_front=True)
    assert served == tried
    assert new._nodes["id"].to_list() == [1, 2]


@pytest.mark.route_engaged(ROUTE)
def test_single_pass_hop_leaves_repeated_edge_ids_to_the_old_plan():
    """Two edges share id 7, one from the seed: the old plan returns both, so the route must not answer."""
    nodes = pl.DataFrame({"id": [0, 1, 2, 3, 4]})
    edges = pl.DataFrame({"s": [0, 2] + [3] * 64, "d": [1, 3] + [4] * 64, "eid": [7, 7] + list(range(100, 164))})
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d", edge="eid")
    new, served = _served(graph, pl.DataFrame({"id": [0]}), return_as_wave_front=True)
    assert served == [False]
    assert new._edges["s"].to_list() == [0, 2] and new._nodes["id"].to_list() == [1]


@pytest.mark.route_engaged(ROUTE)
@pytest.mark.parametrize("seed_eid, served_new", [(5, True), (None, False)])
def test_single_pass_hop_and_a_null_bound_edge_id(seed_eid, served_new, monkeypatch):
    """The old plan joins on the edge id, so an edge with a null id is not returned by it."""
    nodes = pl.DataFrame({"id": [0, 1, 2, 3, 4]})
    edges = pl.DataFrame({"s": [0] + [3] * 64, "d": [1] + [4] * 64, "eid": [seed_eid] + list(range(100, 164))})
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d", edge="eid")
    seeds = pl.DataFrame({"id": [0]})
    new, served = _served(graph, seeds, return_as_wave_front=True)
    old = _without_route(graph, seeds, monkeypatch, return_as_wave_front=True)
    assert served == [served_new]
    assert_frame_equal(new._edges, old._edges)
    assert_frame_equal(new._nodes, old._nodes)


@pytest.mark.parametrize("direction", ["forward", "reverse", "undirected"])
def test_hop_with_a_target_set(direction):
    """The expected rows are worked out with Python sets: the start end is a seed, the other a target."""
    rng, non_empty = random.Random(11), 0
    for _ in range(40):
        n = rng.randint(8, 60)
        ids = rng.sample(range(n * 2), n)
        pool = ids + [500, 501, 502]
        edges = [(rng.choice(pool), rng.choice(pool)) for _ in range(rng.randint(5, 300))]
        seeds = set(rng.sample(pool, rng.randint(1, 6)))
        targets = set(rng.sample(pool, rng.randint(1, len(pool) // 2)))
        kept, reached = [], set()
        for number, (s, d) in enumerate(edges):
            ways = ([] if direction == "reverse" else [(s, d)]) + ([] if direction == "forward" else [(d, s)])
            hits = [to for start, to in ways
                    if start in seeds and (start in ids or start in targets) and to in targets]
            if hits:
                kept.append(number)
                reached.update(hits)
        graph = graphistry.nodes(pl.DataFrame({"id": ids}), "id").edges(
            pl.DataFrame({"s": [s for s, _ in edges], "d": [d for _, d in edges],
                          "w": list(range(len(edges)))}), "s", "d")
        out = graph.hop(nodes=pl.DataFrame({"id": list(seeds)}), hops=1, direction=direction, engine="polars",
                        target_wave_front=pl.DataFrame({"id": list(targets)}), return_as_wave_front=True)
        assert sorted(out._edges["w"].to_list()) == kept
        assert sorted(out._nodes["id"].to_list()) == sorted(reached & set(ids))
        non_empty += bool(kept)
    assert non_empty >= 10


@pytest.mark.route_engaged(ROUTE)
@pytest.mark.parametrize("direction", ["forward", "reverse", "undirected"])
@pytest.mark.parametrize("every, served_new", [(2, False), (1009, True)])  # a sample is read first, then all rows
def test_single_pass_hop_on_a_table_large_enough_to_sample(direction, every, served_new, monkeypatch):
    size = 4 * hop_eager.SINGLE_PASS_SAMPLE_ROWS + 3
    near = [0 if i % every == 0 else 1 + i % 99 for i in range(size)]  # every `every`-th edge joins the seed
    far = [1 + i % 103 for i in range(size)]  # 100 to 103 are no nodes
    ends = {"s": far, "d": near} if direction == "reverse" else {"s": near, "d": far}
    graph = graphistry.nodes(pl.DataFrame({"id": list(range(100))}), "id").edges(
        pl.DataFrame({**ends, "w": list(range(size))}), "s", "d")
    seeds = pl.DataFrame({"id": [0]})
    said, sampler = [], hop_eager._single_pass_sample_is_wide  # the full count would decline the same cases without it
    monkeypatch.setattr(hop_eager, "_single_pass_sample_is_wide", lambda *keys: said.append(sampler(*keys)) or said[-1])
    new, served = _served(graph, seeds, direction=direction, return_as_wave_front=True)
    old = _without_route(graph, seeds, monkeypatch, direction=direction, return_as_wave_front=True)
    assert said == [not served_new]
    assert served == [served_new] and new._edges.height > 0
    assert_frame_equal(new._edges, old._edges)
    assert_frame_equal(new._nodes, old._nodes)


@pytest.mark.parametrize("node_rows, edge_rows, pays", [
    (1 << 16, 1 << 16, True), (1 << 16, (1 << 16) + 1, False), ((1 << 16) - 1, 10, False), (1 << 20, 10, True)])
def test_single_pass_size_gate(node_rows, edge_rows, pays, monkeypatch):
    monkeypatch.setattr(hop_eager, "SINGLE_PASS_MIN_NODE_ROWS", MIN_NODE_ROWS)
    monkeypatch.setattr(hop_eager, "SINGLE_PASS_MIN_NODES_PER_EDGE", NODES_PER_EDGE)
    assert hop_eager._single_pass_can_pay(node_rows, edge_rows) is pays


@pytest.mark.route_engaged(ROUTE)
@pytest.mark.parametrize("edge_rows, tried", [(200, [True]), (201, [])])
def test_single_pass_hop_is_not_tried_with_more_edges_than_nodes(edge_rows, tried, monkeypatch):
    monkeypatch.setattr(hop_eager, "SINGLE_PASS_MIN_NODES_PER_EDGE", NODES_PER_EDGE)
    nodes = pl.DataFrame({"id": list(range(200))})
    edges = pl.DataFrame({"s": [0] + [3] * (edge_rows - 1), "d": [1] + [4] * (edge_rows - 1)})
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    new, served = _served(graph, pl.DataFrame({"id": [0]}), return_as_wave_front=True)
    assert served == tried
    assert new._nodes["id"].to_list() == [1]


def test_single_pass_ratio_is_the_one_open_endpoint_ratio():
    from graphistry.compute.gfql.lazy.engine.polars.chain_specializations import hotpaths

    assert hop_eager.SINGLE_PASS_MIN_EDGES_PER_MATCH == hotpaths.OPEN_ENDPOINT_MIN_EDGES_PER_MATCH
