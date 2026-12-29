"""Polars seeded two-hop route: physical rows, when it is taken, and parity with the general chain.

"""
import random

import pytest

import graphistry

pl = pytest.importorskip("polars")

from graphistry.compute.ast import e_forward, e_undirected, limit, n, order_by, rows  # noqa: E402
from graphistry.compute.gfql.index import index_trace  # noqa: E402
from graphistry.compute.gfql import lazy as gfql_lazy  # noqa: E402
from graphistry.compute.gfql.lazy.engine.polars import chain as polars_chain  # noqa: E402
from graphistry.compute.predicates.is_in import IsIn  # noqa: E402

NODES = [9, 5, 4, 3, 2, 1, 0]
EDGES = [(0, 1), (0, 1), (1, 2), (2, 3), (9, 8), (0, 0), (3, 4), (5, 5)]  # parallel, loop, island, dangling


def walk_rows(node_ids, pairs, seeds):
    """Edge positions on a walk of one or two undirected steps from a seed, and the ids they end on."""
    present = set(node_ids)
    usable = [i for i, (s, d) in enumerate(pairs) if s in present and d in present]
    kept = set()
    for seed in set(seeds):
        for first in usable:
            s, d = pairs[first]
            if seed not in (s, d):
                continue
            middle = d if s == seed else s
            kept.add(first)
            kept.update(i for i in usable if middle in pairs[i])
    return sorted(kept), {v for i in kept for v in pairs[i]}


def _graph(node_ids=NODES, pairs=EDGES, lazy=False, dtype=pl.Int64, edge_id=None):
    nodes = pl.DataFrame({"id": pl.Series(node_ids, dtype=dtype), "kind": ["k"] * len(node_ids)})
    edges = pl.DataFrame({"s": pl.Series([a for a, _ in pairs], dtype=dtype),
                          "d": pl.Series([b for _, b in pairs], dtype=dtype), "w": list(range(len(pairs)))})
    if edge_id is not None:
        edges = edges.with_columns(pl.Series("eid", edge_id))
    if lazy:
        nodes, edges = nodes.lazy(), edges.lazy()
    g = graphistry.nodes(nodes, "id")
    return g.edges(edges, "s", "d") if edge_id is None else g.edges(edges, "s", "d", edge="eid")


def _hop(**kwargs):
    return e_undirected(to_fixed_point=False, **kwargs)


def _seeded(seeds, hops=2):
    return [n({"id": IsIn(options=seeds)}), _hop(hops=hops), n()]


def _run(monkeypatch, g, ops, route=True, streaming=False):
    """(nodes, edges) or the error's type name, and whether the route served."""
    real = polars_chain.try_khop_ball
    served = []

    def watch(*args):
        out = real(*args) if route else None
        served.append(out is not None)
        return out

    with monkeypatch.context() as patch:
        patch.setattr(gfql_lazy, "_cpu_streaming_override", streaming)
        patch.setattr(polars_chain, "try_khop_ball", watch)
        try:
            out = g.gfql(ops, engine="polars")
            result = (out._nodes, out._edges)
        except Exception as error:  # the same typed error with and without the route is parity
            result = type(error).__name__
    return result, any(served)


def _same(a, b):
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    return all(x.schema == y.schema and x.sort(x.columns).equals(y.sort(y.columns)) for x, y in zip(a, b))


@pytest.mark.route_engaged("polars-khop")
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("seeds", [[0], [0, 5], [0, 0], [3], [9], [77]])
def test_served_rows_are_the_walk_rows(monkeypatch, seeds, lazy, streaming):
    on, served = _run(monkeypatch, _graph(lazy=lazy), _seeded(seeds), True, streaming)
    off, _ = _run(monkeypatch, _graph(lazy=lazy), _seeded(seeds), False, streaming)
    edge_rows, ids = walk_rows(NODES, EDGES, seeds)
    assert served
    assert on[1]["w"].to_list() == edge_rows
    assert on[0]["id"].to_list() == [v for v in NODES if v in ids]
    assert _same(on, off), (on, off)


@pytest.mark.route_engaged("polars-khop")
@pytest.mark.parametrize("seed", range(40))
def test_random_graphs_match_the_walk_rows_and_the_general_chain(monkeypatch, seed):
    rng = random.Random(seed)
    node_ids = rng.sample(range(30), rng.randint(2, 10))
    pairs = [(rng.choice(node_ids + [99]), rng.choice(node_ids + [99])) for _ in range(rng.randint(1, 25))]
    seeds = rng.sample(node_ids, rng.randint(1, len(node_ids)))
    on, served = _run(monkeypatch, _graph(node_ids, pairs), _seeded(seeds))
    off, _ = _run(monkeypatch, _graph(node_ids, pairs), _seeded(seeds), route=False)
    edge_rows, ids = walk_rows(node_ids, pairs, seeds)
    assert served
    assert on[1]["w"].to_list() == edge_rows and on[0]["id"].to_list() == [v for v in node_ids if v in ids]
    assert _same(on, off), (on, off)


def _text_graph():
    return (graphistry.nodes(pl.DataFrame({"id": ["a", "b", "c"]}), "id")
            .edges(pl.DataFrame({"s": ["a", "b"], "d": ["b", "c"]}), "s", "d"))


REJECTED = {
    "bound edge id, shared": (lambda: _graph(edge_id=[1, 2, 1, 3, 4, 5, 6, 7]), _seeded([0])),
    "bound edge id, unique": (lambda: _graph(edge_id=list(range(8))), _seeded([0])),
    "repeated node id": (lambda: _graph([0, 1, 2, 0], [(0, 1), (1, 2)]), _seeded([0])),
    "null node id": (lambda: _graph([0, 1, 2, None], [(0, 1), (1, 2)]), _seeded([0])),
    "float ids": (lambda: _graph([0.0, 1.0, 2.0], [(0.0, 1.0), (1.0, 2.0)], dtype=pl.Float64), _seeded([0])),
    "string ids": (_text_graph, _seeded(["a"])),
    "one hop": (_graph, _seeded([0], hops=1)),
    "three hops": (_graph, _seeded([0], hops=3)),
    "directed": (_graph, [n({"id": IsIn(options=[0])}), e_forward(hops=2), n()]),
    "named seed": (_graph, [n({"id": IsIn(options=[0])}, name="a"), _hop(hops=2), n()]),
    "scalar seed": (_graph, [n({"id": 0}), _hop(hops=2), n()]),
    "other filter": (_graph, [n({"kind": "k"}), _hop(hops=2), n()]),
    "no filter": (_graph, [n(), _hop(hops=2), n()]),
    "filtered end": (_graph, [n({"id": IsIn(options=[0])}), _hop(hops=2), n({"kind": "k"})]),
}


@pytest.mark.parametrize("name", sorted(REJECTED))
def test_rejected_requests_take_the_general_chain(monkeypatch, name):
    build, ops = REJECTED[name]
    on, served = _run(monkeypatch, build(), ops)
    off, _ = _run(monkeypatch, build(), ops, route=False)
    assert not served
    assert _same(on, off), (on, off)


@pytest.mark.route_engaged("polars-khop")
def test_repeated_runs_give_the_same_order(monkeypatch):
    first, served = _run(monkeypatch, _graph(), _seeded([0, 5]))
    assert served
    for _ in range(3):
        again, _served = _run(monkeypatch, _graph(), _seeded([0, 5]))
        assert again[0].equals(first[0]) and again[1].equals(first[1])


@pytest.mark.route_engaged("polars-khop")
def test_a_total_order_with_a_limit_agrees(monkeypatch):
    ops = _seeded([0]) + [rows(table="edges"), order_by([("w", "desc")]), limit(2)]
    on, served = _run(monkeypatch, _graph(), ops)
    off, _ = _run(monkeypatch, _graph(), ops, route=False)
    assert served
    assert on[0]["w"].to_list() == off[0]["w"].to_list() == [5, 2]


def _trace(hops):
    g = graphistry.nodes(pl.DataFrame({"id": [0, 1, 2, 3]}), "id").edges(
        pl.DataFrame({"s": [0, 1, 2], "d": [1, 2, 3]}), "s", "d")
    with index_trace() as steps:
        g.gfql([n({"id": IsIn(options=[0])}), e_undirected(to_fixed_point=False, hops=hops), n()], engine="polars")
    return [(s["served"], s["reason"], s["engine"]) for s in steps if s.get("seam") == "two_hop_ball"]


@pytest.mark.route_engaged("polars-khop")
def test_the_served_route_is_recorded_once():
    assert _trace(2) == [(True, "seeded undirected two-hop", "polars")]


@pytest.mark.parametrize("hops", [1, 3])
def test_a_request_the_route_does_not_take_records_nothing(hops):
    assert _trace(hops) == []


def test_reserved_edge_column_takes_general_path(monkeypatch):
    graph = _graph()
    graph = graph.edges(graph._edges.rename({"w": "__gfql_edge_index__"}), "s", "d")
    result, served = _run(monkeypatch, graph, _seeded([0]))
    fallback, _ = _run(monkeypatch, graph, _seeded([0]), route=False)
    assert not served
    assert result == fallback == "DuplicateError"


@pytest.mark.route_engaged("polars-khop")
def test_physical_order_and_unsorted_limit(monkeypatch):
    ops = _seeded([0, 5])
    for query in [ops, ops + [rows(table="edges"), limit(3)]]:
        on, served = _run(monkeypatch, _graph(), query)
        off, _ = _run(monkeypatch, _graph(), query, route=False)
        assert served
        assert on[0].equals(off[0])
        if query is ops:
            assert on[1].equals(off[1])
        else:
            assert on[0]["w"].to_list() == [0, 1, 2]
