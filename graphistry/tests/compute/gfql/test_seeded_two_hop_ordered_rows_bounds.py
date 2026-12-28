"""The ordered-rows route must hand the suffix exactly min(paths, SKIP + LIMIT) rows. No skips.

Seam: the route imports ``graphistry.compute.chain.chain`` when it runs the remaining ORDER BY / SKIP / LIMIT, so a
spy on that function sees the rows the route built. A route that builds extra rows returns the same answer (LIMIT runs
afterwards) and fails only here.

Paths from 0: 3 four times, 4 twice, 5 once (parallel edges on both hops).
"""
import importlib

import pytest

pytest.importorskip("polars")
pytestmark = pytest.mark.route_engaged("cypher-fast")

import graphistry
from graphistry.compute.ast import ASTCall
from graphistry.compute.gfql.index import index_trace

EDGES = [(0, 1), (0, 1), (0, 2), (1, 3), (1, 4), (2, 3), (2, 3), (2, 5), (4, 5)]
ALL = [3, 3, 3, 3, 4, 4, 5]
SCORE = [0, 50, 40, 30, 20, 10]
M = "MATCH (a {id: %s})-[]->()-[]->(d) RETURN d.id AS key ORDER BY key"
Q = M % "0"


def graph(dtype=None, key=lambda i: i):
    import polars as pl

    dtype = dtype or pl.Int64
    nodes = pl.DataFrame({"id": pl.Series([key(i) for i in range(6)], dtype=dtype), "score": SCORE})
    edges = pl.DataFrame({
        "src": pl.Series([key(s) for s, _ in EDGES], dtype=dtype),
        "dst": pl.Series([key(d) for _, d in EDGES], dtype=dtype)})
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


def check(monkeypatch, g, query, rows, built, **kwargs):
    """Rows by hand, the general path's rows, and the number of rows the route built."""
    module = importlib.import_module("graphistry.compute.chain")
    real = module.chain
    seen = []

    def spy(plottable, ops, *args, **kw):
        if isinstance(ops, list) and ops and isinstance(ops[0], ASTCall) and ops[0].function == "order_by":
            seen.append(plottable._nodes.height)
        return real(plottable, ops, *args, **kw)

    monkeypatch.delenv("GFQL_ROUTES_OFF", raising=False)
    monkeypatch.setattr(module, "chain", spy)
    with index_trace() as trace:
        out = g.gfql(query, engine="polars", **kwargs)._nodes
    monkeypatch.setattr(module, "chain", real)
    assert any(s.get("seam") == "seeded_lazy_two_hop" and s.get("served") for s in map(dict, trace)), query
    assert out["key"].to_list() == rows, (query, out)
    assert seen == [built], (query, "rows built by the route: %s, wanted %d" % (seen, built))
    monkeypatch.setenv("GFQL_ROUTES_OFF", "cypher-fast")
    general = g.gfql(query, engine="polars", **kwargs)._nodes
    monkeypatch.delenv("GFQL_ROUTES_OFF")
    assert general.dtypes == out.dtypes and general.rows() == out.rows(), (query, out, general)


@pytest.mark.parametrize("suffix,rows,built", [
    (" LIMIT 3", [3, 3, 3], 3),
    (" LIMIT 5", [3, 3, 3, 3, 4], 5),
    (" SKIP 2 LIMIT 3", [3, 3, 4], 5),
    (" DESC LIMIT 2", [5, 4], 2),
    (" LIMIT 1000", ALL, 7),
    (" SKIP 6 LIMIT 1000", [5], 7),
    (" LIMIT 0", [], 0),
])
def test_the_route_builds_no_more_than_it_needs(monkeypatch, suffix, rows, built):
    check(monkeypatch, graph(), Q + suffix, rows, built)


@pytest.mark.parametrize("kind", ["string", "uint32"])
def test_other_id_types(monkeypatch, kind):
    import polars as pl

    if kind == "string":
        g, seed, rows = graph(pl.String, lambda i: "n%d" % i), "'n0'", ["n3", "n3", "n3", "n3", "n4"]
    else:
        g, seed, rows = graph(pl.UInt32), "0", [3, 3, 3, 3, 4]
    check(monkeypatch, g, M % seed + " LIMIT 5", rows, 5)


@pytest.mark.parametrize("target,suffix,rows,built", [
    ("{score: 20}", " LIMIT 1000", [4, 4], 2),
    ("{score: 30}", " SKIP 1 LIMIT 2", [3, 3], 3),
    ("{score: 99}", " LIMIT 5", [], 0),
])
def test_a_filter_on_the_target(monkeypatch, target, suffix, rows, built):
    check(monkeypatch, graph(), Q.replace("->(d)", "->(d %s)" % target) + suffix, rows, built)


def test_parameters_for_skip_and_limit(monkeypatch):
    g = graph()
    query = Q + " SKIP $s LIMIT $n"
    check(monkeypatch, g, query, [3, 3], 3, params={"s": 1, "n": 2})
    check(monkeypatch, g, query, [4, 4, 5], 7, params={"s": 4, "n": 9})
