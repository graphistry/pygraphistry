"""Seeded two-hop rows per path: ORDER BY target id, LIMIT. Rows written by hand.

Base paths from 0: via 1 (two parallel first edges) to 3 and 4; via 2 to 3 (two parallel second edges) and 5.
So 3 appears 4 times, 4 twice, 5 once. 9 and 7 are not nodes. 4->5 only matters when 1 is also a seed.
"""
import pytest

import graphistry
from graphistry.compute.gfql.index import index_trace

pytest.importorskip("polars")
pytestmark = pytest.mark.route_engaged("cypher-fast")

EDGES = [(0, 1), (0, 1), (0, 2), (1, 3), (1, 4), (2, 3), (2, 3), (2, 5), (0, 9), (9, 4), (1, 7), (4, 5)]
ALL = [3, 3, 3, 3, 4, 4, 5]
A = "MATCH (a {id: 0})-[]->()-[]->(d) RETURN d.id AS key ORDER BY key"
TWO_SEEDS = "MATCH (a)-[]->()-[]->(d) WHERE a.id IN [0, 1] RETURN d.id AS key ORDER BY key LIMIT 1000"
FILTERED = "MATCH (a {id: 0})-[{t: '%s'}]->()-[{t: '%s'}]->(d) RETURN d.id AS key ORDER BY key LIMIT 1000"
LOOP, TWICE, GLOOP = [(0, 0, "F")], [(0, 0, "F"), (0, 0, "F")], [(0, 0, "G")]

CASES = {  # name: (query, extra edges, keys, route expected)
    "all": (A + " LIMIT 1000", [], ALL, True),
    "limit inside a tie": (A + " LIMIT 3", [], [3, 3, 3], True),
    "limit on a tie boundary": (A + " LIMIT 4", [], [3, 3, 3, 3], True),
    "limit across a tie": (A + " LIMIT 5", [], [3, 3, 3, 3, 4], True),
    "skip": (A + " SKIP 3 LIMIT 3", [], [3, 4, 4], True),
    "skip past the end": (A + " SKIP 7 LIMIT 3", [], [], True),
    "descending": (A + " DESC LIMIT 4", [], [5, 4, 4, 3], True),
    "limit zero": (A + " LIMIT 0", [], [], True),
    "no such seed": (A.replace("{id: 0}", "{id: 8}") + " LIMIT 5", [], [], True),
    "two seeds": (TWO_SEEDS, [], [3, 3, 3, 3, 4, 4, 5, 5], True),
    "loop at a middle": (A + " LIMIT 1000", [(2, 2, "F")], [2] + ALL, True),
    "loop at the seed": (A + " LIMIT 1000", LOOP, [1, 1, 2] + ALL, True),
    "two loops at the seed": (A + " LIMIT 1000", TWICE, [0, 0, 1, 1, 1, 1, 2, 2] + ALL, True),
    "loop matches the first filter only": (FILTERED % ("G", "F"), GLOOP, [1, 1, 2], True),
    "loop matches both filters": (FILTERED % ("G", "G"), GLOOP, [], True),
}


def graph(extra, lazy, ids=(0, 1, 2, 3, 4, 5)):
    import polars as pl

    nodes = pl.DataFrame({"id": list(ids), "kind": ["n%d" % i for i in ids]})
    rows = [(s, d, "F") for s, d in EDGES] + list(extra)
    edges = pl.DataFrame(rows, schema={"src": pl.Int64, "dst": pl.Int64, "t": pl.String}, orient="row")
    if lazy:
        nodes, edges = nodes.lazy(), edges.lazy()
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


def run(g, query):
    import polars as pl

    with index_trace() as trace:
        out = g.gfql(query, engine="polars")._nodes
    out = out.collect() if isinstance(out, pl.LazyFrame) else out
    served = any(s.get("seam") == "seeded_lazy_two_hop" and s.get("served") for s in map(dict, trace))
    return out, served


def general(monkeypatch, g, query):
    monkeypatch.setenv("GFQL_ROUTES_OFF", "cypher-fast")
    out, served = run(g, query)
    assert not served
    return out


def same(a, b):
    assert a.columns == b.columns and a.dtypes == b.dtypes and a.rows() == b.rows(), (a, b)


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
@pytest.mark.parametrize("name", sorted(CASES))
def test_hand_rows_and_general_path(monkeypatch, name, lazy):
    query, extra, want, routed = CASES[name]
    out, served = run(graph(extra, lazy), query)
    assert out.columns == ["key"] and out["key"].to_list() == want, (name, out)
    assert served is routed, (name, served)
    same(out, general(monkeypatch, graph(extra, lazy), query))


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_separate_match_clauses_may_reuse_the_loop(monkeypatch, lazy):
    query = "MATCH (a {id: 0})-[]->(b) MATCH (b)-[]->(d) RETURN d.id AS key ORDER BY key LIMIT 1000"
    out, served = run(graph(LOOP, lazy), query)
    assert served and out["key"].to_list() == [0, 1, 1, 2] + ALL, (served, out)
    same(out, general(monkeypatch, graph(LOOP, lazy), query))


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_reversed_direction_counts_paths_into_the_seed(monkeypatch, lazy):
    query = "MATCH (a {id: 3})<-[]-()<-[]-(d) RETURN d.id AS key ORDER BY key LIMIT 3"
    out, _ = run(graph([], lazy), query)
    assert out["key"].to_list() == [0, 0, 0], out
    same(out, general(monkeypatch, graph([], lazy), query))


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_a_second_order_key_cannot_change_the_cut(monkeypatch, lazy):
    query = ("MATCH (a {id: 0})-[]->()-[]->(d) RETURN d.id AS key, d.kind AS k "
             "ORDER BY key, k DESC LIMIT 5")
    out, served = run(graph([], lazy), query)
    assert served and out.rows() == [(3, "n3")] * 4 + [(4, "n4")], (served, out)
    same(out, general(monkeypatch, graph([], lazy), query))


@pytest.mark.parametrize("name,query,extra,ids", [
    ("duplicate node id", A + " LIMIT 1000", [], (0, 1, 2, 3, 3, 4, 5)),
    ("first key is not the id",
     "MATCH (a {id: 0})-[]->()-[]->(d) RETURN d.id AS key, d.kind AS k ORDER BY k, key LIMIT 3", [], (0, 1, 2, 3, 4, 5)),
    ("no limit", A, [], (0, 1, 2, 3, 4, 5)),
    ("distinct with a seed loop",
     "MATCH (a {id: 0})-[]->()-[]->(d) RETURN DISTINCT d.id AS key ORDER BY key", LOOP, (0, 1, 2, 3, 4, 5)),
], ids=["duplicate-node-id", "first-key-not-id", "no-limit", "distinct-seed-loop"])
def test_these_decline_and_stay_right(monkeypatch, name, query, extra, ids):
    out, served = run(graph(extra, False, ids), query)
    assert not served, name
    same(out, general(monkeypatch, graph(extra, False, ids), query))


def test_distinct_is_still_served():
    out, served = run(graph([], False), "MATCH (a {id: 0})-[]->()-[]->(d) RETURN DISTINCT d.id AS key ORDER BY key")
    assert served and out["key"].to_list() == [3, 4, 5]
