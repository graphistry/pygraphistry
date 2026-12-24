"""NaN is missing on the general Polars path; the other fast routes must answer the same way.

Ids are integers throughout, so only property values carry the ``NaN``."""
import pytest

import graphistry
from graphistry.tests.compute.gfql.engagement import fast_path_decisions

pl = pytest.importorskip("polars")

NAN = float("nan")
FRAMES = pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])


def _check(nodes, edges, query, expected, lazy):
    if lazy:
        nodes, edges = nodes.lazy(), edges.lazy()
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    out = g.gfql(query, engine="polars")._nodes
    if isinstance(out, pl.LazyFrame):
        out = out.collect()
    assert out.rows() == expected, (query, fast_path_decisions(g, query, engine="polars"))


def _paths():
    nodes = pl.DataFrame({"id": [0, 1, 2, 3, 4, 5], "score": [1.0, 1.0, NAN, 1.0, NAN, 1.0]})
    edges = pl.DataFrame({"s": [0, 1, 1, 0, 4], "d": [1, 2, 3, 4, 5], "rel": ["F"] * 5,
                          "w": [1.0, NAN, 1.0, 1.0, 1.0]})
    return nodes, edges


TWO_HOP = "MATCH (a {id: 0})-[r {rel: 'F'}]->(b)-[q {rel: 'F'}]->(c) WHERE %s RETURN DISTINCT c.id AS i ORDER BY i"
CASES = {
    "two_hop_target": (TWO_HOP % "c.score > 0", [(3,), (5,)]),
    "two_hop_middle": (TWO_HOP % "b.score > 0", [(2,), (3,)]),
    "two_hop_edge": (TWO_HOP % "q.w > 0", [(3,), (5,)]),
    "grouped": ("MATCH (a)-[r {rel: 'F'}]->(b) WHERE b.score > 0 RETURN a.id AS i, count(*) AS n ORDER BY i",
                [(0, 1), (1, 1), (4, 1)]),
    "grouped_key": ("MATCH (a)-[r {rel: 'F'}]->(b) RETURN b.score AS v, count(*) AS n ORDER BY v",
                    [(1.0, 3), (None, 2)]),
    "two_hop_count": ("MATCH (a)-[r {rel: 'F'}]->(b)-[q {rel: 'F'}]->(c) WHERE c.score > 0 RETURN count(*) AS n",
                      [(2,)]),
}


@FRAMES
@pytest.mark.parametrize("case", sorted(CASES))
def test_nan_is_missing_in_a_fast_route(case, lazy):
    query, expected = CASES[case]
    _check(*_paths(), query, expected, lazy)


@FRAMES
def test_nan_is_missing_in_the_two_star_route(lazy):
    nodes = pl.DataFrame({"id": [1, 2, 3, 4], "kind": ["P", "P", "I", "C"], "city": [None, None, None, "x"],
                          "score": [1.0, NAN, 1.0, 1.0]})
    edges = pl.DataFrame({"s": [1, 2, 1, 2], "d": [3, 3, 4, 4], "rel": ["A", "A", "B", "B"]})
    query = ("MATCH (p {kind: 'P'})-[{rel: 'A'}]->(i {kind: 'I'}), (p)-[{rel: 'B'}]->(c {kind: 'C'}) "
             "WHERE p.score > 0 RETURN c.city AS city, count(p) AS n ORDER BY n DESC, city LIMIT 5")
    _check(nodes, edges, query, [("x", 1)], lazy)
