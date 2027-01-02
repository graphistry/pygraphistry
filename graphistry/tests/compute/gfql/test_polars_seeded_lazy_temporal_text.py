"""Seeded lazy hops decline, as the general path does, when a returned value is temporal-constructor text."""
import pytest

import graphistry
from graphistry.compute.gfql.index import index_trace
from graphistry.tests.compute.gfql.routes.switch import routes_off

pl = pytest.importorskip("polars")

TEMPORAL = "date({year: 2020, month: 1, day: 2})"
ONE_HOP = "MATCH (a {id: 0})-[r {rel: 'F'}]->(b) RETURN b.s AS s"
TWO_HOP = "MATCH (a {id: 0})-[r {rel: 'F'}]->(b)-[q {rel: 'F'}]->(c) RETURN DISTINCT c.s AS s"
SEAMS = {ONE_HOP: "seeded_typed_hop", TWO_HOP: "seeded_lazy_two_hop"}


def _graph(texts):
    nodes = pl.DataFrame({"id": [0, 1, 2, 3], "s": texts}).lazy()
    edges = pl.DataFrame({"src": [0, 1, 0], "dst": [1, 2, 3], "rel": ["F", "F", "G"]}).lazy()
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


def _outcome(g, query):
    try:
        return "rows", g.gfql(query, engine="polars")._nodes.lazy().collect().rows()
    except NotImplementedError:
        return "declined", None


def _served(trace, seam):
    return any(step.get("seam") == seam and step.get("served") for step in map(dict, trace))


@pytest.mark.parametrize("query", [ONE_HOP, TWO_HOP], ids=["one_hop", "two_hop"])
def test_returned_temporal_text_matches_the_general_path(query):
    g = _graph(["x", TEMPORAL, TEMPORAL, "y"])
    with index_trace() as trace:
        fast = _outcome(g, query)
    with routes_off(["cypher-fast"]):
        general = _outcome(g, query)
    assert fast == general == ("declined", None)
    assert not _served(trace, SEAMS[query])


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("query, want", [(ONE_HOP, [("y",)]), (TWO_HOP, [("z",)])], ids=["one_hop", "two_hop"])
def test_temporal_text_outside_the_returned_rows_keeps_the_route(query, want):
    # Node 3 holds the text but is reached only over an edge of another type.
    g = _graph(["x", "y", "z", TEMPORAL])
    with index_trace() as trace:
        out = g.gfql(query, engine="polars")._nodes.lazy().collect().rows()
    assert out == want
    assert _served(trace, SEAMS[query])


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("query, want", [
    ("MATCH (a {id: 0})-[r {rel: 'F'}]->(b) RETURN b.id AS i", [(1,)]),
    ("MATCH (a {id: 0})-[r {rel: 'F'}]->(b)-[q {rel: 'F'}]->(c) RETURN DISTINCT c.id AS i", [(2,)]),
], ids=["one_hop", "two_hop"])
def test_temporal_text_in_a_column_not_returned_keeps_the_route(query, want):
    g = _graph([TEMPORAL] * 4)
    with index_trace() as trace:
        out = g.gfql(query, engine="polars")._nodes.lazy().collect().rows()
    assert out == want
    assert _served(trace, "seeded_typed_hop" if "DISTINCT" not in query else "seeded_lazy_two_hop")
