"""routes_off(["cypher-fast"]) must also switch off the fast routes the
dispatcher imports at call time (#2990).

The lazy seeded two-hop and converging two-hop routes are imported inside the
dispatcher, so the switch's fixed list of module-level functions never reached
them: a routes_off comparison ran those routes on both sides and could not
fail for them. These tests assert no call-time-imported lazy route (and no
non-general-pipeline seam) serves inside routes_off(["cypher-fast"]) (with
GFQL_ROUTES_OFF unset), and that those same queries do serve via a lazy route
outside it, so the assertions can actually fail.
"""
import pytest

import graphistry
from graphistry.compute.gfql.index import index_trace
from graphistry.tests.compute.gfql.routes.switch import routes_off

pl = pytest.importorskip("polars")

LAZY_SEAMS = {
    "seeded_lazy_two_hop",
    "seeded_lazy_converging",
    "seeded_three_hop",
    "lazy_hop_rows",
}
GENERAL_PIPELINE_SEAMS = {"rows_bindings_skip_traversal"}

TWO_HOP_QUERY = (
    "MATCH (a {id: 0})-[r {rel: 'F'}]->(b)-[q {rel: 'F'}]->(c) "
    "RETURN DISTINCT c.id AS i"
)
CONVERGING_QUERY = (
    "MATCH (a)-[e1 {edge_type: 'T'}]->(x)<-[e2 {edge_type: 'T'}]-(b) "
    "WHERE a.id IN [0] AND b.id IN [2] "
    "RETURN DISTINCT x.id AS entity_id"
)


def _two_hop_graph():
    nodes = pl.DataFrame({"id": [0, 1, 2]}).lazy()
    edges = pl.DataFrame({"s": [0, 1], "d": [1, 2], "rel": ["F", "F"]}).lazy()
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _converging_graph():
    nodes = pl.DataFrame({"id": list(range(6))}).lazy()
    edges = pl.DataFrame({
        "src": [0, 2, 0, 0, 2, 3],
        "dst": [1, 1, 1, 4, 4, 4],
        "edge_type": ["T"] * 6,
    }).lazy()
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


def _served_seams(g, query):
    with index_trace() as trace:
        result = g.gfql(query, engine="polars")
    served = [dict(step).get("seam") for step in trace if dict(step).get("served")]
    return served, result


@pytest.mark.parametrize(
    "graph_factory,query,expected_rows",
    [
        (_two_hop_graph, TWO_HOP_QUERY, [(2,)]),
        (_converging_graph, CONVERGING_QUERY, [(1,), (4,)]),
    ],
)
def test_routes_off_cypher_fast_disables_lazy_routes(monkeypatch, graph_factory, query, expected_rows):
    monkeypatch.delenv("GFQL_ROUTES_OFF", raising=False)
    g = graph_factory()
    served_outside, _ = _served_seams(g, query)
    assert set(served_outside) & LAZY_SEAMS, "positive control: a lazy fast route must serve outside routes_off"
    with routes_off(["cypher-fast"]):
        served_inside, result = _served_seams(g, query)
    assert set(served_inside).isdisjoint(LAZY_SEAMS)
    assert set(served_inside) <= GENERAL_PIPELINE_SEAMS
    out = result._nodes
    if isinstance(out, pl.LazyFrame):
        out = out.collect()
    assert [tuple(row) for row in out.iter_rows()] == expected_rows
