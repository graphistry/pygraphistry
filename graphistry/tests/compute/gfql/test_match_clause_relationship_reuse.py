"""One relationship may fill two roles when the roles sit in different ``MATCH`` clauses, but not within one."""
import pandas as pd
import pytest

import graphistry
from graphistry.compute.gfql.index import index_trace

NODES = pd.DataFrame({"id": [1, 2, 3]})
EDGES = pd.DataFrame({"src": [1, 1, 2], "dst": [1, 2, 3]})  # 1 -> 1 is a loop; 3 has one incoming edge
CASES = {
    "two_hop_count_separate": ("MATCH (a)-[]->(b) MATCH (b)-[]->(c) RETURN count(*) AS n", [(3,)]),
    "two_hop_count_together": ("MATCH (a)-[]->(b)-[]->(c) RETURN count(*) AS n", [(2,)]),
    "converging_separate": (
        "MATCH (a)-[e1]->(x) MATCH (b)-[e2]->(x) WHERE a.id IN [2] RETURN DISTINCT x.id AS n ORDER BY n", [(3,)]),
    "converging_together": (
        "MATCH (a)-[e1]->(x)<-[e2]-(b) WHERE a.id IN [2] RETURN DISTINCT x.id AS n ORDER BY n", []),
}


@pytest.mark.parametrize("engine", ["pandas", "cudf", "polars"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_a_relationship_may_repeat_only_across_match_clauses(case, engine):
    nodes, edges = NODES, EDGES
    if engine != "pandas":
        frames = pytest.importorskip(engine)
        nodes, edges = frames.from_pandas(nodes), frames.from_pandas(edges)
    query, want = CASES[case]
    out = graphistry.nodes(nodes, "id").edges(edges, "src", "dst").gfql(query, engine=engine)._nodes
    out = out if isinstance(out, pd.DataFrame) else out.to_pandas()
    assert [tuple(row) for row in out.itertuples(index=False, name=None)] == want


TYPED_NODES = pd.DataFrame({"id": [1, 2, 3, 40], "k": ["p", "p", "q", "p"]})
TYPED_EDGES = pd.DataFrame({
    "src": [1, 1, 1, 2, 3, 40], "dst": [1, 1, 2, 3, 3, 1], "t": ["R", "S", "R", "R", "S", "R"], "u": ["x", "x", "y", "x", "y", "x"],
})
NODE_FILTERS = [("", "", ""), ("{k: 'p'}", "{k: 'p'}", "{k: 'p'}"), ("{k: 'p'}", "", ""), ("", "", "{k: 'p'}")]
EDGE_FILTERS = [("", ""), ("{t: 'R'}", "{t: 'R'}"), ("{t: 'R'}", "{u: 'x'}")]


def _expected(node_filters, edge_filters, may_repeat):
    kinds = dict(zip(TYPED_NODES["id"], TYPED_NODES["k"]))
    rows = list(TYPED_EDGES.itertuples(index=False))

    def node_ok(value, text):
        return not text or kinds[value] == text[5]

    def edge_ok(row, text):
        return not text or getattr(row, text[1]) == text[5]

    return sum(
        r.dst == s.src and (may_repeat or i != j) and edge_ok(r, edge_filters[0]) and edge_ok(s, edge_filters[1])
        and node_ok(r.src, node_filters[0]) and node_ok(r.dst, node_filters[1]) and node_ok(s.dst, node_filters[2])
        for i, r in enumerate(rows) for j, s in enumerate(rows))


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("indexed", [False, True], ids=["plain", "indexed"])
@pytest.mark.parametrize("engine", ["pandas", "cudf", "polars"])
@pytest.mark.parametrize("edge_filters", EDGE_FILTERS)
@pytest.mark.parametrize("node_filters", NODE_FILTERS)
def test_the_count_route_serves_one_and_two_match_clauses(node_filters, edge_filters, engine, indexed):
    nodes, edges = TYPED_NODES, TYPED_EDGES
    if engine != "pandas":
        frames = pytest.importorskip(engine)
        nodes, edges = frames.from_pandas(nodes), frames.from_pandas(edges)
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    g = g.gfql_index_all(engine=engine) if indexed else g
    (a, b, c), (r, s) = node_filters, edge_filters
    apart = f"MATCH (a {a})-[{r}]->(b {b}) MATCH (b)-[{s}]->(c {c}) RETURN count(*) AS n"
    together = f"MATCH (a {a})-[{r}]->(b {b})-[{s}]->(c {c}) RETURN count(*) AS n"
    answers = [_expected(node_filters, edge_filters, may_repeat) for may_repeat in (True, False)]
    assert answers[0] > answers[1]
    for query, want in zip((apart, together), answers):
        with index_trace() as trace:
            out = g.gfql(query, engine=engine)._nodes
        assert int(out["n"][0]) == want
        assert any(step.get("seam") == "two_hop_count" and step.get("served") for step in map(dict, trace))


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
@pytest.mark.parametrize("seeds, want", [
    ("a.id IN [2]", [3]), ("b.id IN [2]", [3]), ("a.id IN [2] AND b.id IN [2]", [3]), ("a.id IN [1] AND b.id IN [2]", []),
])
def test_the_converging_route_serves_two_match_clauses(seeds, want, lazy):
    pl = pytest.importorskip("polars")
    nodes, edges = pl.from_pandas(NODES), pl.from_pandas(EDGES)
    nodes, edges = (nodes.lazy(), edges.lazy()) if lazy else (nodes, edges)
    query = f"MATCH (a)-[e1]->(x) MATCH (b)-[e2]->(x) WHERE {seeds} RETURN DISTINCT x.id AS n ORDER BY n"
    with index_trace() as trace:
        out = graphistry.nodes(nodes, "id").edges(edges, "src", "dst").gfql(query, engine="polars")._nodes
    assert out.lazy().collect()["n"].to_list() == want
    assert any(step.get("seam") == "seeded_lazy_converging" and step.get("served") for step in map(dict, trace))
