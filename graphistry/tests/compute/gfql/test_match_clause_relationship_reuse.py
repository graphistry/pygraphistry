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


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_the_degree_table_count_keeps_a_loop_reused_across_match_clauses(engine, monkeypatch):
    """Dense ids plus per-type column stats reach the precomputed-degree shortcut, which the other cases never do."""
    from graphistry.compute import gfql_fast_paths

    nodes = pd.DataFrame({"id": [0, 1, 2]})
    edges = pd.DataFrame({"s": [0, 1, 2], "d": [1, 2, 2], "type": ["K", "K", "K"]})
    if engine != "pandas":
        frames = pytest.importorskip(engine)
        nodes, edges = frames.from_pandas(nodes), frames.from_pandas(edges)
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d").gfql_index_col_stats(
        edge_type_column="type", engine=engine)
    facts, real = [], gfql_fast_paths._two_hop_equal_domain_dense_total

    def spy(*args, **kwargs):
        facts.append(kwargs.get("degree_fact"))
        return real(*args, **kwargs)

    monkeypatch.setattr(gfql_fast_paths, "_two_hop_equal_domain_dense_total", spy)
    apart = "MATCH (a)-[:K]->(b) MATCH (b)-[:K]->(c) RETURN count(*) AS n"
    together = "MATCH (a)-[:K]->(b)-[:K]->(c) RETURN count(*) AS n"
    for query, want in ((apart, 3), (together, 2)):
        assert int(g.gfql(query, engine=engine)._nodes["n"][0]) == want
    assert len(facts) == 2 and all(fact is not None for fact in facts), facts


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("engine", ["pandas", "cudf", "polars"])
@pytest.mark.parametrize("seam, query, want", [
    ("two_hop_count", "MATCH (a) MATCH (a)-[]->(b)-[]->(c) RETURN count(*) AS n", [(2,)]),
    ("seeded_lazy_converging",
     "MATCH (a) MATCH (a)-[e1]->(x)<-[e2]-(b) WHERE a.id IN [2] RETURN DISTINCT x.id AS n ORDER BY n", []),
])
def test_relationships_in_one_later_clause_still_may_not_repeat(seam, query, want, engine):
    """Two relationships share a clause that is not the first one: a clause number above zero is not "separate"."""
    nodes, edges = NODES, EDGES
    if engine != "pandas":
        frames = pytest.importorskip(engine)
        nodes, edges = frames.from_pandas(nodes), frames.from_pandas(edges)
    with index_trace() as trace:
        out = graphistry.nodes(nodes, "id").edges(edges, "src", "dst").gfql(query, engine=engine)._nodes
    out = out if isinstance(out, pd.DataFrame) else out.to_pandas()
    assert [tuple(row) for row in out.itertuples(index=False, name=None)] == want
    if seam == "two_hop_count" or engine == "polars":  # the converging route is Polars only
        assert any(step.get("seam") == seam and step.get("served") for step in map(dict, trace))


@pytest.mark.route_engaged("cypher-fast")
def test_the_eager_fallback_count_keeps_a_loop_reused_across_match_clauses():
    """An edge column named like a degree counter sends distinct node domains past the fused Polars plan."""
    pl = pytest.importorskip("polars")
    from graphistry.compute import gfql_fast_paths

    edges = pl.from_pandas(TYPED_EDGES.assign(**{gfql_fast_paths._TWO_HOP_IN_COUNT_COL: 0}))
    g = graphistry.nodes(pl.from_pandas(TYPED_NODES), "id").edges(edges, "src", "dst")
    node_filters = ("{k: 'p'}", "", "")
    query = "MATCH (a {k: 'p'})-[]->(b) MATCH (b)-[]->(c) RETURN count(*) AS n"
    with index_trace() as trace:
        out = g.gfql(query, engine="polars")._nodes
    assert int(out["n"][0]) == _expected(node_filters, ("", ""), True)
    assert any(step.get("seam") == "two_hop_count" and step.get("served") for step in map(dict, trace))


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("edge_filters", EDGE_FILTERS)
@pytest.mark.parametrize("node_filters", NODE_FILTERS)
def test_the_gpu_count_route_serves_one_and_two_match_clauses(node_filters, edge_filters):
    """The GPU target skips the dense shortcut and always takes the fused plan, which gets its own correction."""
    pytest.importorskip("cudf_polars")  # importable only in the polars-gpu lane
    pl = pytest.importorskip("polars")
    g = graphistry.nodes(pl.from_pandas(TYPED_NODES), "id").edges(pl.from_pandas(TYPED_EDGES), "src", "dst")
    (a, b, c), (r, s) = node_filters, edge_filters
    apart = f"MATCH (a {a})-[{r}]->(b {b}) MATCH (b)-[{s}]->(c {c}) RETURN count(*) AS n"
    together = f"MATCH (a {a})-[{r}]->(b {b})-[{s}]->(c {c}) RETURN count(*) AS n"
    answers = [_expected(node_filters, edge_filters, may_repeat) for may_repeat in (True, False)]
    for query, want in zip((apart, together), answers):
        with index_trace() as trace:
            out = g.gfql(query, engine="polars-gpu")._nodes
        assert int(out["n"][0]) == want
        assert any(step.get("seam") == "two_hop_count" and step.get("served") for step in map(dict, trace))
