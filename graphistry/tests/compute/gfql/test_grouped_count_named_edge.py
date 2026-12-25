"""The single-hop grouped route with a named relationship: ``count(e)`` and the endpoint keys ``e.s`` / ``e.d``."""
import pandas as pd
import pytest

import graphistry
from graphistry.compute.gfql.index import index_trace
from graphistry.tests.compute.gfql.engagement import fast_path_decisions
from graphistry.tests.compute.gfql.routes.switch import routes_off

NODES = pd.DataFrame({"id": [1, 2, 3, 4], "kind": ["p", "p", "q", "q"], "age": [10, 20, 30, 40]})
# parallel edges, a self loop, a second type, a dangling source and a dangling destination
EDGES = pd.DataFrame({
    "s": [1, 1, 1, 2, 3, 3, 9, 1, 2],
    "d": [2, 2, 3, 3, 3, 4, 1, 9, 4],
    "t": ["R", "R", "R", "R", "R", "S", "R", "R", "R"],
    "w": list(range(9)),
})
ENGINES = ["pandas", "polars"]
R = "MATCH (a)-[e {t: 'R'}]->(b) "
SERVED = {
    "count_edge": R + "RETURN a.id AS id, count(e) AS n ORDER BY n DESC, id",
    "count_star": R + "RETURN a.id AS id, count(*) AS n ORDER BY n DESC, id",
    "count_node": R + "RETURN b.id AS id, count(a) AS n ORDER BY n DESC, id",
    "source_key": R + "RETURN e.s AS id, count(e) AS n ORDER BY n DESC, id",
    "destination_key": R + "RETURN e.d AS id, count(*) AS n ORDER BY n DESC, id",
    "filtered_end": "MATCH (a)-[e]->(b {kind: 'q'}) RETURN a.kind AS kind, count(e) AS n ORDER BY n DESC, kind",
    "node_sum": R + "RETURN a.kind AS kind, sum(b.age) AS total ORDER BY kind",
    "limit": R + "RETURN e.s AS id, count(e) AS n ORDER BY n DESC, id LIMIT 2",
}
DECLINED = {
    "no_order": R + "RETURN a.id AS id, count(e) AS n",
    "partial_order": R + "RETURN a.id AS id, count(e) AS n ORDER BY n DESC",
    "distinct_edge": R + "RETURN a.id AS id, count(DISTINCT e) AS n ORDER BY id",
    "edge_property_sum": R + "RETURN a.id AS id, sum(e.w) AS n ORDER BY id",
    "edge_property_key": R + "RETURN e.w AS key, count(e) AS n ORDER BY key",
}


def _graph(engine, lazy=False):
    nodes, edges = NODES, EDGES
    if engine == "polars":
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(NODES), pl.from_pandas(EDGES)
        if lazy:
            nodes, edges = nodes.lazy(), edges.lazy()
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _answer(g, query, engine):
    out = g.gfql(query, engine=engine)._nodes
    if engine == "polars":
        pl = pytest.importorskip("polars")
        out = (out.collect() if isinstance(out, pl.LazyFrame) else out).to_pandas()
    return list(out.columns), [tuple(row) for row in out.itertuples(index=False, name=None)]


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("name", sorted(SERVED))
def test_named_edge_grouped_counts_match_the_general_path(name, engine):
    query = SERVED[name]
    assert fast_path_decisions(_graph(engine), query, engine=engine).get("single_hop_grouped_aggregate") is True
    served = _answer(_graph(engine), query, engine)
    with routes_off(["cypher-fast"]):
        general = _answer(_graph(engine), query, engine)
    assert served == general
    assert served[1], name


@pytest.mark.route_engaged("cypher-fast")
def test_named_edge_grouped_counts_on_lazy_inputs():
    query = SERVED["source_key"]
    assert _answer(_graph("polars", lazy=True), query, "polars") == _answer(_graph("polars"), query, "polars")


@pytest.mark.parametrize("engine", ENGINES)
def test_endpoint_keys_count_only_edges_with_both_endpoints(engine):
    assert _answer(_graph(engine), SERVED["source_key"], engine)[1] == [(1, 3), (2, 2), (3, 1)]
    assert _answer(_graph(engine), SERVED["destination_key"], engine)[1] == [(3, 3), (2, 2), (4, 1)]


@pytest.mark.parametrize("name", sorted(DECLINED))
def test_other_uses_of_the_edge_alias_decline(name):
    decisions = fast_path_decisions(_graph("pandas"), DECLINED[name], engine="pandas")
    assert decisions.get("single_hop_grouped_aggregate") is not True


LAZY_QUERIES = [
    SERVED["count_edge"], SERVED["filtered_end"], SERVED["node_sum"],
    "MATCH (a)-[{t: 'R'}]->(b) RETURN b.id AS id, count(a) AS n ORDER BY n DESC, id",
]


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("query", LAZY_QUERIES)
def test_lazy_inputs_collect_only_the_columns_the_query_uses(monkeypatch, query):
    pl = pytest.importorskip("polars")
    nodes = pl.from_pandas(NODES).with_columns(pl.lit("x").alias("payload"))
    edges = pl.from_pandas(EDGES).with_columns(pl.lit("x").alias("payload"))
    want = _answer(graphistry.nodes(nodes, "id").edges(edges, "s", "d"), query, "polars")
    collected = []
    original = pl.LazyFrame.collect

    def spy(frame, *args, **kwargs):
        out = original(frame, *args, **kwargs)
        collected.append(out.columns)
        return out

    lazy = graphistry.nodes(nodes.lazy(), "id").edges(edges.lazy(), "s", "d")
    monkeypatch.setattr(pl.LazyFrame, "collect", spy)
    got = _answer(lazy, query, "polars")
    monkeypatch.undo()
    assert got == want
    assert collected and not any("payload" in columns for columns in collected)


def test_lazy_nan_group_key_matches_eager():
    pl = pytest.importorskip("polars")
    nodes = pl.DataFrame({"id": [1, 2, 3, 4], "score": [1.0, float("nan"), 1.0, float("nan")]})
    edges = pl.from_pandas(EDGES)
    query = R + "RETURN a.score AS key, count(e) AS n ORDER BY n DESC, key"
    eager = graphistry.nodes(nodes, "id").edges(edges, "s", "d").gfql(query, engine="polars")._nodes
    lazy = graphistry.nodes(nodes.lazy(), "id").edges(edges.lazy(), "s", "d").gfql(query, engine="polars")._nodes
    assert lazy.equals(eager)


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("engine", ENGINES)
def test_a_forced_index_keeps_the_indexed_traversal(engine):
    graph = _graph(engine).gfql_index_all(engine=engine)
    served, answers = {}, {}
    for policy in ("use", "force"):
        with index_trace() as steps:
            out = graph.gfql(SERVED["source_key"], engine=engine, index_policy=policy)._nodes
        served[policy] = any(
            step.get("seam") == "single_hop_grouped_aggregate" and step.get("served") for step in map(dict, steps))
        answers[policy] = [tuple(row) for row in (out if engine == "pandas" else out.to_pandas()).values.tolist()]
    assert served == {"use": True, "force": False}
    assert answers["use"] == answers["force"]


@pytest.mark.parametrize("engine", ["pandas", "cudf"])
@pytest.mark.parametrize("hook", ["prechain", "precall"])
def test_a_policy_still_applies_to_named_relationship_counts(engine, hook):
    from graphistry.compute.gfql.policy import PolicyException

    nodes, edges = pd.DataFrame({"id": [1, 2, 3]}), pd.DataFrame({"s": [1, 2, 3], "d": [2, 3, 1]})
    if engine != "pandas":
        frames = pytest.importorskip(engine)
        nodes, edges = frames.from_pandas(nodes), frames.from_pandas(edges)

    def deny(context):
        raise PolicyException(hook, "not allowed")

    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    query = "MATCH (a)-[r]->(b) RETURN b.id AS id, count(a) AS n ORDER BY n DESC, id"
    with pytest.raises(PolicyException):
        g.gfql(query, engine=engine, policy={hook: deny})


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("engine", ENGINES)
def test_count_of_an_expression_is_not_a_count_of_relationships(engine):
    """A null inside the expression is not counted, so this shape must not be answered as ``count(*)``."""
    nodes = pd.DataFrame({"id": [1, 2, 3], "score": [1.0, None, 2.0]})
    edges = pd.DataFrame({"s": [1, 2, 3, 2], "d": [2, 3, 1, 1]})
    if engine == "polars":
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    query = "MATCH (a)-[e]->(b) RETURN b.id AS id, count(a.score + 0) AS n ORDER BY n DESC, id"
    assert fast_path_decisions(g, query, engine=engine).get("single_hop_grouped_aggregate") is not True
    assert _answer(g, query, engine)[1] == [(1, 1), (2, 1), (3, 0)]


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("query", [
    "MATCH (a)-[e]->(b) RETURN e.s AS id, count(a) AS n ORDER BY n DESC, id",
    "MATCH (a)-[e]->(b) RETURN e.d AS id, count(a) AS n ORDER BY n DESC, id",
], ids=["source_key", "destination_key"])
@pytest.mark.parametrize("node_type, edge_type", [("int32", "int64"), ("int64", "int32")])
def test_an_endpoint_key_of_another_width_keeps_the_general_result_type(node_type, edge_type, query):
    nodes = pd.DataFrame({"id": pd.Series([1, 2, 3], dtype=node_type)})
    edges = pd.DataFrame({"s": pd.Series([1, 2, 3, 1], dtype=edge_type), "d": pd.Series([2, 3, 1, 2], dtype=edge_type)})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    assert fast_path_decisions(g, query, engine="pandas").get("single_hop_grouped_aggregate") is not True
    out = g.gfql(query, engine="pandas")._nodes
    with routes_off(["cypher-fast"]):
        general = g.gfql(query, engine="pandas")._nodes
    pd.testing.assert_frame_equal(out, general)


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("query", [
    "MATCH (a)-[]->(b) RETURN b.score AS score, count(a) AS n ORDER BY n DESC, score",
    "MATCH (a)-[e]->(b) RETURN b.score AS score, count(e) AS n ORDER BY n DESC, score",
], ids=["unnamed", "named"])
def test_a_lazy_nan_and_a_null_are_one_group(query):
    pl = pytest.importorskip("polars")
    nodes = pl.LazyFrame({"id": [1, 2, 3], "score": [float("nan"), None, 1.0]})
    edges = pl.LazyFrame({"s": [3, 3, 1], "d": [1, 2, 3]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    assert fast_path_decisions(g, query, engine="polars").get("single_hop_grouped_aggregate") is True
    rows = _answer(g, query, "polars")[1]
    assert [n for _, n in rows] == [2, 1] and pd.isna(rows[0][0]) and rows[1][0] == 1.0


@pytest.mark.route_engaged("cypher-fast")
def test_a_lazy_nan_does_not_pass_a_comparison_filter():
    """Polars orders ``NaN`` above every number, so it must be read as missing before the node filter runs."""
    pl = pytest.importorskip("polars")
    nodes = pl.LazyFrame({"id": [1, 2, 3], "score": [float("nan"), None, 1.0]})
    edges = pl.LazyFrame({"s": [3, 3, 1], "d": [1, 2, 3]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    query = "MATCH (a)-[]->(b) WHERE b.score > 0 RETURN b.score AS score, count(a) AS n ORDER BY n DESC, score"
    assert fast_path_decisions(g, query, engine="polars").get("single_hop_grouped_aggregate") is True
    assert _answer(g, query, "polars")[1] == [(1.0, 1)]
