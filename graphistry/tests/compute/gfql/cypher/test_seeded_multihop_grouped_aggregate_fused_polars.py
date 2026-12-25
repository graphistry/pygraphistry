"""Parity and engagement tests for the fused seeded three-hop grouped count (LDBC IC3)."""
import pytest

import graphistry
from graphistry.tests.compute.gfql.engagement import assert_fast_path, fast_path_decisions
from graphistry.tests.compute.gfql.routes.switch import routes_off

pl = pytest.importorskip("polars")
IC3_QUERY = """MATCH (p:Person {id: 1})-[:KNOWS]->(f:Person)<-[:HAS_CREATOR]-(m:Message)-[:IS_LOCATED_IN]->(co:Place {name: "India"})
WHERE m.creationDate >= 1306886400000 AND m.creationDate < 1309478400000
RETURN f.id AS personId, count(m.id) AS msgCount
ORDER BY msgCount DESC, personId ASC LIMIT 20"""
BASE_QUERY = """MATCH (p:Person {id: 1})-[:KNOWS]->(f:Person)<-[:HAS_CREATOR]-(m:Message)-[:IS_LOCATED_IN]->(co:Place)
WHERE m.creationDate >= 1306886400000 AND m.creationDate < 1309478400000
RETURN f.id AS personId, count(m.id) AS msgCount
ORDER BY msgCount DESC, personId ASC LIMIT 20"""


def _nodes():
    return pl.DataFrame([
        {"id": 1, "type": "Person", "name": None, "firstName": "Seed", "nick": "s", "score": 1.0},
        {"id": 2, "type": "Person", "name": None, "firstName": "Alice", "nick": "a", "score": 2.0},
        {"id": 3, "type": "Person", "name": None, "firstName": "Bob", "nick": None, "score": 3.0},
        {"id": 4, "type": "Person", "name": None, "firstName": "Cara", "nick": "c", "score": None},
        {"id": 10, "type": "Message", "name": None, "firstName": None, "nick": None, "score": 10.0, "creationDate": 1307000000000},
        {"id": 11, "type": "Message", "name": None, "firstName": None, "nick": None, "score": 11.0, "creationDate": 1308000000000},
        {"id": 12, "type": "Message", "name": None, "firstName": None, "nick": None, "score": None, "creationDate": 1307000000000},
        {"id": 13, "type": "Message", "name": None, "firstName": None, "nick": None, "score": 13.0, "creationDate": 1305000000000},
        {"id": 14, "type": "Message", "name": None, "firstName": None, "nick": None, "score": 14.0, "creationDate": 1307000000000},
        {"id": 20, "type": "Place", "name": "India", "firstName": None, "nick": None, "score": None, "creationDate": None},
        {"id": 21, "type": "Place", "name": "France", "firstName": None, "nick": None, "score": None, "creationDate": None},
    ])


def _edges():
    return pl.DataFrame([
        {"src": 1, "dst": 2, "type": "KNOWS", "active": True},
        {"src": 1, "dst": 3, "type": "KNOWS", "active": True},
        {"src": 10, "dst": 2, "type": "HAS_CREATOR", "active": True},
        {"src": 11, "dst": 2, "type": "HAS_CREATOR", "active": True},
        {"src": 12, "dst": 2, "type": "HAS_CREATOR", "active": True},
        {"src": 13, "dst": 2, "type": "HAS_CREATOR", "active": True},
        {"src": 14, "dst": 3, "type": "HAS_CREATOR", "active": True},
        {"src": 10, "dst": 20, "type": "IS_LOCATED_IN", "active": True},
        {"src": 11, "dst": 20, "type": "IS_LOCATED_IN", "active": True},
        {"src": 12, "dst": 21, "type": "IS_LOCATED_IN", "active": True},
        {"src": 13, "dst": 20, "type": "IS_LOCATED_IN", "active": True},
        {"src": 14, "dst": 20, "type": "IS_LOCATED_IN", "active": True},
    ])


def _graph(engine="polars", nodes=None, edges=None):
    nodes = _nodes() if nodes is None else nodes
    edges = _edges() if edges is None else edges
    if engine == "pandas":
        nodes, edges = nodes.to_pandas(), edges.to_pandas()
    elif engine == "cudf":
        cudf = pytest.importorskip("cudf")
        nodes, edges = cudf.from_pandas(nodes.to_pandas()), cudf.from_pandas(edges.to_pandas())
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


def _parity(g, query, engine="polars"):
    fast = g.gfql(query, engine=engine)
    with routes_off(["cypher-fast"]):
        full = g.gfql(query, engine=engine)
    assert fast._nodes.schema == full._nodes.schema
    assert fast._nodes.equals(full._nodes)
    if hasattr(fast._edges, "to_pandas"):
        assert fast._edges.to_pandas().equals(full._edges.to_pandas())
    return fast


@pytest.mark.route_engaged("cypher-fast")
def test_ic3_fast_path_engages_on_polars():
    seen = fast_path_decisions(_graph(), IC3_QUERY, engine="polars")
    assert seen.get("seeded_multihop_grouped_aggregate") is True
    assert seen.get("single_hop_grouped_aggregate") is False
    assert_fast_path(_graph(), IC3_QUERY, "seeded_multihop_grouped_aggregate", served=True, engine="polars")


def test_ic3_oracle_limit_and_pandas_engine_parity():
    out = _parity(_graph(), IC3_QUERY)
    expected = [{"personId": 2, "msgCount": 2}, {"personId": 3, "msgCount": 1}]
    assert out._nodes.to_dicts() == expected
    assert _graph("pandas").gfql(IC3_QUERY, engine="pandas")._nodes.to_dict("records") == expected
    assert _parity(_graph(), IC3_QUERY.replace("LIMIT 20", "LIMIT 1"))._nodes.to_dicts() == expected[:1]
    assert _parity(_graph(), BASE_QUERY)._nodes.to_dicts() == [{"personId": 2, "msgCount": 3}, {"personId": 3, "msgCount": 1}]


@pytest.mark.parametrize("engine", ["pandas", "cudf"])
def test_ic3_declines_non_polars_engines(engine):
    seen = fast_path_decisions(_graph(engine), IC3_QUERY, engine=engine)
    assert seen.get("seeded_multihop_grouped_aggregate") is False


@pytest.mark.parametrize("variant", [
    "duplicate_seed", "duplicate_mid", "duplicate_message", "duplicate_place",
    "parallel_knows", "parallel_all_edges", "null_node_id",
])
def test_ic3_multiplicity_and_nulls_match_fallback(variant):
    nodes, edges = _nodes(), _edges()
    if variant == "duplicate_seed":
        nodes = pl.concat([nodes, nodes.filter(pl.col("id") == 1)])
    elif variant == "duplicate_mid":
        nodes = pl.concat([nodes, nodes.filter(pl.col("id") == 2)])
    elif variant == "duplicate_message":
        nodes = pl.concat([nodes, nodes.filter(pl.col("id") == 10)])
    elif variant == "duplicate_place":
        nodes = pl.concat([nodes, nodes.filter(pl.col("id") == 20)])
    elif variant == "parallel_knows":
        edges = pl.concat([edges, edges.filter((pl.col("src") == 1) & (pl.col("dst") == 2))])
    elif variant == "parallel_all_edges":
        edges = pl.concat([edges, edges])
    elif variant == "null_node_id":
        nodes = pl.concat([
            nodes,
            pl.DataFrame([{"id": None, "type": "Person", "name": None, "firstName": "Null", "nick": None, "score": None}], schema=nodes.schema),
        ])
    assert _parity(_graph(nodes=nodes, edges=edges), IC3_QUERY)._nodes.height >= 1


def test_ic3_filters_aggregates_and_group_keys_match_fallback():
    filtered = """MATCH (p:Person {id: 1, firstName: "Seed"})-[:KNOWS {active: true}]->(f:Person {firstName: "Alice"})<-[:HAS_CREATOR {active: true}]-(m:Message {score: 11.0})-[:IS_LOCATED_IN {active: true}]->(co:Place {name: "India"})
WHERE m.creationDate >= 1306886400000 AND m.creationDate < 1309478400000
RETURN f.id AS personId, count(m.id) AS msgCount ORDER BY msgCount DESC, personId ASC LIMIT 20"""
    assert _parity(_graph(), filtered)._nodes.to_dicts() == [{"personId": 2, "msgCount": 1}]
    assert _parity(_graph(), BASE_QUERY.replace("count(m.id)", "count(*)"))._nodes.to_dicts() == [
        {"personId": 2, "msgCount": 3}, {"personId": 3, "msgCount": 1}]
    nullable = _nodes().with_columns(pl.when(pl.col("id") == 10).then(None).otherwise(pl.col("score")).alias("score"))
    counted = BASE_QUERY.replace("count(m.id)", "count(m.score)")
    assert _parity(_graph(nodes=nullable), counted)._nodes.to_dicts() == [
        {"personId": 2, "msgCount": 1}, {"personId": 3, "msgCount": 1}]
    multi = BASE_QUERY.replace("RETURN f.id AS personId, count(m.id) AS msgCount", "RETURN f.id AS personId, co.id AS cityId, count(m.id) AS msgCount")
    multi = multi.replace("ORDER BY msgCount DESC, personId ASC LIMIT 20", "ORDER BY cityId ASC, personId ASC")
    assert _parity(_graph(), multi)._nodes.to_dicts() == [
        {"personId": 2, "cityId": 20, "msgCount": 2},
        {"personId": 3, "cityId": 20, "msgCount": 1},
        {"personId": 2, "cityId": 21, "msgCount": 1},
    ]


@pytest.mark.parametrize("direction", ["ASC", "DESC"])
def test_ic3_null_group_key_ordering_matches_fallback(direction):
    query = BASE_QUERY.replace('Place)', 'Place {name: "India"})')
    query = query.replace("RETURN f.id AS personId, count(m.id) AS msgCount", "RETURN f.nick AS nick, count(m.id) AS msgCount")
    query = query.replace("ORDER BY msgCount DESC, personId ASC LIMIT 20", f"ORDER BY nick {direction}")
    _parity(_graph(), query)


def test_ic3_reverse_direction_pattern_matches_fallback():
    query = """MATCH (co:Place {name: "India"})<-[:IS_LOCATED_IN]-(m:Message)-[:HAS_CREATOR]->(f:Person)<-[:KNOWS]-(p:Person {id: 1})
WHERE m.creationDate >= 1306886400000 AND m.creationDate < 1309478400000
RETURN f.id AS personId, count(m.id) AS msgCount
ORDER BY msgCount DESC, personId ASC LIMIT 20"""
    assert _parity(_graph(), query)._nodes.to_dicts() == [{"personId": 2, "msgCount": 2}, {"personId": 3, "msgCount": 1}]
    missing = IC3_QUERY.replace("id: 1", "id: 999")
    empty = _parity(_graph(), missing)
    assert empty._nodes.height == 0 and empty._nodes.columns == ["personId", "msgCount"]


@pytest.mark.route_engaged("cypher-fast")
def test_three_hop_two_way_pair_e1_e3_reuse_declines_and_matches_fallback():
    nodes = _nodes().filter(pl.col("id").is_in([1, 2]))
    edges = pl.DataFrame(
        {"src": [1, 2], "dst": [2, 1], "type": ["KNOWS", "HAS_CREATOR"], "active": [True, True]},
        schema=_edges().schema,
    )
    g = _graph(nodes=nodes, edges=edges)
    # e1 and e3 share :KNOWS, so a->b->a->b would traverse the same edge twice;
    # a guard that only rejects e1 = e2 (the two-hop self-loop) would miss it.
    reuse = """MATCH (a:Person {id: 1})-[:KNOWS]->(b:Person)-[:HAS_CREATOR]->(c:Person)-[:KNOWS]->(d:Person)
RETURN d.id AS personId, count(*) AS msgCount ORDER BY msgCount DESC, personId ASC LIMIT 20"""
    assert fast_path_decisions(g, reuse, engine="polars").get("seeded_multihop_grouped_aggregate") is False
    empty = _parity(g, reuse)
    assert empty._nodes.height == 0 and empty._nodes.columns == ["personId", "msgCount"]

    distinct = reuse.replace("HAS_CREATOR]->(c:Person)-[:KNOWS", "HAS_CREATOR]->(c:Person)-[:IS_LOCATED_IN")
    edges_distinct = pl.concat([
        edges,
        pl.DataFrame(
            {"src": [1], "dst": [2], "type": ["IS_LOCATED_IN"], "active": [True]},
            schema=edges.schema,
        ),
    ])
    g_distinct = _graph(nodes=nodes, edges=edges_distinct)
    assert fast_path_decisions(g_distinct, distinct, engine="polars").get("seeded_multihop_grouped_aggregate") is True
    assert _parity(g_distinct, distinct)._nodes.to_dicts() == [{"personId": 2, "msgCount": 1}]


def test_ic3_unsupported_shapes_decline():
    non_total = IC3_QUERY.replace("ORDER BY msgCount DESC, personId ASC LIMIT 20", "ORDER BY msgCount DESC LIMIT 20")
    shared = """MATCH (p:Person {id: 1})-[:KNOWS]->(f:Person)-[:KNOWS]->(m:Person)-[:KNOWS]->(co:Person)
RETURN f.id AS personId, count(m.id) AS msgCount ORDER BY msgCount DESC, personId ASC LIMIT 20"""
    nodes = _nodes().with_columns(pl.when(pl.col("type") == "Person").then(pl.col("firstName")).otherwise(None).cast(pl.Categorical).alias("cat"))
    cat_query = BASE_QUERY.replace('Place)', 'Place {name: "India"})').replace("RETURN f.id AS personId", "RETURN f.cat AS personId")
    dtype_nodes = _nodes().with_columns(pl.col("id").cast(pl.Int64))
    dtype_edges = _edges().with_columns(pl.col("src").cast(pl.Int32))
    lazy = graphistry.nodes(_nodes().lazy(), "id").edges(_edges().lazy(), "src", "dst")
    cases = [
        (_graph(), non_total),
        (_graph(), shared),
        (_graph(), IC3_QUERY.replace("count(m.id)", "sum(m.score)")),
        (_graph(), IC3_QUERY.replace("LIMIT 20", "SKIP 1 LIMIT 20")),
        (_graph(nodes=nodes), cat_query),
        (_graph(nodes=dtype_nodes, edges=dtype_edges), IC3_QUERY),
        (lazy, IC3_QUERY),
    ]
    for g, query in cases:
        assert fast_path_decisions(g, query, engine="polars").get("seeded_multihop_grouped_aggregate") is False
    _parity(_graph(nodes=nodes), cat_query)
