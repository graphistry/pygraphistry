"""Relationship-alias access to configured edge endpoint columns (#2687)."""
import pandas as pd
import pytest

from graphistry.tests.gpu_lanes import CUDF_LANE, POLARS_GPU_LANE

try:
    import polars as pl
except ImportError:
    pl = None


ALL_ENGINES = [
    pytest.param("pandas"),
    pytest.param("polars", marks=pytest.mark.skipif(pl is None, reason="polars is not installed")),
    pytest.param("cudf", marks=pytest.mark.skipif(not CUDF_LANE, reason="requires the cuDF test lane")),
    pytest.param("polars-gpu", marks=pytest.mark.skipif(not POLARS_GPU_LANE, reason="requires the Polars-GPU test lane")),
]


def _to_pandas(frame):
    if hasattr(frame, "to_pandas"):
        frame = frame.to_pandas()
    return frame


def _records(frame):
    return sorted(_to_pandas(frame).to_dict("records"), key=repr)


def _graph(engine, *, endpoints=("src", "dst"), extra_edges=None):
    nodes = pd.DataFrame({"id": [0, 1, 2], "node_type": ["user"] * 3})
    edges = pd.DataFrame({
        endpoints[0]: [0, 0, 1],
        endpoints[1]: [1, 2, 2],
        "edge_type": ["FOLLOWS"] * 3,
    })
    if extra_edges:
        edges = edges.assign(**extra_edges)
    if engine in {"polars", "polars-gpu"}:
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    elif engine == "cudf":
        import cudf
        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)
    import graphistry
    return graphistry.nodes(nodes, "id").edges(edges, endpoints[0], endpoints[1])


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_endpoint_property_grouping_key(engine):
    graph = _graph(engine)
    query = (
        "MATCH (a)-[e {edge_type: 'FOLLOWS'}]->(b) "
        "RETURN e.src AS actor_id, count(e) AS c ORDER BY c DESC, actor_id"
    )
    rows = _records(graph.gfql(query, engine=engine, language="cypher")._nodes)
    assert rows == [{"actor_id": 0, "c": 2}, {"actor_id": 1, "c": 1}]
    assert rows == _records(graph.gfql(query, engine="pandas", language="cypher")._nodes)


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_endpoint_property_in_where_and_return(engine):
    graph = _graph(engine)
    query = (
        "MATCH (a)-[e]->(b) WHERE e.src = 0 "
        "RETURN e.dst AS target, count(e) AS c ORDER BY target"
    )
    rows = _records(graph.gfql(query, engine=engine, language="cypher")._nodes)
    assert rows == [{"target": 1, "c": 1}, {"target": 2, "c": 1}]


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_endpoint_subscript_aggregate(engine):
    graph = _graph(engine)
    query = (
        "MATCH (a)-[e]->(b) "
        "WITH e['src'] AS actor_id, count(e) AS c RETURN actor_id, c ORDER BY actor_id"
    )
    rows = _records(graph.gfql(query, engine=engine, language="cypher")._nodes)
    assert rows == [{"actor_id": 0, "c": 2}, {"actor_id": 1, "c": 1}]


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_payload_named_src_survives_when_endpoints_are_s_and_d(engine):
    graph = _graph(engine, endpoints=("s", "d"), extra_edges={"src": [9, 9, 8]})
    query = (
        "MATCH (a)-[e {edge_type: 'FOLLOWS'}]->(b) "
        "RETURN e.src AS payload_src, count(e) AS c ORDER BY payload_src"
    )
    rows = _records(graph.gfql(query, engine=engine, language="cypher")._nodes)
    assert rows == [{"payload_src": 8, "c": 1}, {"payload_src": 9, "c": 2}]


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_endpoint_properties_resolve_with_custom_endpoint_names(engine):
    graph = _graph(engine, endpoints=("from_id", "to_id"))
    query = (
        "MATCH (a)-[e {edge_type: 'FOLLOWS'}]->(b) "
        "RETURN e.from_id AS actor_id, e.to_id AS target, count(e) AS c "
        "ORDER BY actor_id, target"
    )
    rows = _records(graph.gfql(query, engine=engine, language="cypher")._nodes)
    assert rows == [
        {"actor_id": 0, "target": 1, "c": 1},
        {"actor_id": 0, "target": 2, "c": 1},
        {"actor_id": 1, "target": 2, "c": 1},
    ]


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_endpoint_columns_stay_out_of_properties_and_keys(engine):
    if engine in {"polars", "polars-gpu"}:
        pytest.skip("properties()/keys() projection is not implemented natively on polars (#2396)")
    graph = _graph(engine, endpoints=("from_id", "to_id"))
    query = (
        "MATCH (a)-[e {edge_type: 'FOLLOWS'}]->(b) "
        "RETURN properties(e) AS props, keys(e) AS keys"
    )
    rows = _records(graph.gfql(query, engine=engine, language="cypher")._nodes)
    assert {tuple(row["keys"]) for row in rows} == {("edge_type",)}
    assert {row["props"] for row in rows} == {"{edge_type: 'FOLLOWS'}"}
    whole = graph.gfql(
        "MATCH (a)-[e {edge_type: 'FOLLOWS'}]->(b) RETURN e AS rel",
        engine=engine,
        language="cypher",
    )._nodes
    assert list(_to_pandas(whole).columns) == ["rel.edge_type"]


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_indexed_endpoint_property_grouping_key(engine):
    from graphistry.compute.gfql.index import index_trace

    graph = _graph(engine).gfql_index_all(engine=engine)
    query = (
        "MATCH (a)-[e {edge_type: 'FOLLOWS'}]->(b) "
        "RETURN e.src AS actor_id, count(e) AS c ORDER BY c DESC, actor_id"
    )
    with index_trace() as captured:
        rows = _records(graph.gfql(
            query, engine=engine, language="cypher", index_policy="force"
        )._nodes)
    assert rows == [{"actor_id": 0, "c": 2}, {"actor_id": 1, "c": 1}]
    assert any(step.get("operation") == "indexed_traversal" for step in captured)


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_reverse_and_undirected_endpoint_properties_keep_edge_values(engine):
    graph = _graph(engine)
    directed_reverse = (
        "MATCH (a)<-[e]-(b) RETURN e.src AS actor_id, e.dst AS target "
        "ORDER BY actor_id, target"
    )
    expected = [
        {"actor_id": 0, "target": 1},
        {"actor_id": 0, "target": 2},
        {"actor_id": 1, "target": 2},
    ]
    assert _records(graph.gfql(directed_reverse, engine=engine, language="cypher")._nodes) == expected
    reverse_grouped = (
        "MATCH (a)<-[e]-(b) RETURN e.src AS actor_id, count(e) AS c ORDER BY actor_id"
    )
    grouped_rows = _records(graph.gfql(reverse_grouped, engine=engine, language="cypher")._nodes)
    assert grouped_rows == [{"actor_id": 0, "c": 2}, {"actor_id": 1, "c": 1}]
    undirected = (
        "MATCH (a)-[e]-(b) RETURN DISTINCT e.src AS actor_id, e.dst AS target "
        "ORDER BY actor_id, target"
    )
    assert _records(graph.gfql(undirected, engine=engine, language="cypher")._nodes) == expected
