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


def _engine_graph(engine, nodes_pdf, edges_pdf, *, src="src", dst="dst"):
    if engine in {"polars", "polars-gpu"}:
        nodes, edges = pl.from_pandas(nodes_pdf), pl.from_pandas(edges_pdf)
    elif engine == "cudf":
        import cudf
        nodes, edges = cudf.from_pandas(nodes_pdf), cudf.from_pandas(edges_pdf)
    else:
        nodes, edges = nodes_pdf, edges_pdf
    import graphistry
    return graphistry.nodes(nodes, "id").edges(edges, src, dst)


def test_endpoint_copy_plan_requires_referenced_endpoint_columns():
    from graphistry.compute.gfql.edge_alias_endpoints import edge_alias_endpoint_plan

    columns = ["src", "dst", "weight"]
    # An analyzed alias skips endpoint copies when no expression reads them.
    assert edge_alias_endpoint_plan(
        columns, alias="e", src="src", dst="dst", attach_prop_columns={"e": ["weight"]}
    ) == {}
    only_src = edge_alias_endpoint_plan(
        columns, alias="e", src="src", dst="dst", attach_prop_columns={"e": ["src"]}
    )
    assert list(only_src.values()) == [("src", "e.src")]
    # Unknown analysis or an unmapped alias keeps the conservative copy-all path.
    assert len(edge_alias_endpoint_plan(columns, alias="e", src="src", dst="dst")) == 2
    assert len(
        edge_alias_endpoint_plan(
            columns, alias="e", src="src", dst="dst", attach_prop_columns={"other": []}
        )
    ) == 2


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_multi_hop_two_aliased_edges_keep_independent_endpoints(engine):
    graph = _graph(engine)
    query = (
        "MATCH (a)-[e1]->(b)-[e2]->(c) "
        "RETURN e1.src AS first_src, e2.src AS second_src, e2.dst AS last_dst "
        "ORDER BY first_src, last_dst"
    )
    rows = _records(graph.gfql(query, engine=engine, language="cypher")._nodes)
    assert rows == [{"first_src": 0, "second_src": 1, "last_dst": 2}]
    assert rows == _records(graph.gfql(query, engine="pandas", language="cypher")._nodes)


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_self_loop_endpoint_values(engine):
    nodes = pd.DataFrame({"id": [0, 1], "node_type": ["user"] * 2})
    edges = pd.DataFrame({"src": [0, 1], "dst": [1, 1], "edge_type": ["FOLLOWS"] * 2})
    graph = _engine_graph(engine, nodes, edges)
    query = (
        "MATCH (a)-[e]->(b) WHERE e.src = e.dst "
        "RETURN e.src AS s, e.dst AS d, count(e) AS c"
    )
    rows = _records(graph.gfql(query, engine=engine, language="cypher")._nodes)
    assert rows == [{"s": 1, "d": 1, "c": 1}]
    assert rows == _records(graph.gfql(query, engine="pandas", language="cypher")._nodes)


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_empty_graph_endpoint_projection_keeps_shape(engine):
    nodes = pd.DataFrame({"id": pd.Series([], dtype="int64"), "node_type": pd.Series([], dtype="object")})
    edges = pd.DataFrame({
        "src": pd.Series([], dtype="int64"),
        "dst": pd.Series([], dtype="int64"),
        "edge_type": pd.Series([], dtype="object"),
    })
    graph = _engine_graph(engine, nodes, edges)
    query = (
        "MATCH (a)-[e]->(b) "
        "RETURN e.src AS actor_id, e.dst AS target ORDER BY actor_id"
    )
    frame = graph.gfql(query, engine=engine, language="cypher")._nodes
    assert list(_to_pandas(frame).columns) == ["actor_id", "target"]
    assert _records(frame) == []
    pandas_frame = graph.gfql(query, engine="pandas", language="cypher")._nodes
    assert list(pandas_frame.columns) == ["actor_id", "target"]


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_optional_match_unmatched_endpoint_properties_are_null(engine):
    graph = _graph(engine)
    query = (
        "MATCH (a) OPTIONAL MATCH (a)-[e]->(b) "
        "RETURN a.id AS node_id, e.src AS actor, e.dst AS target "
        "ORDER BY node_id, actor"
    )
    rows = _records(graph.gfql(query, engine=engine, language="cypher")._nodes)
    assert [row["node_id"] for row in rows] == [0, 0, 1, 2]
    assert [row["actor"] for row in rows[:3]] == [0.0, 0.0, 1.0]
    assert [row["target"] for row in rows[:3]] == [1.0, 2.0, 2.0]
    assert pd.isna(rows[3]["actor"]) and pd.isna(rows[3]["target"])
    pandas_rows = _records(graph.gfql(query, engine="pandas", language="cypher")._nodes)
    assert [
        (row["node_id"], None if pd.isna(row["actor"]) else row["actor"],
         None if pd.isna(row["target"]) else row["target"])
        for row in pandas_rows
    ] == [
        (row["node_id"], None if pd.isna(row["actor"]) else row["actor"],
         None if pd.isna(row["target"]) else row["target"])
        for row in rows
    ]
