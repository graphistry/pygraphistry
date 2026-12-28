"""CALL row projections keep the bound ids when a user column already has an output name."""

import pandas as pd
import pytest

import graphistry
from graphistry.compute.gfql.cypher.call_procedures import _edge_rows


def _frame(engine, data):
    if engine == "polars":
        return pytest.importorskip("polars").DataFrame(data)
    return pd.DataFrame(data)


def _rows(frame):
    return frame.to_dict(orient="records") if isinstance(frame, pd.DataFrame) else frame.to_dicts()


def _degree_graph(engine, user_column):
    nodes = _frame(engine, {"id": ["a", "b", "c"], user_column: ["u", "v", "w"]})
    edges = _frame(engine, {"s": ["a", "b"], "d": ["b", "c"]})
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("user_column", ["nodeId", "note"])
def test_degree_rows_use_bound_id(engine, indexed, user_column):
    g = _degree_graph(engine, user_column)
    if indexed:
        g = g.gfql_index_all(engine=engine)

    out = g.gfql(
        "CALL graphistry.degree() YIELD nodeId, degree RETURN nodeId, degree ORDER BY nodeId",
        engine=engine,
    )._nodes

    assert list(out.columns) == ["nodeId", "degree"]
    assert _rows(out) == [
        {"nodeId": "a", "degree": 1},
        {"nodeId": "b", "degree": 2},
        {"nodeId": "c", "degree": 1},
    ]
    assert list(g._nodes.columns) == ["id", user_column]
    assert list(g._nodes[user_column]) == ["u", "v", "w"]


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_degree_write_keeps_user_nodeid(engine):
    out = _degree_graph(engine, "nodeId").gfql("CALL graphistry.degree.write()", engine=engine)._nodes

    assert list(out["id"]) == ["a", "b", "c"]
    assert list(out["nodeId"]) == ["u", "v", "w"]
    assert list(out["degree"]) == [1, 2, 1]


def _edge_graph(engine, user_columns):
    edges = {"s": ["a", "b"], "d": ["b", "c"], "score": [1.0, 2.0]}
    edges.update({name: ["x", "y"] for name in user_columns})
    nodes = _frame(engine, {"id": ["a", "b", "c"]})
    return graphistry.nodes(nodes, "id").edges(_frame(engine, edges), "s", "d")


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("user_columns", [[], ["source"], ["destination"], ["source", "destination"]])
def test_edge_rows_use_bound_endpoints(engine, user_columns):
    g = _edge_graph(engine, user_columns)

    out = _edge_rows(g, value_columns=["score"])

    assert list(out.columns) == ["source", "destination", "score"]
    assert _rows(out) == [
        {"source": "a", "destination": "b", "score": 1.0},
        {"source": "b", "destination": "c", "score": 2.0},
    ]
    assert list(g._edges.columns) == ["s", "d", "score", *user_columns]


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_networkit_edge_call_uses_bound_endpoints(engine):
    # In pytest, tests/plugins/networkit can be imported as "networkit" when the package is not installed.
    if not hasattr(pytest.importorskip("networkit"), "Graph"):
        pytest.skip("NetworKit runtime tests require the native Graph API")
    g = _edge_graph(engine, ["source", "destination"])

    out = g.gfql("CALL graphistry.networkit.spanning_edge_centrality()", engine=engine)._nodes

    assert list(out["source"]) == ["a", "b"]
    assert list(out["destination"]) == ["b", "c"]
