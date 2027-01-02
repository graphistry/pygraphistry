"""Regression coverage for edge alias metadata in connected OPTIONAL MATCH (#2445)."""
from graphistry.tests.gpu_lanes import POLARS_GPU_LANE
from graphistry.tests.gpu_lanes import CUDF_LANE

import math
import os

import pandas as pd
import pytest

import graphistry
from graphistry.compute.exceptions import GFQLUnsupportedError
from graphistry.compute.gfql.expr_parser import FunctionCall, Identifier
from graphistry.compute.gfql.row.pipeline import RowPipelineMixin


_ENGINES = ["pandas", "cudf", "polars", "polars-gpu"]


def _guard_gpu_engine(engine):
    if engine == "cudf" and not CUDF_LANE:
        pytest.skip("cudf tests need TEST_CUDF=1")
    if engine == "polars-gpu" and not POLARS_GPU_LANE:
        pytest.skip("requires actual polars-gpu")


def _graph(*, engine="pandas", edge_id=None):
    if engine in {"polars", "polars-gpu"}:
        pytest.importorskip("polars", reason=f"{engine} engine lane requires Polars")
    if engine in {"cudf", "polars-gpu"}:
        pytest.importorskip("cudf", reason=f"{engine} engine lane requires a GPU box")
    if engine == "polars-gpu":
        import importlib.util
        if importlib.util.find_spec("cudf_polars") is None:
            pytest.skip("polars-gpu engine lane requires cudf_polars")
    nodes = pd.DataFrame({
        "id": [1, 2, 3],
        "name": ["seed", "matched", "unmatched"],
        "node_only": ["n1", "n2", "n3"],
        "kind": ["NODE1", "NODE2", "NODE3"],
        "weight": [100, 200, 300],
    })
    edges = pd.DataFrame({
        "src": [1],
        "dst": [2],
        "kind": ["LIKES"],
        "weight": [7],
        "edge_only": ["e1"],
    })
    if edge_id is not None:
        edges[edge_id] = [700]
    if engine == "cudf":
        import cudf
        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst", edge_id)


def _is_null(value):
    return value is None or (isinstance(value, float) and math.isnan(value))


def _optional_rows(projection, *, engine="pandas", edge_id=None):
    query = (
        "MATCH (n) OPTIONAL MATCH (n)-[e]->(m) "
        f"RETURN n.id AS nid, {projection}"
    )
    graph = _graph(engine=engine, edge_id=edge_id)
    result = graph.gfql(query, engine=engine)._nodes
    if hasattr(result, "to_pandas"):
        result = result.to_pandas()
    return result.to_dict("records")


@pytest.mark.parametrize("engine", _ENGINES)
@pytest.mark.parametrize("edge_id", [None, "eid"])
def test_optional_match_properties_are_edge_scoped(engine, edge_id):
    _guard_gpu_engine(engine)
    if engine in {"polars", "polars-gpu"}:
        graph = _graph(engine=engine, edge_id=edge_id)
        query = (
            "MATCH (n) OPTIONAL MATCH (n)-[e]->(m) "
            "RETURN n.id AS nid, properties(e) AS props"
        )
        with pytest.raises((NotImplementedError, GFQLUnsupportedError)):
            graph.gfql(query, engine=engine)
        return
    rows = _optional_rows("properties(e) AS props", engine=engine, edge_id=edge_id)
    by_node = {row["nid"]: row for row in rows}

    assert set(by_node) == {1, 2, 3}
    matched = by_node[1]["props"]
    assert "kind" in matched and "edge_only" in matched
    assert "kind: 'LIKES'" in matched and "weight: 7" in matched
    if edge_id is not None:
        assert "eid" in matched
    assert "node_only" not in matched
    assert "src" not in matched and "dst" not in matched
    for node_id in (2, 3):
        assert _is_null(by_node[node_id]["props"])


@pytest.mark.parametrize("engine", _ENGINES)
@pytest.mark.parametrize("edge_id", [None, "eid"])
def test_optional_match_keys_are_edge_scoped(engine, edge_id):
    _guard_gpu_engine(engine)
    if engine in {"polars", "polars-gpu"}:
        graph = _graph(engine=engine, edge_id=edge_id)
        query = (
            "MATCH (n) OPTIONAL MATCH (n)-[e]->(m) "
            "RETURN n.id AS nid, keys(e) AS ekeys"
        )
        with pytest.raises((NotImplementedError, GFQLUnsupportedError)) as exc_info:
            graph.gfql(query, engine=engine)
        assert "Only simple aliases" not in str(exc_info.value)
        return
    rows = _optional_rows("keys(e) AS ekeys", engine=engine, edge_id=edge_id)
    by_node = {row["nid"]: row for row in rows}

    assert set(by_node) == {1, 2, 3}
    assert set(by_node[1]["ekeys"]) == {"kind", "weight", "edge_only"}
    for node_id in (2, 3):
        assert _is_null(by_node[node_id]["ekeys"])


@pytest.mark.parametrize("engine", _ENGINES)
@pytest.mark.parametrize("edge_id", [None, "eid"])
def test_regular_match_entity_properties_and_keys_keep_edge_scope(engine, edge_id):
    _guard_gpu_engine(engine)
    graph = _graph(engine=engine, edge_id=edge_id)
    query = "MATCH (n)-[e]->(m) RETURN properties(e) AS props, keys(e) AS ekeys"
    if engine in {"polars", "polars-gpu"}:
        with pytest.raises((NotImplementedError, GFQLUnsupportedError)) as exc_info:
            graph.gfql(query, engine=engine)
        assert "Only simple aliases" not in str(exc_info.value)
        return
    result = graph.gfql(query, engine=engine)._nodes
    if hasattr(result, "to_pandas"):
        result = result.to_pandas()
    row = result.to_dict("records")[0]
    assert "kind" in row["props"] and "edge_only" in row["props"]
    assert "kind: 'LIKES'" in row["props"] and "weight: 7" in row["props"]
    assert "node_only" not in row["props"]
    assert set(row["ekeys"]) == {"kind", "weight", "edge_only"}


def test_multiple_optional_arms_preserve_node_and_edge_alias_metadata():
    graph = _graph()
    graph._edges = pd.DataFrame({
        "src": [1, 2],
        "dst": [2, 3],
        "kind": ["LIKES", "FOLLOWS"],
        "edge_only": ["e1", "e2"],
    })
    result = graph.gfql(
        "MATCH (n) OPTIONAL MATCH (n)-[e]->(m) "
        "OPTIONAL MATCH (m)-[f]->(z) "
        "RETURN n.id AS nid, properties(e) AS eprops, keys(e) AS ekeys, "
        "properties(f) AS fprops, keys(f) AS fkeys, properties(n) AS nprops",
        engine="pandas",
    )._nodes.to_dict("records")
    by_node = {row["nid"]: row for row in result}
    assert set(by_node[1]["ekeys"]) == {"kind", "edge_only"}
    assert set(by_node[1]["fkeys"]) == {"kind", "edge_only"}
    assert "node_only" not in by_node[1]["eprops"]
    assert "node_only" in by_node[1]["nprops"]
    assert _is_null(by_node[2]["fprops"])
    assert _is_null(by_node[3]["eprops"])
    assert _is_null(by_node[3]["fkeys"])


def test_optional_match_bare_edge_entity_keeps_only_edge_properties():
    result = _graph().gfql(
        "MATCH (n) OPTIONAL MATCH (n)-[e]->(m) RETURN e AS edge",
        engine="pandas",
    )._nodes
    rows = result.to_dict("records")
    matched = [row for row in rows if row["edge.kind"] == "LIKES"]
    unmatched = [row for row in rows if _is_null(row["edge.kind"])]

    assert matched == [{
        "edge.kind": "LIKES",
        "edge.weight": 7,
        "edge.edge_only": "e1",
    }]
    assert len(unmatched) == 2
    assert all(
        list(row) == ["edge.kind", "edge.weight", "edge.edge_only"] and all(map(_is_null, row.values()))
        for row in unmatched
    )


@pytest.mark.parametrize("function", ["__edge_keys__", "__edge_entity__"])
def test_edge_alias_fallback_uses_prefixed_fields_without_edge_id(function):
    graph = _graph(edge_id=None)
    evaluator = RowPipelineMixin()
    evaluator._edge = None
    evaluator._gfql_rows_base_graph = graph
    evaluator._gfql_rows_edge_aliases = {"e"}
    bindings = pd.DataFrame({
        "e.kind": ["LIKES", None],
        "e.weight": [7, None],
        "e.edge_only": ["e1", None],
    })
    ok, result = evaluator._gfql_eval_expr_ast(
        bindings,
        FunctionCall(function, (Identifier("e"),)),
    )

    assert ok
    if function == "__edge_keys__":
        assert set(result.iloc[0]) == {"kind", "weight", "edge_only"}
        assert _is_null(result.iloc[1])
    else:
        assert "kind: 'LIKES'" in result.iloc[0]
        assert "edge_only: 'e1'" in result.iloc[0]
        assert _is_null(result.iloc[1])


def test_optional_match_size_of_edge_keys_is_supported():
    rows = _optional_rows("size(keys(e)) AS key_count")
    by_node = {row["nid"]: row for row in rows}

    assert by_node[1]["key_count"] == 3
    assert _is_null(by_node[2]["key_count"])
    assert _is_null(by_node[3]["key_count"])
