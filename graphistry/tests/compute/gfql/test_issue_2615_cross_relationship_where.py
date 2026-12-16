"""#2615: cross-relationship WHERE must filter every projection and aggregate route."""
import pandas as pd
import pytest

import graphistry
pl = pytest.importorskip("polars")
from graphistry.compute.ast import ASTCall
from graphistry.compute.gfql.cypher.api import cypher_to_gfql
from graphistry.compute.exceptions import GFQLValidationError
from graphistry.tests.compute.gfql.routes.switch import ROUTES as ALL_ROUTES, routes_off

ISSUE_NODES = pd.DataFrame({"id": ["A", "B", "C"]})
ISSUE_EDGES = pd.DataFrame({"s": ["A", "B", "A"], "d": ["B", "C", "B"], "t": [1, 1, 2]})
ISSUE_GRAPH = graphistry.nodes(ISSUE_NODES, "id").edges(ISSUE_EDGES, "s", "d")

NODES = pd.DataFrame({"id": ["A", "B", "C", "D"]})
EDGES = pd.DataFrame({
    "s": ["A", "A", "B", "B", "C"],
    "d": ["B", "B", "C", "D", "D"],
    "t": [1, 2, 2, 1, 1],
})
GRAPH = graphistry.nodes(NODES, "id").edges(EDGES, "s", "d")


def _records(frame):
    if "polars" in type(frame).__module__:
        return frame.to_dicts()
    return frame.to_dict(orient="records")


def _assert_pandas_polars_parity(graph, query):
    expected = graph.gfql(query, engine="pandas")._nodes
    actual = graph.gfql(query, engine="polars")._nodes
    assert "polars" in type(actual).__module__
    assert _records(actual) == _records(expected)
    return actual


def test_issue_reproducer_projects_only_one_relationship():
    match = "MATCH ()-[r1]->(n)-[r2]->() WHERE r1.t = r2.t "
    for suffix, expected in [
        ("RETURN r1.t AS t", [{"t": 1}]),
        ("RETURN count(DISTINCT r1.t) AS c", [{"c": 1}]),
        ("RETURN count(*) AS c", [{"c": 1}]),
    ]:
        query = match + suffix
        for engine in ("pandas", "polars"):
            out = ISSUE_GRAPH.gfql(query, engine=engine)._nodes
            assert _records(out) == expected, (engine, suffix)


def test_return_right_relationship_is_filtered():
    actual = _assert_pandas_polars_parity(
        GRAPH,
        "MATCH ()-[r1]->(n)-[r2]->() WHERE r1.t < r2.t RETURN r2.t AS t ORDER BY t",
    )
    assert actual["t"].to_list() == [2]


def test_multi_alias_return_preserves_path_multiplicity():
    actual = _assert_pandas_polars_parity(
        GRAPH,
        "MATCH ()-[r1]->(n)-[r2]->() WHERE r1.t = r2.t RETURN r1.t AS t, r2.t AS u ORDER BY t",
    )
    assert actual["t"].to_list() == [1, 2]
    assert actual["u"].to_list() == [1, 2]


def test_with_projection_is_filtered():
    actual = _assert_pandas_polars_parity(
        GRAPH,
        "MATCH ()-[r1]->(n)-[r2]->() WHERE r1.t = r2.t "
        "WITH r1.t AS value RETURN value AS t",
    )
    assert actual["t"].to_list() == [1, 2]


@pytest.mark.parametrize("pattern", [
    "()-[r1]->(n)-[r2]->()",
    "()<-[r1]-(n)<-[r2]-()",
    "()-[r1]-(n)-[r2]-()",
])
@pytest.mark.parametrize("predicate", ["r1.t = r2.t", "r1.t < r2.t"])
def test_directions_and_inequality_match_pandas(pattern, predicate):
    _assert_pandas_polars_parity(
        GRAPH,
        f"MATCH {pattern} WHERE {predicate} RETURN r1.t AS t ORDER BY t",
    )


def test_three_hop_chain_matches_pandas():
    _assert_pandas_polars_parity(
        GRAPH,
        "MATCH ()-[r1]->(n)-[r2]->(m)-[r3]->() "
        "WHERE r1.t = r2.t AND r2.t = r3.t RETURN r1.t AS t",
    )


@pytest.mark.parametrize("suffix", [
    "RETURN r1.t AS t",
    "RETURN count(DISTINCT r1.t) AS c",
    "RETURN count(*) AS c",
])
def test_routes_off_preserves_filtered_answer(suffix):
    query = f"MATCH ()-[r1]->(n)-[r2]->() WHERE r1.t = r2.t {suffix}"
    expected = ISSUE_GRAPH.gfql(query, engine="pandas")._nodes
    with routes_off(ALL_ROUTES):
        actual = ISSUE_GRAPH.gfql(query, engine="polars")._nodes
    assert _records(actual) == _records(expected)


def test_compilation_uses_row_where_not_residual_chain_where():
    query = "MATCH ()-[r1]->(n)-[r2]->() WHERE r1.t = r2.t RETURN r1.t AS t"
    compiled = cypher_to_gfql(query)
    assert compiled.where == []
    row_ops = [op for op in compiled.chain if isinstance(op, ASTCall) and op.function == "where_rows"]
    assert len(row_ops) == 1
    assert row_ops[0].params["expr"] == "(r1.t = r2.t)"
