"""Rows, aliases and the attached index over an edge table with repeated index labels."""

import pandas as pd
import pytest

import graphistry
from graphistry.compute.ast import e_forward, n


def _graph():
    nodes = pd.DataFrame({"id": [1, 2, 3, 4, 5]})
    edges = pd.concat([pd.DataFrame({"s": [1, 2], "d": [2, 3]}), pd.DataFrame({"s": [3, 4], "d": [4, 5]})])
    assert edges.index.tolist() == [0, 1, 0, 1]
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _values(query, column):
    return sorted(_graph().gfql(query, engine="pandas")._nodes[column].tolist())


def test_count_distinct_relationship():
    assert _values("MATCH (a)-[r]->(b) RETURN count(DISTINCT r) AS c", "c") == [4]


def test_two_hop_rows_with_an_edge_comparison():
    query = "MATCH (a {id: 1})-[r]->(b)-[q]->(c) WHERE r.s < q.s RETURN c.id AS c"
    assert _values(query, "c") == [3]


def test_edge_alias_marks_every_matched_edge():
    out = _graph().chain([n(), e_forward(name="e"), n()], engine="pandas")._edges
    assert len(out) == 4 and out["e"].all()


@pytest.mark.parametrize("ops", [
    [n({"id": 1}), e_forward(hops=2), n()],
    [n({"id": 1}), e_forward(), n(), e_forward(), n()],
])
def test_attached_index_matches_scan(ops):
    scan = _graph().chain(ops, engine="pandas")
    indexed = _graph().gfql_index_all().chain(ops, engine="pandas")
    assert sorted(indexed._nodes["id"]) == sorted(scan._nodes["id"]) == [1, 2, 3]
    assert sorted(zip(indexed._edges["s"], indexed._edges["d"])) == [(1, 2), (2, 3)]


def test_no_temporary_column_escapes():
    out = _graph().chain([n(), e_forward(), n()], engine="pandas")._edges
    assert not [col for col in out.columns if str(col).startswith("__gfql_")]
