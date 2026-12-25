"""Whole-node returns over joined rows when the node table has only an ID column (#2974)."""
import pandas as pd
import pytest

import graphistry

from .polars_test_utils import to_pandas_any
from .test_endpoint_closure_matrix import ALL_ENGINES, _frame, _require_engine

pytest.importorskip("polars")


@pytest.fixture(params=ALL_ENGINES)
def engine(request):
    _require_engine(request.param)
    return request.param


def _run(engine, query, nodes):
    edges = pd.DataFrame({"src": [1, 2], "dst": [2, 3], "w": [5, 6]})
    g = graphistry.nodes(_frame(nodes, engine), "id").edges(_frame(edges, engine), "src", "dst")
    rows = to_pandas_any(g.gfql(query, engine=engine)._nodes)
    return list(rows.columns), sorted(rows.values.tolist())


@pytest.mark.parametrize("query,columns,rows", [
    ("MATCH (a)-[r]->(b) RETURN a", ["a.id"], [[1], [2]]),
    ("MATCH (a)-[r]->(b) RETURN b", ["b.id"], [[2], [3]]),
    ("MATCH (a)-[r]->(b) RETURN a, b", ["a.id", "b.id"], [[1, 2], [2, 3]]),
    ("MATCH (a)-[r]->(b) RETURN DISTINCT a", ["a.id"], [[1], [2]]),
    ("MATCH (a)-[r]->(b) WITH a RETURN a", ["a.id"], [[1], [2]]),
    ("MATCH (a)-[r]->(b)-[s]->(c) RETURN b", ["b.id"], [[2]]),
    ("MATCH (a)-[r]->(b) RETURN a, r.w AS w", ["a.id", "w"], [[1, 5], [2, 6]]),
    ("MATCH (a)-[r]->(b) RETURN a, r.w AS id", ["a.id", "id"], [[1, 5], [2, 6]]),
    ("MATCH (a)-[r]->(b) RETURN a, count(r) AS c", ["a.id", "c"], [[1, 1], [2, 1]]),
])
def test_id_only_node_returns_only_its_own_columns(engine, query, columns, rows):
    assert _run(engine, query, pd.DataFrame({"id": [1, 2, 3]})) == (columns, rows)


def test_property_named_like_the_alias_does_not_pull_in_other_columns(engine):
    nodes = pd.DataFrame({"id": [1, 2, 3], "a": [7, 8, 9]})
    assert _run(engine, "MATCH (a)-[r]->(b) RETURN a", nodes) == (["a.id"], [[1], [2]])


def test_single_node_source_keeps_a_dotted_property(engine):
    nodes = pd.DataFrame({"id": [1, 2, 3], "m.x": [7, 8, 9]})
    assert _run(engine, "MATCH (a) RETURN a", nodes) == (["a.id", "a.m.x"], [[1, 7], [2, 8], [3, 9]])
