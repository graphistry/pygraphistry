"""#3238: grouping by the whole node must not turn text properties into numbers."""
import pandas as pd
import pytest

import graphistry

# Other engines raise NotImplementedError for this row op shape (parity-or-error), so pandas is the lane here.
ENGINES = ["pandas"]

GROUPED = "MATCH (a) WITH a, count(*) AS n RETURN a.id AS i, a.k AS who ORDER BY i"
CONTROLS = [
    "MATCH (a) RETURN a.id AS i, a.k AS who ORDER BY i",
    "MATCH (a)-[]->(b) WITH a, count(*) AS n RETURN a.id AS i, a.k AS who ORDER BY i",
]


def _graph(values, engine, index=False):
    nodes = pd.DataFrame({"id": [1, 2, 3], "k": values})
    edges = pd.DataFrame({"s": [1, 2, 3], "d": [2, 3, 1]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    return g.gfql_index_all(engine=engine) if index else g


def _who(g, query, engine):
    out = g.gfql(query, engine=engine)._nodes
    return [None if pd.isna(v) else v for v in out["who"].to_list()]


CASES = [
    pytest.param(["003", "002", "001"], id="leading-zeros"),
    pytest.param(["003", "x", None], id="text-with-null"),
    pytest.param(["x3", "x2", "x1"], id="plain-text"),
    pytest.param(pd.Series([7, None, 9], dtype="Int64"), id="numbers-with-null"),
    pytest.param(pd.Series([1, "2", None], dtype=object), id="mixed-object"),
]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("index", [False, True])
@pytest.mark.parametrize("values", CASES)
def test_whole_node_with_grouping_keeps_property_values_and_types(values, index, engine):
    g = _graph(values, engine, index=index)
    expected = [None if pd.isna(v) else v for v in list(values)]
    assert _who(g, GROUPED, engine) == expected
    for control in CONTROLS:
        assert _who(g, control, engine) == expected
