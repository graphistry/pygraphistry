"""After WITH, a name is the column that WITH produced, not the expression it came from."""

import pandas as pd
import pytest

import graphistry


def _records(query, engine):
    nodes, edges = pd.DataFrame({"id": [1, 2], "p": [5, 7]}), pd.DataFrame({"s": [1], "d": [2]})
    if engine != "pandas":
        module = pytest.importorskip(engine)
        nodes, edges = module.from_pandas(nodes), module.from_pandas(edges)
    table = graphistry.nodes(nodes, "id").edges(edges, "s", "d").gfql(query, engine=engine)._nodes
    table = table.to_pandas() if engine != "pandas" else table
    return table.to_dict("records")


@pytest.mark.parametrize("engine", ["pandas", "cudf", "polars"])
@pytest.mark.parametrize("query, expected", [
    ("UNWIND [1] AS x WITH x + 1 AS y RETURN y", [{"y": 2}]),
    ("UNWIND [1, 2] AS x WITH x AS y RETURN y", [{"y": 1}, {"y": 2}]),
    ("UNWIND [1] AS x WITH x, x + 1 AS y WITH y AS x, x AS y RETURN x, y", [{"x": 2, "y": 1}]),
    ("UNWIND [1, 2, 3] AS x WITH x + 1 AS y WHERE y > 2 RETURN y", [{"y": 3}, {"y": 4}]),
    ("UNWIND [1, 3, 2] AS x WITH x * 10 AS y ORDER BY y DESC RETURN y", [{"y": 30}, {"y": 20}, {"y": 10}]),
    ("UNWIND [1] AS x WITH x + 1 AS y WITH y * 2 AS z RETURN z + 1 AS w", [{"w": 5}]),
    ("UNWIND [1, 2, 2] AS x WITH x AS y RETURN y, count(*) AS c ORDER BY y", [{"y": 1, "c": 1}, {"y": 2, "c": 2}]),
], ids=["computed", "rename", "swap", "where", "order-by", "three-stages", "group"])
def test_with_outputs(query, expected, engine):
    assert _records(query, engine) == expected


@pytest.mark.parametrize("engine", ["pandas", "cudf", "polars"])
@pytest.mark.parametrize("tail, expected", [
    ("WITH q AS p, p AS q RETURN p, q", [{"p": 1, "q": 5}, {"p": 2, "q": 7}]),
    ("WITH p + q AS p, p AS q RETURN p, q", [{"p": 6, "q": 5}, {"p": 9, "q": 7}]),
    ("WITH p AS r, p * 2 AS p RETURN r, p", [{"r": 5, "p": 10}, {"r": 7, "p": 14}]),
    ("WITH p AS q, q AS r RETURN q, r", [{"q": 5, "r": 1}, {"q": 7, "r": 2}]),
    ("WITH p AS a, q AS b ORDER BY b DESC LIMIT 1 RETURN a", [{"a": 7}]),
    ("WITH p + 1 AS p WHERE p > 6 RETURN p", [{"p": 8}]),
], ids=["swap", "computed-over-its-own-name", "old-value-kept", "shifted-names", "order-limit", "where-new-value"])
def test_reused_names_hold_the_new_values(tail, expected, engine):
    assert _records("MATCH (n) WITH n.p AS p, n.id AS q " + tail, engine) == expected


@pytest.mark.parametrize("engine", ["pandas", "cudf"])
def test_property_of_a_renamed_node_after_aggregate(engine):
    query = "MATCH (a) WITH a, count(*) AS c WITH a AS b, c RETURN b.p AS p ORDER BY p"
    assert _records(query, engine) == [{"p": 5}, {"p": 7}]


@pytest.mark.parametrize("engine", ["pandas", "cudf"])
def test_part_of_a_duration_literal(engine):
    assert _records("UNWIND [1] AS x WITH duration('P1D') AS d RETURN d.days AS n", engine) == [{"n": 1}]


@pytest.mark.parametrize("engine", ["pandas", "cudf"])
@pytest.mark.parametrize("query, expected", [
    ("UNWIND [[1, 2]] AS x WITH [x IN x WHERE x > 1 | x * 10] AS x RETURN size(x) AS n, x[0] AS first", [{"n": 1, "first": 20}]),
    ("UNWIND [1] AS x WITH x + size([x IN [1, 2] | x]) AS y RETURN y", [{"y": 3}]),
])
def test_a_local_variable_named_like_a_column(query, expected, engine):
    assert _records(query, engine) == expected


@pytest.mark.parametrize("engine", ["pandas", "cudf", "polars"])
@pytest.mark.parametrize("query, expected", [
    ("UNWIND [4] AS x WITH x, 2 AS k RETURN x / k AS r", [{"r": 2}]),
    ("UNWIND [1, 2] AS x WITH x, [1, 3] AS l RETURN x IN l AS r", [{"r": True}, {"r": False}]),
])
def test_a_constant_output_is_still_a_constant(query, expected, engine):
    assert _records(query, engine) == expected
