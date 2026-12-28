import pandas as pd
import graphistry


def _graph(values):
    nodes = pd.DataFrame({
        "id": list(range(1, len(values) + 1)),
        "v": pd.Series(values, dtype="object"),
    })
    edges = pd.DataFrame({"s": [1, 2, 3], "d": [2, 3, 1]})
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _typed(records, key):
    return [(type(row[key]).__name__, row[key]) for row in records]


def test_distinct_keeps_boolean_string_and_integer_apart():
    g = _graph([True, "1", 1])
    rows = g.gfql("MATCH (n) RETURN DISTINCT n.v AS v", engine="pandas")._nodes.to_dict("records")
    assert _typed(rows, "v") == [("bool", True), ("str", "1"), ("int", 1)]

    reversed_rows = _graph([1, "1", True]).gfql(
        "MATCH (n) RETURN DISTINCT n.v AS v", engine="pandas"
    )._nodes.to_dict("records")
    assert _typed(reversed_rows, "v") == [("int", 1), ("str", "1"), ("bool", True)]


def test_grouping_and_count_distinct_keep_boolean_and_integer_apart():
    g = _graph([True, "1", 1])
    grouped = g.gfql("MATCH (n) RETURN n.v AS v, count(*) AS c", engine="pandas")._nodes.to_dict("records")
    assert _typed(grouped, "v") == [("bool", True), ("str", "1"), ("int", 1)]
    assert [row["c"] for row in grouped] == [1, 1, 1]

    counted = g.gfql("MATCH (n) RETURN count(DISTINCT n.v) AS c", engine="pandas")._nodes
    assert int(counted["c"].iloc[0]) == 3


def test_with_node_keeps_integer_property_distinct_from_boolean():
    g = _graph([True, "1", 1])
    rows = g.gfql(
        "MATCH (a)-[]->(b) WITH a, count(*) AS n RETURN a.id AS i, a.v AS v ORDER BY i",
        engine="pandas",
    )._nodes.to_dict("records")
    assert _typed(rows, "v") == [("bool", True), ("str", "1"), ("int", 1)]
