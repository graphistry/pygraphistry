import pytest
import numpy as np
import pandas as pd
import graphistry
from graphistry.compute.gfql.row import frame_ops as row_frame_ops


def _graph(values):
    nodes = pd.DataFrame({
        "id": list(range(1, len(values) + 1)),
        "v": pd.Series(values, dtype="object"),
    })
    edges = pd.DataFrame({"s": [1], "d": [1]})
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
    nodes = pd.DataFrame({
        "id": [1, 2, 3],
        "v": pd.Series([True, "1", 1], dtype="object"),
    })
    edges = pd.DataFrame({"s": [1, 2, 3], "d": [2, 3, 1]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    rows = g.gfql(
        "MATCH (a)-[]->(b) WITH a, count(*) AS n RETURN a.id AS i, a.v AS v ORDER BY i",
        engine="pandas",
    )._nodes.to_dict("records")
    assert _typed(rows, "v") == [("bool", True), ("str", "1"), ("int", 1)]


def test_missing_values_in_homogeneous_string_object_column():
    g = _graph(["a", pd.NA, "b"])
    counted = g.gfql("MATCH (n) RETURN count(DISTINCT n.v) AS c", engine="pandas")._nodes
    assert int(counted["c"].iloc[0]) == 2

    distinct_rows = g.gfql("MATCH (n) RETURN DISTINCT n.v AS v", engine="pandas")._nodes
    assert len(distinct_rows) == 3

    g_multi_na = _graph(["a", None, pd.NA, float("nan"), "b", "a"])
    assert int(
        g_multi_na.gfql("MATCH (n) RETURN count(DISTINCT n.v) AS c", engine="pandas")._nodes["c"].iloc[0]
    ) == 2
    assert len(g_multi_na.gfql("MATCH (n) RETURN DISTINCT n.v AS v", engine="pandas")._nodes) == 3
    grouped = g_multi_na.gfql("MATCH (n) RETURN n.v AS v, count(*) AS c", engine="pandas")._nodes
    assert len(grouped) == 3
    assert sorted(int(x) for x in grouped["c"].tolist()) == [1, 2, 3]


def test_missing_values_in_mixed_object_column():
    g = _graph([True, 1, None, pd.NA, float("nan"), np.float32("nan"), pd.NaT, "a", np.bool_(True)])
    counted = g.gfql("MATCH (n) RETURN count(DISTINCT n.v) AS c", engine="pandas")._nodes
    assert int(counted["c"].iloc[0]) == 3

    distinct_rows = g.gfql("MATCH (n) RETURN DISTINCT n.v AS v", engine="pandas")._nodes
    assert len(distinct_rows) == 4

    grouped = g.gfql("MATCH (n) RETURN n.v AS v, count(*) AS c", engine="pandas")._nodes
    assert len(grouped) == 4
    assert sorted(int(x) for x in grouped["c"].tolist()) == [1, 1, 2, 5]


def test_homogeneous_object_strings_fast_path():
    g = _graph(["alpha", "beta", "alpha", "gamma"])
    assert not row_frame_ops._object_series_needs_typed_keys(g._nodes["v"])
    assert int(
        g.gfql("MATCH (n) RETURN count(DISTINCT n.v) AS c", engine="pandas")._nodes["c"].iloc[0]
    ) == 3
    assert len(g.gfql("MATCH (n) RETURN DISTINCT n.v AS v", engine="pandas")._nodes) == 3
    grouped = g.gfql("MATCH (n) RETURN n.v AS v, count(*) AS c", engine="pandas")._nodes
    assert len(grouped) == 3


def test_nested_containers_and_unhashable_objects_in_distinct_keys():
    class _Unhashable:
        __hash__ = None  # type: ignore[assignment]
        def __repr__(self) -> str:
            return "Unhashable()"

    assert row_frame_ops._cypher_distinct_key([True, pd.NA]) != row_frame_ops._cypher_distinct_key([1, pd.NA])
    assert row_frame_ops._cypher_distinct_key([pd.NA]) == row_frame_ops._cypher_distinct_key([None])
    assert row_frame_ops._cypher_distinct_key({"k": True}) != row_frame_ops._cypher_distinct_key({"k": 1})
    assert row_frame_ops._cypher_distinct_key(_Unhashable()) == ("repr", "Unhashable()")
    assert row_frame_ops._cypher_distinct_key_or_none(pd.NA) is None
    assert row_frame_ops._cypher_distinct_key_or_none(np.datetime64("NaT")) is None
    assert row_frame_ops._cypher_distinct_key_or_none(True) == ("bool", True)


@pytest.mark.parametrize("missing", [
    pd.NaT,
    np.datetime64("NaT", "ns"),
    np.timedelta64("NaT", "ns"),
])
@pytest.mark.parametrize("nonmissing", [
    ["a", "b", "a"],
    [1, 2, 1],
    [1.5, 2.5, 1.5],
    [True, False, True],
])
def test_homogeneous_object_columns_with_nat_use_native_fast_path(monkeypatch, missing, nonmissing):
    values = [*nonmissing, missing, pd.NA, None, float("nan")]
    g = _graph(values)
    assert not row_frame_ops._object_series_needs_typed_keys(g._nodes["v"])

    def unexpected_typed_key(value):
        pytest.fail("homogeneous column should not use per-value typed keys")

    monkeypatch.setattr(row_frame_ops, "_cypher_distinct_key", unexpected_typed_key)
    monkeypatch.setattr(row_frame_ops, "_cypher_distinct_key_or_none", unexpected_typed_key)

    counted = g.gfql("MATCH (n) RETURN count(DISTINCT n.v) AS c", engine="pandas")._nodes
    assert int(counted["c"].iloc[0]) == 2
    distinct_rows = g.gfql("MATCH (n) RETURN DISTINCT n.v AS v", engine="pandas")._nodes
    assert len(distinct_rows) == 3
    grouped = g.gfql("MATCH (n) RETURN n.v AS v, count(*) AS c", engine="pandas")._nodes
    assert sorted(int(x) for x in grouped["c"].tolist()) == [1, 2, 4]

    nodes = g._nodes.copy()
    nodes["grp"] = [0, 0, 0, 0, 1, 1, 1]
    g2 = graphistry.nodes(nodes, "id").edges(g._edges, "s", "d")
    per_group = g2.gfql(
        "MATCH (n) RETURN n.grp AS grp, count(DISTINCT n.v) AS c ORDER BY grp", engine="pandas"
    )._nodes
    assert [int(x) for x in per_group["c"].tolist()] == [2, 0]


def test_nat_does_not_disable_typed_keys_for_mixed_booleans_and_integers():
    g = _graph([True, 1, pd.NaT, None, True, 1])
    assert row_frame_ops._object_series_needs_typed_keys(g._nodes["v"])
    counted = g.gfql("MATCH (n) RETURN count(DISTINCT n.v) AS c", engine="pandas")._nodes
    assert int(counted["c"].iloc[0]) == 2
    grouped = g.gfql("MATCH (n) RETURN n.v AS v, count(*) AS c", engine="pandas")._nodes
    assert sorted(int(x) for x in grouped["c"].tolist()) == [2, 2, 2]
