"""Reproductions for integer payload widening at GFQL left-merge sites (#2601)."""

import pandas as pd
import pytest

from graphistry.Engine import Engine
from graphistry.compute import e_forward, n
from graphistry.compute.gfql.df_executor import DFSamePathExecutor, build_same_path_inputs
from graphistry.compute.gfql.cypher.procedures.common import (
    merge_edge_property_rows,
    merge_node_property_columns,
    merge_node_property_rows,
)
from graphistry.compute.gfql.same_path import where_filter as where_filter_module
from graphistry.compute.gfql.same_path.where_filter import apply_edge_where_post_prune
from graphistry.compute.gfql.same_path_types import PathState, col, compare
from graphistry.compute.gfql.merge import gfql_merge_preserve_integer_payloads
from graphistry.compute.gfql.row import pipeline as pipeline_module
from graphistry.compute.gfql.row.pipeline import RowPipelineMixin
from graphistry.tests.test_compute import CGFull


LARGE_INT = 2**53 + 1


def _cudf_graph(cudf, nodes: pd.DataFrame, edges: pd.DataFrame):
    return CGFull().nodes(cudf.from_pandas(nodes), "id").edges(
        cudf.from_pandas(edges), "src", "dst"
    )


def _assert_nullable_int64_with_exact_large_value(series) -> None:
    values = series.dropna().to_arrow().to_pylist()
    observed = {
        "dtype": str(series.dtype),
        "null_count": int(series.isna().sum()),
        "non_null_values": values,
    }
    assert observed == {
        "dtype": "int64",
        "null_count": 1,
        "non_null_values": [LARGE_INT],
    }


def test_issue_2601_native_merge_dtype_probe_with_and_without_unmatched_rows() -> None:
    cudf = pytest.importorskip("cudf")
    left = cudf.DataFrame(
        {"id": [0, 1, 2, 3], "left_value": cudf.Series([10, 11, 12, 13], dtype="int64")}
    )
    matched = cudf.DataFrame(
        {"id": [0, 1, 2, 3], "payload": cudf.Series([LARGE_INT] * 4, dtype="int64")}
    )
    with_unmatched = cudf.DataFrame(
        {"id": [0, 1, 2], "payload": cudf.Series([LARGE_INT] * 3, dtype="int64")}
    )
    outer_left = cudf.DataFrame(
        {"id": [0, 1], "left_payload": cudf.Series([LARGE_INT] * 2, dtype="int64")}
    )
    outer_right = cudf.DataFrame(
        {"id": [0, 2], "right_payload": cudf.Series([LARGE_INT] * 2, dtype="int64")}
    )
    right_left = cudf.DataFrame(
        {"id": [0, 1, 2], "left_payload": cudf.Series([LARGE_INT] * 3, dtype="int64")}
    )
    right_keys = cudf.DataFrame({"id": [0, 1, 2, 3]})

    all_matched_result = left.merge(matched, on="id", how="left")
    unmatched_result = left.merge(with_unmatched, on="id", how="left")
    outer_matched_result = outer_left.merge(
        cudf.DataFrame(
            {"id": [0, 1], "right_payload": cudf.Series([LARGE_INT] * 2, dtype="int64")}
        ),
        on="id",
        how="outer",
    )
    outer_unmatched_result = outer_left.merge(outer_right, on="id", how="outer")
    right_unmatched_result = right_left.merge(right_keys, on="id", how="right")

    print(
        "native cuDF merge dtype probe: "
        f"left-all-matched={all_matched_result['payload'].dtype}, "
        f"left-unmatched={unmatched_result['payload'].dtype}, "
        f"outer-all-matched={outer_matched_result['left_payload'].dtype}/"
        f"{outer_matched_result['right_payload'].dtype}, "
        f"outer-unmatched={outer_unmatched_result['left_payload'].dtype}/"
        f"{outer_unmatched_result['right_payload'].dtype}, "
        f"right-unmatched={right_unmatched_result['left_payload'].dtype}"
    )
    assert str(all_matched_result["payload"].dtype) == "int64"
    assert str(outer_matched_result["left_payload"].dtype) == "int64"
    assert str(outer_matched_result["right_payload"].dtype) == "int64"
    assert len(unmatched_result) == len(left)
    assert str(unmatched_result["payload"].dtype) in ("int64", "float64")
    assert str(outer_unmatched_result["left_payload"].dtype) in ("int64", "float64")
    assert str(outer_unmatched_result["right_payload"].dtype) in ("int64", "float64")
    assert str(right_unmatched_result["left_payload"].dtype) in ("int64", "float64")


def test_issue_2601_shared_helper_outer_join_preserves_both_integer_sides() -> None:
    cudf = pytest.importorskip("cudf")
    left = cudf.DataFrame(
        {"id": ["left-only"], "left_value": cudf.Series([LARGE_INT], dtype="int64")}
    )
    right = cudf.DataFrame(
        {"id": ["right-only"], "right_value": cudf.Series([LARGE_INT], dtype="int64")}
    )

    result = gfql_merge_preserve_integer_payloads(left, right, on="id", how="outer")

    for column in ("left_value", "right_value"):
        assert str(result[column].dtype) == "int64"
        assert result[column].isna().sum() == 1
        assert result[column].dropna().to_arrow().to_pylist() == [LARGE_INT]
    assert str(left["left_value"].dtype) == "int64"
    assert str(right["right_value"].dtype) == "int64"


def test_issue_2601_shared_helper_left_join_preserves_nullable_integer_payload() -> None:
    cudf = pytest.importorskip("cudf")
    left = cudf.DataFrame({"id": [0, 1], "left_value": cudf.Series([LARGE_INT, LARGE_INT + 1], dtype="int64")})
    right = cudf.DataFrame({"id": [0], "right_value": cudf.Series([LARGE_INT + 2], dtype="int64")})

    result = gfql_merge_preserve_integer_payloads(left, right, on="id", how="left")

    assert str(result["right_value"].dtype) == "int64"
    assert int(result["right_value"].isna().sum()) == 1
    assert result["right_value"].dropna().to_arrow().to_pylist() == [LARGE_INT + 2]
    assert str(left["left_value"].dtype) == "int64"
    assert str(right["right_value"].dtype) == "int64"


def test_issue_2601_shared_helper_right_join_preserves_left_integer_payload() -> None:
    cudf = pytest.importorskip("cudf")
    left = cudf.DataFrame(
        {"id": [0, 1], "left_value": cudf.Series([LARGE_INT, LARGE_INT + 1], dtype="int64")}
    )
    right = cudf.DataFrame({"id": [0, 1, 2]})

    result = gfql_merge_preserve_integer_payloads(left, right, on="id", how="right")

    assert str(result["left_value"].dtype) == "int64"
    assert int(result["left_value"].isna().sum()) == 1
    assert sorted(result["left_value"].dropna().to_arrow().to_pylist()) == [LARGE_INT, LARGE_INT + 1]
    assert str(left["left_value"].dtype) == "int64"
    assert str(right["id"].dtype) == "int64"


def test_issue_2601_nullable_recovery_keeps_duplicate_key_payload_association() -> None:
    cudf = pytest.importorskip("cudf")
    left = cudf.DataFrame({"id": [1, 1, 2]})
    right = cudf.DataFrame(
        {
            "id": [1, 1, 3],
            "marker": ["first", "second", "right-only"],
            "payload": cudf.Series([LARGE_INT, LARGE_INT + 1, LARGE_INT + 2], dtype="int64"),
        }
    )

    result = gfql_merge_preserve_integer_payloads(left, right, on="id", how="left")
    matched = result.loc[result["id"] == 1, ["marker", "payload"]]
    observed = sorted(zip(matched["marker"].to_arrow().to_pylist(), matched["payload"].to_arrow().to_pylist()))

    assert str(result["payload"].dtype) == "int64"
    assert int(result["payload"].isna().sum()) == 1
    assert observed == [
        ("first", LARGE_INT),
        ("first", LARGE_INT),
        ("second", LARGE_INT + 1),
        ("second", LARGE_INT + 1),
    ]


def test_issue_2601_row_alias_property_reattach_keeps_int64_with_unmatched_alias() -> None:
    cudf = pytest.importorskip("cudf")
    base_nodes = cudf.DataFrame(
        {"id": ["present"], "value": cudf.Series([LARGE_INT], dtype="int64")}
    )
    bindings = cudf.DataFrame({"b": ["present", "missing"]})
    lookup = RowPipelineMixin._gfql_node_alias_lookup_frame(base_nodes, "id", "b")

    attached = gfql_merge_preserve_integer_payloads(
        bindings,
        lookup,
        left_on="b",
        right_on="id",
        how="left",
        suffixes=("", "__b_join__"),
    )
    restored = RowPipelineMixin._gfql_restore_alias_property_dtypes(
        attached, base_nodes, "b"
    )

    _assert_nullable_int64_with_exact_large_value(restored["b.value"])


def test_issue_2601_procedure_node_property_merge_keeps_int64_with_unmatched_key() -> None:
    cudf = pytest.importorskip("cudf")
    nodes = pd.DataFrame(
        {"id": ["present", "unmatched"], "other": [1, 2]},
    )
    edges = pd.DataFrame({"src": ["present"], "dst": ["unmatched"]})
    graph = _cudf_graph(cudf, nodes, edges)
    produced_rows = cudf.from_pandas(
        pd.DataFrame(
            {"nodeId": ["present"], "score": pd.Series([LARGE_INT], dtype="int64")}
        )
    )

    result = merge_node_property_rows(
        graph,
        produced_rows,
        source_value_col="score",
        output_value_col="score",
    )

    _assert_nullable_int64_with_exact_large_value(result._nodes["score"])


def test_issue_2601_procedure_node_property_columns_keeps_int64_with_unmatched_key() -> None:
    cudf = pytest.importorskip("cudf")
    nodes = pd.DataFrame({"id": ["present", "unmatched"], "other": [1, 2]})
    edges = pd.DataFrame({"src": ["present"], "dst": ["unmatched"]})
    graph = _cudf_graph(cudf, nodes, edges)
    produced_rows = cudf.from_pandas(
        pd.DataFrame(
            {"nodeId": ["present"], "score": pd.Series([LARGE_INT], dtype="int64")}
        )
    )

    result = merge_node_property_columns(
        graph, produced_rows, value_columns=["score"]
    )

    _assert_nullable_int64_with_exact_large_value(result._nodes["score"])


def test_issue_2601_procedure_edge_property_merge_keeps_int64_with_unmatched_key() -> None:
    cudf = pytest.importorskip("cudf")
    nodes = pd.DataFrame({"id": ["a", "b", "c"], "other": [1, 2, 3]})
    edges = pd.DataFrame(
        {"src": ["a", "b"], "dst": ["b", "c"], "other": [1, 2]}
    )
    graph = _cudf_graph(cudf, nodes, edges)
    produced_rows = cudf.from_pandas(
        pd.DataFrame(
            {
                "source": ["a"],
                "destination": ["b"],
                "score": pd.Series([LARGE_INT], dtype="int64"),
            }
        )
    )

    result = merge_edge_property_rows(
        graph,
        produced_rows,
        source_value_col="score",
        output_value_col="score",
    )

    _assert_nullable_int64_with_exact_large_value(result._edges["score"])


def test_issue_2601_where_filter_node_attribute_attach_keeps_int64(monkeypatch) -> None:
    cudf = pytest.importorskip("cudf")
    nodes = pd.DataFrame(
        {
            "id": ["source", "present"],
            "value": pd.Series([0, LARGE_INT], dtype="int64"),
        }
    )
    edges = pd.DataFrame(
        {
            "src": ["source", "source"],
            "dst": ["present", "missing"],
            "score": pd.Series([LARGE_INT, LARGE_INT], dtype="int64"),
        }
    )
    graph = _cudf_graph(cudf, nodes, edges)
    chain = [n(name="start"), e_forward(name="rel"), n(name="end")]
    where = [compare(col("end", "value"), "==", col("rel", "score"))]
    executor = DFSamePathExecutor(
        build_same_path_inputs(graph, chain, where, Engine.CUDF)
    )
    executor.forward_steps = [graph, graph, graph]
    state = PathState.from_mutable({0: {"source"}}, {})
    captured = []
    original_merge = where_filter_module.gfql_merge_preserve_integer_payloads

    def capture_node_attribute_merge(left, right, *args, **kwargs):
        merged = original_merge(left, right, *args, **kwargs)
        if (
            kwargs.get("how") == "left"
            and kwargs.get("on") == "n2"
            and "n2_value" in right.columns
        ):
            captured.append(merged["n2_value"].copy())
        return merged

    monkeypatch.setattr(where_filter_module, "gfql_merge_preserve_integer_payloads", capture_node_attribute_merge)
    # Keep the assertion focused on the merge result. The synthetic state deliberately
    # includes an endpoint absent from the node domain; domain reconciliation is unrelated.
    monkeypatch.setattr(where_filter_module, "domain_intersect", lambda left, right: left)

    apply_edge_where_post_prune(executor, state)

    assert len(captured) == 1
    _assert_nullable_int64_with_exact_large_value(captured[0])


def test_issue_2601_public_optional_match_alias_reattach_keeps_int64(monkeypatch) -> None:
    cudf = pytest.importorskip("cudf")
    nodes = cudf.DataFrame(
        {
            "id": ["root-1", "root-2", "present"],
            "kind": ["root", "root", "leaf"],
            "value": cudf.Series([0, 0, LARGE_INT], dtype="int64"),
        }
    )
    edges = cudf.DataFrame({"src": ["root-1"], "dst": ["present"], "t": ["R"]})
    graph = CGFull().nodes(nodes, "id").edges(edges, "src", "dst")

    captured = []
    original_merge = pipeline_module.gfql_merge_preserve_integer_payloads

    def capture_alias_merge(left, right, *args, **kwargs):
        merged = original_merge(left, right, *args, **kwargs)
        if (
            "b.value" in right.columns
            and kwargs.get("left_on") == "b"
            and kwargs.get("right_on") == "id"
        ):
            value = merged["b.value"]
            captured.append((len(left), len(right), str(value.dtype), int(value.isna().sum())))
        return merged

    monkeypatch.setattr(pipeline_module, "gfql_merge_preserve_integer_payloads", capture_alias_merge)
    result = graph.gfql(
        "MATCH (a {kind:'root'}) OPTIONAL MATCH (a)-[{t:'R'}]->(b) "
        "RETURN b.value AS value",
        engine="cudf",
    )

    _assert_nullable_int64_with_exact_large_value(result._nodes["value"])
    # The null-extended optional row is produced outside this reattach merge;
    # only the matched alias reaches the property lookup.
    assert captured == [(1, 1, "int64", 0)]


def test_issue_2601_public_match_with_unmaterialized_endpoint_keeps_int64() -> None:
    cudf = pytest.importorskip("cudf")
    nodes = cudf.DataFrame(
        {
            "id": ["root", "present"],
            "value": cudf.Series([0, LARGE_INT], dtype="int64"),
        }
    )
    edges = cudf.DataFrame(
        {"src": ["root", "root"], "dst": ["present", "unmaterialized"], "t": ["R", "R"]}
    )
    graph = CGFull().nodes(nodes, "id").edges(edges, "src", "dst")

    result = graph.gfql(
        "MATCH (a)-[{t:'R'}]->(b) RETURN b.value AS value",
        engine="cudf",
    )

    assert len(result._nodes) == 1
    assert str(result._nodes["value"].dtype) == "int64"
    assert result._nodes["value"].to_arrow().to_pylist() == [LARGE_INT]
