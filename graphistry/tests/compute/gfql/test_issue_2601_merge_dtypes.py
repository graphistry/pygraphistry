"""Reproductions for integer payload widening at GFQL left-merge sites (#2601)."""

import pandas as pd
import pytest
from typing import Tuple

from graphistry.Engine import Engine
from graphistry.compute import e_forward, n
from graphistry.compute.ast import join_apply, rows, with_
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
from graphistry.compute.gfql.merge import (
    _changed_integer_payloads,
    _merge_output_name,
    _nullable_integer_dtype_name,
    _recover_promoted_integer_payloads,
)
from graphistry.compute.gfql.row import pipeline as pipeline_module
from graphistry.compute.gfql.row.pipeline import RowPipelineMixin
from graphistry.tests.test_compute import CGFull


LARGE_INT = 2**53 + 1


def test_issue_2601_pandas_merge_helper_preserves_native_overlap_and_suffix_behavior() -> None:
    left = pd.DataFrame({"source_key": [1, 2], "value": [10, 20], "shared": ["l1", "l2"]})
    right = pd.DataFrame({"target_key": [1, 3], "value": [100, 300], "shared": ["r1", "r3"]})
    kwargs = {
        "left_on": "source_key",
        "right_on": "target_key",
        "how": "outer",
        "suffixes": ("_left", "_right"),
    }

    result = gfql_merge_preserve_integer_payloads(left, right, engine="pandas", **kwargs)

    pd.testing.assert_frame_equal(result, left.merge(right, **kwargs))
    assert list(result.columns) == [
        "source_key", "value_left", "shared_left", "target_key", "value_right", "shared_right"
    ]


def test_issue_2601_pandas_merge_helper_rejects_invalid_join_key_arguments() -> None:
    left = pd.DataFrame({"id": [1]})
    right = pd.DataFrame({"id": [1]})

    with pytest.raises(ValueError, match="Cannot specify both"):
        gfql_merge_preserve_integer_payloads(left, right, on="id", left_on="id", right_on="id")
    with pytest.raises(ValueError, match="Must specify either"):
        gfql_merge_preserve_integer_payloads(left, right, left_on="id")


@pytest.mark.parametrize("how", ["inner", "left"])
def test_issue_2601_pandas_merge_helper_preserves_duplicate_non_key_columns(how: str) -> None:
    left = pd.DataFrame([[1, 10, 11], [2, 20, 21]], columns=["id", "value", "value"])
    right = pd.DataFrame({"id": [1], "payload": [100]})

    result = gfql_merge_preserve_integer_payloads(left, right, on="id", how=how)

    pd.testing.assert_frame_equal(result, left.merge(right, on="id", how=how))


def test_issue_2601_shared_merge_schema_helpers_cover_suffixes_and_promotion_decisions() -> None:
    assert _merge_output_name("value", {"key", "value"}, "_L") == "value_L"
    assert _merge_output_name("key", {"key"}, "_L") == "key_L"
    assert _changed_integer_payloads(
        {"value": "int64", "same": "int64", "absent": "int64"},
        {"join_key", "value", "same"},
        {"value_L": "float64", "same_L": "int64"},
        "_L",
    ) == {"value": "int64"}
    assert _changed_integer_payloads(
        {"a": "int64"}, {"a"}, {"a_y": "float64"}, "_y"
    ) == {"a": "int64"}
    assert _changed_integer_payloads(
        {"b": "int64"}, {"b"}, {"b_left": "float64"}, "_left"
    ) == {"b": "int64"}
    assert _merge_output_name("a", {"a"}, "") == "a"
    dtype_names = (
        "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"
    )
    nullable_input_names = (
        "Int8", "Int16", "Int32", "Int64", "UInt8", "UInt16", "UInt32", "UInt64"
    )
    expected_nullable_names = ["Int8", "Int16", "Int32", "Int64", "UInt8", "UInt16", "UInt32", "UInt64"]
    for name, nullable_input, expected in zip(dtype_names, nullable_input_names, expected_nullable_names):
        assert _nullable_integer_dtype_name(pd.api.types.pandas_dtype(name)) == expected
        assert _nullable_integer_dtype_name(pd.api.types.pandas_dtype(nullable_input)) == expected


def test_issue_2601_recovery_helper_roundtrips_nullable_large_integer_and_null() -> None:
    left = pd.DataFrame(
        {"a": pd.array(["match", "left-only"], dtype="string"), "left_value": pd.array([LARGE_INT, 7], dtype="Int64")}
    )
    right = pd.DataFrame(
        {"b": pd.array(["match", "right-only"], dtype="string"), "a": pd.array([LARGE_INT, LARGE_INT + 1], dtype="Int64")}
    )
    merge_args = {"left_on": "a", "right_on": "b", "how": "outer", "sort": False, "suffixes": ("_x", "_y")}
    left_before = left.copy(deep=True)
    right_before = right.copy(deep=True)
    native = left.merge(right, **merge_args)
    promoted = native.copy()
    promoted["a_y"] = promoted["a_y"].astype("float64")
    changed_right = _changed_integer_payloads(
        {"a": right["a"].dtype}, set(left.columns), dict(promoted.dtypes), "_y"
    )
    assert changed_right == {"a": right["a"].dtype}

    recovered = _recover_promoted_integer_payloads(
        left,
        right,
        promoted,
        {},
        changed_right,
        set(left.columns),
        set(right.columns),
        merge_args,
        ("_x", "_y"),
    )

    assert str(recovered["a_y"].dtype) == "Int64"
    assert int(recovered["a_y"].isna().sum()) == 1
    assert recovered.dropna(subset=["b"]).set_index("b")["a_y"].to_dict() == {
        "match": LARGE_INT,
        "right-only": LARGE_INT + 1,
    }
    pd.testing.assert_frame_equal(left, left_before)
    pd.testing.assert_frame_equal(right, right_before)


def test_issue_2601_recovery_helper_roundtrips_left_promoted_payload() -> None:
    left = pd.DataFrame(
        {"a": pd.array(["match", "left-only"], dtype="string"), "b": pd.array([LARGE_INT, LARGE_INT + 1], dtype="Int64")}
    )
    right = pd.DataFrame({"b": pd.array(["match", "right-only"], dtype="string")})
    merge_args = {"left_on": "a", "right_on": "b", "how": "outer", "sort": False, "suffixes": ("_x", "_y")}
    left_before = left.copy(deep=True)
    right_before = right.copy(deep=True)
    native = left.merge(right, **merge_args)
    promoted = native.copy()
    promoted["b_x"] = promoted["b_x"].astype("float64")
    changed_left = _changed_integer_payloads(
        {"b": left["b"].dtype}, set(right.columns), dict(promoted.dtypes), "_x"
    )
    assert changed_left == {"b": left["b"].dtype}

    recovered = _recover_promoted_integer_payloads(
        left,
        right,
        promoted,
        changed_left,
        {},
        set(left.columns),
        set(right.columns),
        merge_args,
        ("_x", "_y"),
    )

    assert str(recovered["b_x"].dtype) == "Int64"
    assert int(recovered["b_x"].isna().sum()) == 1
    assert recovered.dropna(subset=["a"]).set_index("a")["b_x"].to_dict() == {
        "match": LARGE_INT,
        "left-only": LARGE_INT + 1,
    }
    assert recovered.loc[recovered["a"].isna(), "b_x"].isna().all()
    pd.testing.assert_frame_equal(left, left_before)
    pd.testing.assert_frame_equal(right, right_before)


def test_issue_2601_recovery_helper_noop_returns_native_result() -> None:
    left = pd.DataFrame({"id": [1]})
    right = pd.DataFrame({"id": [1]})
    native = left.merge(right, on="id")

    assert _recover_promoted_integer_payloads(
        left, right, native, {}, {}, {"id"}, {"id"}, {"on": "id"}, ("_x", "_y")
    ) is native


def test_issue_2601_pandas_auto_engine_converts_only_the_mixed_engine_side() -> None:
    pl = pytest.importorskip("polars")
    left = pd.DataFrame({"source_key": [1, 2], "left_value": [10, 20]})
    right = pl.DataFrame({"target_key": [1], "right_value": [100]})

    result = gfql_merge_preserve_integer_payloads(
        left, right, left_on="source_key", right_on="target_key", how="left"
    )

    assert isinstance(result, pd.DataFrame)
    expected = left.merge(right.to_pandas(), left_on="source_key", right_on="target_key", how="left")
    pd.testing.assert_frame_equal(result, expected)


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


def test_issue_2601_internal_integer_marker_does_not_trigger_recovery(monkeypatch) -> None:
    cudf = pytest.importorskip("cudf")
    left = cudf.DataFrame({"id": [1, 2]})
    right = cudf.DataFrame(
        {"id": [1], "__gfql_internal_seen_flag__": cudf.Series([1], dtype="int64")}
    )
    original_merge = cudf.DataFrame.merge
    merge_calls = []

    def count_merge(self, *args, **kwargs):
        merge_calls.append(None)
        return original_merge(self, *args, **kwargs)

    monkeypatch.setattr(cudf.DataFrame, "merge", count_merge)
    result = gfql_merge_preserve_integer_payloads(
        left,
        right,
        on="id",
        how="left",
        right_non_payload_columns={"__gfql_internal_seen_flag__"},
    )

    assert len(merge_calls) == 1
    marker = result["__gfql_internal_seen_flag__"]
    assert marker.isna().to_arrow().to_pylist() == [False, True]
    assert marker.dropna().to_arrow().to_pylist() == [1]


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


def test_issue_2601_shared_helper_preserves_nullable_integer_source_payloads_on_both_sides() -> None:
    cudf = pytest.importorskip("cudf")
    left = cudf.from_pandas(
        pd.DataFrame({"id": ["left-only"], "left_value": pd.Series([LARGE_INT], dtype="Int64")})
    )
    right = cudf.from_pandas(
        pd.DataFrame({"id": ["right-only"], "right_value": pd.Series([LARGE_INT + 1], dtype="UInt64")})
    )
    original_left_dtype = str(left["left_value"].dtype)
    original_right_dtype = str(right["right_value"].dtype)

    result = gfql_merge_preserve_integer_payloads(left, right, on="id", how="outer")

    assert str(result["left_value"].dtype) == original_left_dtype
    assert str(result["right_value"].dtype) == original_right_dtype
    assert int(result["left_value"].isna().sum()) == 1
    assert int(result["right_value"].isna().sum()) == 1
    assert result["left_value"].dropna().to_arrow().to_pylist() == [LARGE_INT]
    assert result["right_value"].dropna().to_arrow().to_pylist() == [LARGE_INT + 1]


@pytest.mark.parametrize(
    ("suffixes", "right_payload_name"),
    [(("_left", "_right"), "a_right"), (("_left", ""), "a")],
)
def test_issue_2601_opposite_key_payload_suffix_preserves_exact_integer(
    suffixes: Tuple[str, str], right_payload_name: str
) -> None:
    cudf = pytest.importorskip("cudf")
    left = cudf.DataFrame(
        {
            "a": ["match", "left-only"],
            "b": cudf.Series([LARGE_INT, LARGE_INT + 2], dtype="int64"),
        }
    )
    right = cudf.DataFrame(
        {
            "b": ["match", "right-only"],
            "a": cudf.Series([LARGE_INT + 1, LARGE_INT + 3], dtype="int64"),
        }
    )

    result = gfql_merge_preserve_integer_payloads(
        left,
        right,
        left_on="a",
        right_on="b",
        how="outer",
        suffixes=suffixes,
    )

    assert right_payload_name in result.columns
    assert str(result[right_payload_name].dtype) == "int64"
    assert int(result[right_payload_name].isna().sum()) == 1
    assert sorted(result[right_payload_name].dropna().to_arrow().to_pylist()) == [
        LARGE_INT + 1,
        LARGE_INT + 3,
    ]
    left_payload_name = "b_left"
    assert str(result[left_payload_name].dtype) == "int64"
    assert int(result[left_payload_name].isna().sum()) == 1
    assert sorted(result[left_payload_name].dropna().to_arrow().to_pylist()) == [
        LARGE_INT,
        LARGE_INT + 2,
    ]


def test_issue_2601_same_name_paired_join_key_is_not_suffixed() -> None:
    cudf = pytest.importorskip("cudf")
    left = cudf.DataFrame({"id": ["left-only"], "left_value": [LARGE_INT]})
    right = cudf.DataFrame({"id": ["right-only"], "right_value": [LARGE_INT + 1]})

    result = gfql_merge_preserve_integer_payloads(left, right, on="id", how="outer")

    assert "id" in result.columns
    assert "id_x" not in result.columns and "id_y" not in result.columns
    assert sorted(result["left_value"].dropna().to_arrow().to_pylist()) == [LARGE_INT]
    assert sorted(result["right_value"].dropna().to_arrow().to_pylist()) == [LARGE_INT + 1]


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


def test_issue_2601_pandas_procedure_node_property_columns_matches_native_merge() -> None:
    nodes = pd.DataFrame({"id": ["present", "unmatched"], "score": [5, 6], "keep": [10, 20]})
    edges = pd.DataFrame({"src": ["present"], "dst": ["unmatched"]})
    graph = CGFull().nodes(nodes, "id").edges(edges, "src", "dst")
    produced_rows = pd.DataFrame({"nodeId": ["present"], "score": [7]})

    result = merge_node_property_columns(graph, produced_rows, value_columns=["score"])

    expected = nodes.drop(columns=["score"]).merge(
        produced_rows.rename(columns={"nodeId": "id"})[["id", "score"]],
        on="id",
        how="left",
    )
    pd.testing.assert_frame_equal(result._nodes, expected)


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
            captured.append(
                (
                    len(left),
                    len(right),
                    str(value.dtype),
                    int(value.isna().sum()),
                    {col for col in left.columns if "binding_order" in str(col)}
                    <= set(kwargs.get("left_non_payload_columns", ())),
                    {col for col in right.columns if "lookup_order" in str(col)}
                    <= set(kwargs.get("right_non_payload_columns", ())),
                )
            )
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
    assert captured == [(1, 1, "int64", 0, True, True)]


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


def test_issue_2601_unmatched_alias_order_marker_does_not_remerge(monkeypatch) -> None:
    cudf = pytest.importorskip("cudf")
    nodes = cudf.DataFrame({"id": ["root", "present"], "label": ["root", "leaf"]})
    edges = cudf.DataFrame(
        {"src": ["root", "root"], "dst": ["present", "unmaterialized"], "t": ["R", "R"]}
    )
    graph = CGFull().nodes(nodes, "id").edges(edges, "src", "dst")

    merge_calls = 0
    alias_merge_calls = []
    original_df_merge = cudf.DataFrame.merge
    original_helper = pipeline_module.gfql_merge_preserve_integer_payloads

    def count_merge(self, *args, **kwargs):
        nonlocal merge_calls
        merge_calls += 1
        return original_df_merge(self, *args, **kwargs)

    def capture_alias_merge(left, right, *args, **kwargs):
        before = merge_calls
        merged = original_helper(left, right, *args, **kwargs)
        if (
            kwargs.get("left_on") == "b"
            and kwargs.get("right_on") == "id"
            and "b.label" in right.columns
        ):
            left_markers = {
                col for col in left.columns if "binding_order" in str(col)
            }
            right_markers = {
                col for col in right.columns if "lookup_order" in str(col)
            }
            alias_merge_calls.append(
                (
                    merge_calls - before,
                    left_markers,
                    right_markers,
                    set(kwargs.get("left_non_payload_columns", ())),
                    set(kwargs.get("right_non_payload_columns", ())),
                )
            )
        return merged

    monkeypatch.setattr(cudf.DataFrame, "merge", count_merge)
    monkeypatch.setattr(pipeline_module, "gfql_merge_preserve_integer_payloads", capture_alias_merge)

    result = graph.gfql(
        "MATCH (a)-[{t:'R'}]->(b) RETURN b.label AS label",
        engine="cudf",
    )

    assert len(result._nodes) == 1
    assert result._nodes["label"].to_arrow().to_pylist() == ["leaf"]
    assert len(alias_merge_calls) == 1
    merge_count, left_markers, right_markers, ignored_left, ignored_right = alias_merge_calls[0]
    assert left_markers <= ignored_left
    assert len(right_markers) == 1 and right_markers <= ignored_right
    assert merge_count == 1


def test_issue_2601_join_apply_left_empty_right_keeps_left_rows(monkeypatch) -> None:
    left_graph = CGFull().nodes(
        pd.DataFrame({"id": ["a", "b"], "n.id": ["a", "b"]}), "id"
    )
    empty_right = CGFull().nodes(
        pd.DataFrame(
            {
                "n.id": pd.Series(dtype="object"),
                "right_value": pd.Series(dtype="int64"),
            }
        ),
        "n.id",
    )
    monkeypatch.setattr(
        pipeline_module._RowPipelineAdapter,
        "_gfql_binding_ops_row_table",
        lambda *_args, **_kwargs: empty_right,
    )

    result = left_graph.gfql(
        [
            rows(),
            join_apply(
                binding_ops=[{"type": "Node", "name": "n"}],
                join_aliases=["n"],
                how="left",
            ),
        ]
    )

    assert result._nodes["id"].tolist() == ["a", "b"]
    assert result._nodes["right_value"].isna().all()



def test_issue_2601_join_apply_pandas_inner_keeps_exact_right_integer() -> None:
    nodes = pd.DataFrame(
        {
            "id": ["a", "b", "c"],
            "pay": pd.Series([LARGE_INT, LARGE_INT + 1, LARGE_INT + 2], dtype="int64"),
        }
    )
    graph = CGFull().nodes(nodes, "id")

    result = graph.gfql(
        [
            rows(),
            with_([("id", "id"), ("n", "id"), ("pay", "pay")], extend=True),
            join_apply(
                binding_ops=[{"type": "Node", "filter_dict": {"id": ["a", "c"]}, "name": "n"}],
                join_aliases=["n"],
                how="inner",
            ),
        ],
        engine="pandas",
    )

    assert len(result._nodes) == 2
    observed = dict(zip(result._nodes["id"], result._nodes["n.pay"]))
    assert str(result._nodes["n.pay"].dtype) == "int64"
    assert observed == {"a": LARGE_INT, "c": LARGE_INT + 2}


def test_issue_2601_join_apply_cudf_left_keeps_exact_nullable_right_integer() -> None:
    cudf = pytest.importorskip("cudf")
    nodes = cudf.DataFrame(
        {
            "id": ["a", "b", "c"],
            "pay": cudf.Series([LARGE_INT, LARGE_INT + 1, LARGE_INT + 2], dtype="int64"),
        }
    )
    graph = CGFull().nodes(nodes, "id")

    # Exercise the public correlated-binding path. The RHS node filter leaves
    # b unmatched; left projection introduces the plain `n` join alias.
    result = graph.gfql(
        [
            rows(),
            with_([("id", "id"), ("n", "id"), ("pay", "pay")], extend=True),
            join_apply(
                binding_ops=[{"type": "Node", "filter_dict": {"id": ["a", "c"]}, "name": "n"}],
                join_aliases=["n"],
                how="left",
            ),
        ],
        engine="cudf",
    )

    assert len(result._nodes) == 3
    observed = dict(
        zip(
            result._nodes["id"].to_arrow().to_pylist(),
            result._nodes["n.pay"].to_arrow().to_pylist(),
        )
    )
    assert str(result._nodes["n.pay"].dtype) == "int64"
    assert observed == {"a": LARGE_INT, "b": None, "c": LARGE_INT + 2}
