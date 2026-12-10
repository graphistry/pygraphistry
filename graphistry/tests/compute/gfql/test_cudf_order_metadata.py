"""cuDF result-order gathers preserve payload metadata and input-row semantics."""

from decimal import Decimal
import os

import pandas as pd
import pytest
import graphistry

pytestmark = pytest.mark.skipif(
    os.environ.get("TEST_CUDF") != "1", reason="cuDF tests need TEST_CUDF=1"
)


def _payloads(cudf, pd, values):
    return {
        "category": cudf.Series(
            pd.Categorical(
                values["category"], categories=["a", "b", "unused"], ordered=True
            )
        ),
        "decimal": cudf.Series(
            [Decimal(value) if value is not None else None for value in values["decimal"]],
            dtype=cudf.Decimal64Dtype(precision=7, scale=2),
        ),
        "timestamp": cudf.Series(
            [pd.Timestamp(value, tz="UTC") if value is not None else None for value in values["timestamp"]]
        ),
        "list_value": cudf.Series(values["list_value"]),
        "struct_value": cudf.Series(values["struct_value"]),
        "nullable_int": cudf.Series(values["nullable_int"], dtype="int64"),
    }


def _frames(cudf, pd):
    keys = ["k1", "k2"]
    left = cudf.DataFrame({"k1": [10, 20, 30, 40], "k2": [1, 2, 3, 4]})
    left_payloads = _payloads(
        cudf,
        pd,
        {
            "category": ["a", "b", "a", None],
            "decimal": ["1.20", "2.30", None, "4.50"],
            "timestamp": ["2026-01-01", None, "2026-01-03", "2026-01-04"],
            "list_value": [["a"], None, ["b", "c"], []],
            "struct_value": [{"x": 1, "y": "a"}, None, {"x": 3, "y": "c"}, {"x": 4, "y": "d"}],
            "nullable_int": [10, None, 30, 40],
        },
    )
    for name, series in left_payloads.items():
        left = left.assign(**{f"left_{name}": series})
    left.index = cudf.Index([101, 205, 999, 1001])

    optional = cudf.DataFrame({"k1": [10, 30, 30], "k2": [1, 3, 3]})
    right_payloads = _payloads(
        cudf,
        pd,
        {
            "category": ["a", "b", None],
            "decimal": ["1.20", "3.40", None],
            "timestamp": ["2026-02-01", None, "2026-02-03"],
            "list_value": [["x", "y"], None, ["z"]],
            "struct_value": [{"x": 11, "y": "x"}, None, {"x": 33, "y": "z"}],
            "nullable_int": [11, None, 33],
        },
    )
    for name, series in right_payloads.items():
        optional = optional.assign(**{f"right_{name}": series})
    optional.index = cudf.Index([77, 88, 99])
    return keys, left, optional, left_payloads, right_payloads


def test_optional_take_gather_preserves_metadata_unmatched_rows_and_order():
    cudf = pytest.importorskip("cudf")
    cupy = pytest.importorskip("cupy")

    from graphistry.compute.gfql_unified import _gfql_cudf_optional_match_gather

    keys, left, optional, left_payloads, right_payloads = _frames(cudf, pd)
    left_ord = left.assign(
        __left_order=cudf.Series(cupy.arange(len(left), dtype=cupy.int32), index=left.index)
    )
    right_ord = optional.assign(
        __right_order=cudf.Series(
            cupy.arange(len(optional), dtype=cupy.int32), index=optional.index
        )
    )
    expected = left_ord.merge(right_ord, on=keys, how="left", sort=False)
    expected = expected.sort_values(
        ["__left_order", "__right_order"], na_position="last"
    )
    expected = expected.drop(columns=["__left_order", "__right_order"]).reset_index(drop=True)

    actual = _gfql_cudf_optional_match_gather(left, optional, optional.columns, keys)

    assert actual.index.to_pandas().tolist() == list(range(len(actual)))
    # Compare rows and values against the hand-ordered join fixture, but keep
    # dtype assertions tied to each input payload: cuDF merge dtype is
    # version-dependent for unmatched integer columns.
    pd.testing.assert_frame_equal(actual.to_pandas(), expected.to_pandas(), check_dtype=False)
    assert len(actual) == 5
    assert actual["right_nullable_int"].isna().sum() == expected["right_nullable_int"].isna().sum()
    assert actual["right_nullable_int"].isna().sum() >= 2
    for name, payload in left_payloads.items():
        column = f"left_{name}"
        assert actual[column].dtype == payload.dtype
        assert actual[column].isna().sum() == expected[column].isna().sum()
    for name, payload in right_payloads.items():
        column = f"right_{name}"
        assert actual[column].dtype == payload.dtype
        assert actual[column].isna().sum() == expected[column].isna().sum()


def test_optional_match_nullable_integer_dtype_is_a_source_dtype_contract():
    cudf = pytest.importorskip("cudf")
    pytest.importorskip("cupy")

    nodes = cudf.DataFrame({"id": [0, 1, 2], "payload": cudf.Series([11, 12, 13], dtype="int64")})
    edges = cudf.DataFrame({"s": [0], "d": [1]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")

    result = graph.gfql(
        "MATCH (n) OPTIONAL MATCH (n)-[e]->(m) "
        "RETURN n.id AS id, m.payload AS payload",
        engine="cudf",
    )._nodes

    assert str(result["payload"].dtype) == str(nodes["payload"].dtype) == "int64"
    assert result["payload"].isna().sum() == 2
    assert result["id"].to_pandas().tolist() == [0, 1, 2]
    assert result["payload"].fillna(-1).to_pandas().tolist() == [12, -1, -1]


def test_exists_and_not_exists_masks_keep_payload_metadata_and_input_index():
    cudf = pytest.importorskip("cudf")
    cupy = pytest.importorskip("cupy")

    from graphistry.compute.gfql.row.pipeline import (
        _gfql_anti_semi_rows,
        _gfql_semi_apply_rows,
    )

    keys, left, optional, left_payloads, _ = _frames(cudf, pd)
    positions = cupy.arange(len(left), dtype=cupy.int64)
    right_keys = optional[keys].drop_duplicates().assign(__matched=True)

    semi = _gfql_semi_apply_rows(
        left, right_keys, keys, "__matched", "matched", positions=positions
    )
    anti = _gfql_anti_semi_rows(
        left, right_keys, keys, "__matched", positions=positions
    )

    assert cudf.Series(semi["matched"]).to_pandas().tolist() == [True, False, True, False]
    assert semi.index.to_pandas().tolist() == [101, 205, 999, 1001]
    assert anti.index.to_pandas().tolist() == [205, 1001]
    for name in left_payloads:
        column = f"left_{name}"
        assert semi[column].dtype == left[column].dtype
        assert anti[column].dtype == left[column].dtype
