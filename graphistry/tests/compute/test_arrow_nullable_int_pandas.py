# -*- coding: utf-8 -*-
import pandas as pd
import pyarrow as pa
import pytest

import graphistry as g
from graphistry.Engine import Engine, df_to_engine


BOUNDARY_SIGNED = [
    -(2**63),
    -(2**53 + 1),
    -(2**53),
    -1,
    0,
    1,
    2**53,
    2**53 + 1,
    2**63 - 1,
]

BOUNDARY_UNSIGNED = [
    0,
    1,
    2**53,
    2**53 + 1,
    2**63,
    2**63 + 1,
    2**64 - 1,
]


def _assert_exact_nullable_ints(series: pd.Series, expected: list) -> None:
    assert len(series) == len(expected)
    for idx, exp in enumerate(expected):
        val = series.iloc[idx]
        if exp is None:
            assert pd.isna(val), f"row {idx}: expected NA, got {val!r}"
        else:
            assert not pd.isna(val), f"row {idx}: expected {exp}, got NA"
            assert int(val) == exp, f"row {idx}: expected {exp}, got {int(val)}"


@pytest.mark.parametrize(
    "dtype,value",
    [
        (pa.int64(), 2**53 + 1),
        (pa.int64(), -(2**53 + 1)),
        (pa.int64(), 2**63 - 1),
        (pa.int64(), -(2**63)),
        (pa.uint64(), 2**53 + 1),
        (pa.uint64(), 2**63 + 1),
        (pa.uint64(), 2**64 - 1),
    ],
)
def test_gfql_pandas_preserves_nullable_arrow_int64_uint64(dtype: pa.DataType, value: int) -> None:
    nodes = pa.table({"id": [1, 2], "v": pa.array([value, None], type=dtype)})
    edges = pa.table({"s": [1], "d": [2]})
    result = g.nodes(nodes, "id").edges(edges, "s", "d").gfql([g.n()], engine="pandas")
    assert result._nodes is not None
    _assert_exact_nullable_ints(result._nodes["v"], [value, None])


def test_df_to_engine_pandas_nullable_boundary_signed_and_unsigned() -> None:
    signed_expected = [BOUNDARY_SIGNED[0], None, *BOUNDARY_SIGNED[1:], None]
    unsigned_expected = [None, *BOUNDARY_UNSIGNED, None, 0, 1]
    table = pa.table(
        {
            "s64": pa.array(signed_expected, type=pa.int64()),
            "u64": pa.array(unsigned_expected, type=pa.uint64()),
        }
    )
    out = df_to_engine(table, Engine.PANDAS)
    assert isinstance(out, pd.DataFrame)
    _assert_exact_nullable_ints(out["s64"], signed_expected)
    _assert_exact_nullable_ints(out["u64"], unsigned_expected)
    assert out["s64"].dtype == pd.Int64Dtype()
    assert out["u64"].dtype == pd.UInt64Dtype()


def test_df_to_engine_pandas_null_free_preserves_numpy_dtypes() -> None:
    table = pa.table(
        {
            "s64": pa.array(BOUNDARY_SIGNED[:3], type=pa.int64()),
            "u64": pa.array(BOUNDARY_UNSIGNED[:3], type=pa.uint64()),
        }
    )
    out = df_to_engine(table, Engine.PANDAS)
    assert out["s64"].dtype == "int64"
    assert out["u64"].dtype == "uint64"
    _assert_exact_nullable_ints(out["s64"], BOUNDARY_SIGNED[:3])
    _assert_exact_nullable_ints(out["u64"], BOUNDARY_UNSIGNED[:3])


def test_df_to_engine_pandas_empty_and_all_null() -> None:
    empty = pa.table(
        {
            "s64": pa.array([], type=pa.int64()),
            "u64": pa.array([], type=pa.uint64()),
        }
    )
    out_empty = df_to_engine(empty, Engine.PANDAS)
    assert len(out_empty) == 0

    all_null = pa.table(
        {
            "s64": pa.array([None, None], type=pa.int64()),
            "u64": pa.array([None, None], type=pa.uint64()),
        }
    )
    out_null = df_to_engine(all_null, Engine.PANDAS)
    assert out_null["s64"].isna().all()
    assert out_null["u64"].isna().all()


def test_df_to_engine_pandas_ordinary_columns_and_arrow_metadata() -> None:
    base = pd.DataFrame(
        {
            "small_i64": [1.0, float("nan"), float(2**53)],
            "i32": [10, 20, 30],
            "text": ["a", "b", "c"],
            "flag": [True, False, True],
        },
        index=pd.Index(["r0", "r1", "r2"], name="row_id"),
    )
    base["i32"] = base["i32"].astype("int32")
    table = pa.Table.from_pandas(base)
    table = table.append_column(
        "big_u64", pa.array([2**63 + 1, None, 2**64 - 1], type=pa.uint64())
    )
    out = df_to_engine(table, Engine.PANDAS)
    assert list(out.index) == ["r0", "r1", "r2"]
    assert out.index.name == "row_id"
    assert out["i32"].tolist() == [10, 20, 30]
    assert out["text"].tolist() == ["a", "b", "c"]
    assert out["flag"].tolist() == [True, False, True]
    _assert_exact_nullable_ints(out["big_u64"], [2**63 + 1, None, 2**64 - 1])


def test_df_to_engine_pandas_chunked_arrow_column() -> None:
    chunked = pa.chunked_array(
        [
            pa.array([2**53 + 1, None], type=pa.int64()),
            pa.array([-(2**53 + 1), 42], type=pa.int64()),
        ]
    )
    table = pa.table({"v": chunked})
    out = df_to_engine(table, Engine.PANDAS)
    _assert_exact_nullable_ints(out["v"], [2**53 + 1, None, -(2**53 + 1), 42])


WIDE = 2**53 + 1


@pytest.mark.parametrize("names", [["v", "v"], ["v", "v", "w"], ["w", "v", "v"], ["self", "w"], ["w", "self"]])
@pytest.mark.parametrize("dtype", [pa.int64(), pa.uint64()])
def test_df_to_engine_pandas_repeated_and_keyword_like_labels_keep_every_column(names: list, dtype: pa.DataType) -> None:
    columns = [pa.array([WIDE + position, None, position], type=dtype) for position in range(len(names))]
    table = pa.Table.from_arrays(columns, names=names)

    out = df_to_engine(table, Engine.PANDAS)

    assert list(out.columns) == names
    for position in range(len(names)):
        _assert_exact_nullable_ints(out.iloc[:, position], [WIDE + position, None, position])


def test_df_to_engine_pandas_repairs_only_the_wide_column_among_repeated_labels() -> None:
    table = pa.Table.from_arrays(
        [pa.array([1, None, 3], type=pa.int64()), pa.array([WIDE, None, 5], type=pa.int64())],
        names=["v", "v"],
    )

    out = df_to_engine(table, Engine.PANDAS)

    assert list(out.columns) == ["v", "v"]
    assert str(out.dtypes.iloc[0]) == str(table.slice(0, 3).select([0]).to_pandas().dtypes.iloc[0])
    assert [None if pd.isna(value) else int(value) for value in out.iloc[:, 0]] == [1, None, 3]
    _assert_exact_nullable_ints(out.iloc[:, 1], [WIDE, None, 5])


@pytest.mark.parametrize("index_position", [0, 1, 2])
def test_df_to_engine_pandas_wide_column_beside_a_stored_index(index_position: int) -> None:
    table = pa.Table.from_pandas(pd.DataFrame({"k": [10, 25, 30]}).set_index("k"))  # uneven steps keep k as a field
    data = {
        "v": pa.array([WIDE, None, 7], type=pa.int64()),
        "w": pa.array([2**64 - 1, 2, None], type=pa.uint64()),
    }
    for name, values in data.items():
        table = table.append_column(name, values)
    order = ["v", "w"]
    order.insert(index_position, "k")
    table = table.select(order)
    assert table.column_names.index("k") == index_position

    out = df_to_engine(table, Engine.PANDAS)

    assert out.index.tolist() == [10, 25, 30]
    assert list(out.columns) == ["v", "w"]
    _assert_exact_nullable_ints(out["v"], [WIDE, None, 7])
    _assert_exact_nullable_ints(out["w"], [2**64 - 1, 2, None])


def test_df_to_engine_pandas_partial_null_column_inside_the_exact_float_range_is_left_alone() -> None:
    table = pa.table({"small": pa.array([2**53, None, -(2**53)], type=pa.int64()), "wide": pa.array([WIDE, None, 1], type=pa.int64())})

    out = df_to_engine(table, Engine.PANDAS)

    assert str(out["small"].dtype) == str(table.select(["small"]).to_pandas()["small"].dtype)
    assert [None if pd.isna(value) else int(value) for value in out["small"]] == [2**53, None, -(2**53)]
    _assert_exact_nullable_ints(out["wide"], [WIDE, None, 1])
