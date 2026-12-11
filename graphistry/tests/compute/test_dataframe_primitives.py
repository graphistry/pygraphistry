"""
Tests for DataFrame type coercion primitives (safe_concat, safe_merge).

These tests demonstrate the problem: raw pandas/cuDF operations fail when
mixing DataFrame types. The primitives should handle type conversion automatically.
"""

from graphistry.tests.gpu_lanes import CUDF_LANE, POLARS_GPU_LANE
import unittest
import warnings
import pandas as pd
import pytest
from collections import Counter
from typing import Dict, List, Optional, Tuple, Union

_CUDF = pytest.mark.skipif(not (CUDF_LANE), reason="cudf tests need TEST_CUDF=1")


class TestMixedTypeFailures(unittest.TestCase):
    """
    Demonstrate that raw operations fail with mixed pandas/cuDF types.
    These tests should PASS (expect failure) before primitives exist.
    """

    def test_mixed_concat_fails_with_pandas_and_cudf(self):
        """
        Raw pd.concat fails when given mixed pandas/cuDF DataFrames.

        This is the core problem we're solving with safe_concat().
        """
        pandas_df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})

        try:
            import cudf

            cudf_df = cudf.DataFrame({"a": [5, 6], "b": [7, 8]})

            # This should raise TypeError or ValueError
            with pytest.raises((TypeError, ValueError, AttributeError)):
                pd.concat([pandas_df, cudf_df])

        except ImportError:
            # cuDF not available - skip this test
            pytest.skip("cuDF not available")

    def test_mixed_merge_fails_with_pandas_and_cudf(self):
        """
        Raw DataFrame.merge fails when left is pandas and right is cuDF.

        This is the core problem we're solving with safe_merge().
        """
        pandas_df = pd.DataFrame({"id": [1, 2, 3], "val": ["a", "b", "c"]})

        try:
            import cudf

            cudf_df = cudf.DataFrame({"id": [2, 3, 4], "score": [10, 20, 30]})

            # This should raise TypeError or ValueError
            with pytest.raises((TypeError, ValueError, AttributeError)):
                pandas_df.merge(cudf_df, on="id")

        except ImportError:
            # cuDF not available - skip this test
            pytest.skip("cuDF not available")


class TestSafeConcatPandas(unittest.TestCase):
    """
    Test safe_concat with pandas-only DataFrames (should work without cuDF).
    """

    def test_safe_concat_pandas_basic(self):
        """Basic concat of two pandas DataFrames."""
        from graphistry.Engine import safe_concat
        from graphistry.Engine import EngineAbstract

        df1 = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        df2 = pd.DataFrame({"a": [5, 6], "b": [7, 8]})

        result = safe_concat([df1, df2], engine=EngineAbstract.PANDAS)

        assert isinstance(result, pd.DataFrame)
        assert len(result) == 4
        assert list(result.columns) == ["a", "b"]

    def test_safe_concat_pandas_with_ignore_index(self):
        """Concat with ignore_index=True."""
        from graphistry.Engine import safe_concat
        from graphistry.Engine import EngineAbstract

        df1 = pd.DataFrame({"a": [1, 2]})
        df2 = pd.DataFrame({"a": [3, 4]})

        result = safe_concat([df1, df2], engine=EngineAbstract.PANDAS, ignore_index=True)

        assert isinstance(result, pd.DataFrame)
        assert len(result) == 4
        assert list(result.index) == [0, 1, 2, 3]

    def test_safe_concat_empty_list(self):
        """Concat of empty list should return empty DataFrame."""
        from graphistry.Engine import safe_concat
        from graphistry.Engine import EngineAbstract

        result = safe_concat([], engine=EngineAbstract.PANDAS)

        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0


class TestSafeMergePandas(unittest.TestCase):
    """
    Test safe_merge with pandas-only DataFrames (should work without cuDF).
    """

    def test_safe_merge_pandas_basic(self):
        """Basic merge of two pandas DataFrames."""
        from graphistry.Engine import safe_merge
        from graphistry.Engine import EngineAbstract

        left = pd.DataFrame({"id": [1, 2, 3], "val": ["a", "b", "c"]})
        right = pd.DataFrame({"id": [2, 3, 4], "score": [10, 20, 30]})

        result = safe_merge(left, right, on="id", engine=EngineAbstract.PANDAS)

        assert isinstance(result, pd.DataFrame)
        assert len(result) == 2  # inner join
        assert list(result.columns) == ["id", "val", "score"]

    def test_safe_merge_pandas_left_join(self):
        """Left merge of two pandas DataFrames."""
        from graphistry.Engine import safe_merge
        from graphistry.Engine import EngineAbstract

        left = pd.DataFrame({"id": [1, 2, 3], "val": ["a", "b", "c"]})
        right = pd.DataFrame({"id": [2, 3, 4], "score": [10, 20, 30]})

        result = safe_merge(left, right, on="id", how="left", engine=EngineAbstract.PANDAS)

        assert isinstance(result, pd.DataFrame)
        assert len(result) == 3  # all left rows
        assert pd.isna(result.loc[result["id"] == 1, "score"].iloc[0])

    def test_safe_merge_pandas_different_columns(self):
        """Merge using left_on and right_on."""
        from graphistry.Engine import safe_merge
        from graphistry.Engine import EngineAbstract

        left = pd.DataFrame({"left_id": [1, 2, 3], "val": ["a", "b", "c"]})
        right = pd.DataFrame({"right_id": [2, 3, 4], "score": [10, 20, 30]})

        result = safe_merge(left, right, left_on="left_id", right_on="right_id", engine=EngineAbstract.PANDAS)

        assert isinstance(result, pd.DataFrame)
        assert len(result) == 2


class TestSafeMergeNoMutation(unittest.TestCase):
    """#892: safe_merge must not mutate the caller's right DataFrame."""

    def test_right_not_mutated_same_dtype(self):
        """safe_merge does not mutate right DataFrame when dtypes already match."""
        from graphistry.Engine import safe_merge

        right = pd.DataFrame({"id": [1, 2], "val": [10, 20]})
        right_dtype_before = right["id"].dtype
        left = pd.DataFrame({"id": [1, 2], "x": ["a", "b"]})
        safe_merge(left, right, on="id")
        assert right["id"].dtype == right_dtype_before, "safe_merge mutated right DataFrame dtype"

    def test_right_not_mutated_on_dtype_mismatch(self):
        """safe_merge does not mutate right DataFrame even when dtype coercion is needed."""
        from graphistry.Engine import safe_merge

        left = pd.DataFrame({"id": pd.array([1, 2], dtype="int32"), "x": ["a", "b"]})
        right = pd.DataFrame({"id": pd.array([1, 2], dtype="int64"), "val": [10, 20]})
        right_dtype_before = right["id"].dtype
        right_id_values_before = right["id"].tolist()
        safe_merge(left, right, on="id")
        assert right["id"].dtype == right_dtype_before, "safe_merge mutated right DataFrame dtype"
        assert right["id"].tolist() == right_id_values_before, "safe_merge mutated right DataFrame values"

    @_CUDF
    def test_cudf_right_not_mutated_same_dtype(self):
        """cuDF: safe_merge does not mutate right DataFrame when dtypes already match (#892)."""
        import cudf
        from graphistry.Engine import safe_merge

        left = cudf.DataFrame({"id": [1, 2], "x": ["a", "b"]})
        right = cudf.DataFrame({"id": [1, 2], "val": [10, 20]})
        right_dtype_before = right["id"].dtype
        safe_merge(left, right, on="id")
        assert right["id"].dtype == right_dtype_before, "safe_merge mutated cuDF right DataFrame dtype"

    @_CUDF
    def test_cudf_right_not_mutated_on_dtype_mismatch(self):
        """cuDF: safe_merge does not mutate right DataFrame on dtype mismatch (#892 original bug)."""
        import cudf
        from graphistry.Engine import safe_merge

        # int32 left vs int64 right — the original trigger for the mutation bug
        left = cudf.DataFrame({"id": cudf.Series([1, 2], dtype="int32"), "x": ["a", "b"]})
        right = cudf.DataFrame({"id": cudf.Series([1, 2], dtype="int64"), "val": [10, 20]})
        right_dtype_before = right["id"].dtype
        right_id_values_before = right["id"].to_pandas().tolist()
        safe_merge(left, right, on="id")
        assert right["id"].dtype == right_dtype_before, "safe_merge mutated cuDF right DataFrame dtype"
        assert right["id"].to_pandas().tolist() == right_id_values_before, "safe_merge mutated cuDF right DataFrame values"

    @_CUDF
    def test_cudf_empty_right_not_mutated(self):
        """cuDF: safe_merge handles empty cuDF right DataFrame without mutation (#892 float64 inference case)."""
        import cudf
        from graphistry.Engine import safe_merge

        # Empty cuDF DataFrames infer float64 — the original dtype-mismatch trigger
        left = cudf.DataFrame({"id": cudf.Series([1, 2], dtype="int64"), "x": ["a", "b"]})
        right = cudf.DataFrame({"id": cudf.Series([], dtype="float64"), "val": cudf.Series([], dtype="float64")})
        right_dtype_before = right["id"].dtype
        result = safe_merge(left, right, on="id", how="left")
        assert right["id"].dtype == right_dtype_before, "safe_merge mutated empty cuDF right DataFrame dtype"
        assert len(result) == 2  # left join: all left rows preserved


def _safe_merge_case(shape: str, key_shape: str) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Union[str, List[str]]]]:
    if shape == "overlap":
        left_values, right_values = [1, 2], [2, 3]
    elif shape == "no-overlap":
        left_values, right_values = [1, 2], [3, 4]
    elif shape == "null-keys":
        left_values, right_values = [1, None, 2], [None, 2, 3]
    elif shape == "duplicate-keys":
        left_values, right_values = [1, 1, 2], [1, 2, 2]
    elif shape == "empty-left":
        left_values, right_values = [], [1, 2]
    else:
        left_values, right_values = [1, 2], []

    if key_shape == "on-single":
        left_keys, right_keys = ["k"], ["k"]
        how_keys = {"on": "k"}
    elif key_shape == "on-multi":
        left_keys, right_keys = ["k1", "k2"], ["k1", "k2"]
        how_keys = {"on": ["k1", "k2"]}
    elif key_shape == "on-mixed-multi":
        left_keys, right_keys = ["k", "a"], ["k", "b"]
        how_keys = {"left_on": ["k", "a"], "right_on": ["k", "b"]}
    elif key_shape == "on-swapped-multi":
        left_keys, right_keys = ["a", "b"], ["b", "a"]
        how_keys = {"left_on": ["a", "b"], "right_on": ["b", "a"]}
    elif key_shape == "left-right-right-a-nonkey":
        left_keys, right_keys = ["a"], ["b"]
        how_keys = {"left_on": "a", "right_on": "b"}
    elif key_shape == "left-right-same":
        left_keys, right_keys = ["k"], ["k"]
        how_keys = {"left_on": "k", "right_on": "k"}
    else:
        left_keys, right_keys = ["left_k"], ["right_k"]
        how_keys = {"left_on": "left_k", "right_on": "right_k"}

    def key_values(values: List[Optional[int]], index: int) -> List[Optional[int]]:
        if key_shape not in {"on-multi", "on-mixed-multi", "on-swapped-multi"}:
            return values
        return [value if index == 0 else value % 2 if value is not None else None for value in values]

    left_data: Dict[str, pd.Series] = {}
    right_data: Dict[str, pd.Series] = {}
    for index, name in enumerate(left_keys):
        values = key_values(left_values, index)
        left_data[name] = pd.Series(values, dtype="Int64")
    for index, name in enumerate(right_keys):
        values = key_values(right_values, index)
        right_data[name] = pd.Series(values, dtype="Int64")
    if key_shape == "left-right-right-a-nonkey":
        right_data["a"] = pd.Series([f"right-a{i}" for i in range(len(right_values))])
    left_data["shared"] = pd.Series([f"l{i}" for i in range(len(left_values))])
    left_data["left_only"] = pd.Series(list(range(len(left_values))))
    right_data["shared"] = pd.Series([f"r{i}" for i in range(len(right_values))])
    right_data["right_only"] = pd.Series(list(range(len(right_values))))
    return pd.DataFrame(left_data), pd.DataFrame(right_data), how_keys


def _canonical_rows(frame: pd.DataFrame) -> List[Tuple[object, ...]]:
    rows: List[Tuple[object, ...]] = []
    for row in frame.itertuples(index=False, name=None):
        rows.append(tuple("<NULL>" if pd.isna(value) else value for value in row))
    return rows


@pytest.mark.parametrize("how", ["inner", "left", "right", "outer"])
@pytest.mark.parametrize(
    "key_shape",
    [
        "on-single",
        "on-multi",
        "left-right-same",
        "left-right-different",
        "on-mixed-multi",
        "on-swapped-multi",
        "left-right-right-a-nonkey",
    ],
)
@pytest.mark.parametrize("shape", ["overlap", "no-overlap", "null-keys", "duplicate-keys", "empty-left", "empty-right"])
@pytest.mark.parametrize(
    "engine",
    ["polars", pytest.param("polars-gpu", marks=pytest.mark.skipif(not POLARS_GPU_LANE, reason="requires TEST_POLARS_GPU=1"))],
)
def test_safe_merge_polars_matches_pandas_boundaries(how, key_shape, shape, engine):
    pl = pytest.importorskip("polars")
    from graphistry.Engine import EngineAbstract, safe_merge

    left_pdf, right_pdf, how_keys = _safe_merge_case(shape, key_shape)
    expected = left_pdf.merge(right_pdf, how=how, sort=False, **how_keys)
    left, right = pl.from_pandas(left_pdf), pl.from_pandas(right_pdf)
    engine_arg = EngineAbstract.POLARS_GPU if engine == "polars-gpu" else EngineAbstract.POLARS
    if engine == "polars-gpu":
        left, right = left.lazy(), right.lazy()
    actual = safe_merge(left, right, how=how, engine=engine_arg, **how_keys)
    if engine == "polars-gpu":
        # df_to_engine collects LazyFrame inputs for the GPU target before safe_merge.
        assert isinstance(actual, pl.DataFrame)
    if isinstance(actual, pl.LazyFrame):
        actual = actual.collect()
    actual_pdf = actual.to_pandas()

    assert list(actual.columns) == list(expected.columns)
    assert len(actual_pdf) == len(expected)
    if how == "outer":
        assert Counter(_canonical_rows(actual_pdf)) == Counter(_canonical_rows(expected))
    else:
        assert _canonical_rows(actual_pdf) == _canonical_rows(expected)


def test_safe_merge_polars_lazy_inputs_preserve_laziness_without_schema_warning():
    pl = pytest.importorskip("polars")
    from graphistry.Engine import EngineAbstract, safe_merge

    left = pl.LazyFrame({"id": [1, 2], "left_value": ["a", "b"]})
    right = pl.LazyFrame({"id": [2, 3], "right_value": ["c", "d"]})

    with warnings.catch_warnings():
        warnings.simplefilter("error", pl.exceptions.PerformanceWarning)
        actual = safe_merge(left, right, on="id", how="left", engine=EngineAbstract.POLARS)

    assert isinstance(actual, pl.LazyFrame)
    assert actual.collect().rows() == [(1, "a", None), (2, "b", "c")]


@pytest.mark.parametrize("lazy_side", ["left", "right"])
def test_safe_merge_polars_mixed_lazy_eager_inputs_return_lazy_without_warning(lazy_side):
    pl = pytest.importorskip("polars")
    from graphistry.Engine import EngineAbstract, safe_merge

    left = pl.DataFrame({"id": [1, 2], "left_value": ["a", "b"]})
    right = pl.DataFrame({"id": [2, 3], "right_value": ["c", "d"]})
    if lazy_side == "left":
        left = left.lazy()
    else:
        right = right.lazy()

    with warnings.catch_warnings():
        warnings.simplefilter("error", pl.exceptions.PerformanceWarning)
        actual = safe_merge(left, right, on="id", how="left", engine=EngineAbstract.POLARS)

    assert isinstance(actual, pl.LazyFrame)
    assert actual.collect().rows() == [(1, "a", None), (2, "b", "c")]


@pytest.mark.parametrize("collision_side", ["left", "right"])
@pytest.mark.parametrize("how", ["outer", "right", "left"])
def test_safe_merge_mixed_name_keys_ignore_real_k_right_column(collision_side, how):
    pl = pytest.importorskip("polars")
    from graphistry.Engine import EngineAbstract, safe_merge

    left_pdf = pd.DataFrame(
        {"k": [1, 2], "a": [10, 20], "left_only": ["l1", "l2"]}
    )
    right_pdf = pd.DataFrame(
        {"k": [1, 3], "b": [10, 30], "right_only": ["r1", "r3"]}
    )
    if collision_side == "left":
        left_pdf["k_right"] = [111, 222]
    else:
        right_pdf["k_right"] = [333, 444]

    expected = left_pdf.merge(
        right_pdf,
        left_on=["k", "a"],
        right_on=["k", "b"],
        how=how,
        sort=False,
    )
    actual = safe_merge(
        pl.from_pandas(left_pdf),
        pl.from_pandas(right_pdf),
        left_on=["k", "a"],
        right_on=["k", "b"],
        how=how,
        engine=EngineAbstract.POLARS,
    )
    actual_pdf = actual.collect().to_pandas() if isinstance(actual, pl.LazyFrame) else actual.to_pandas()

    assert list(actual_pdf.columns) == list(expected.columns)
    assert len(actual_pdf) == len(expected)
    assert Counter(_canonical_rows(actual_pdf)) == Counter(_canonical_rows(expected))


def test_safe_merge_rejects_unknown_how_with_value_error():
    pl = pytest.importorskip("polars")
    from graphistry.Engine import EngineAbstract, safe_merge

    left = pl.DataFrame({"id": [1]})
    right = pl.DataFrame({"id": [1]})
    with pytest.raises(ValueError, match="how='sideways'"):
        safe_merge(left, right, on="id", how="sideways", engine=EngineAbstract.POLARS)


@pytest.mark.parametrize(
    "left_dtype,right_dtype,left_values,right_values,pandas_succeeds",
    [
        ("int64", "float64", [1, 2], [2.0, 3.0], True),
        ("int32", "int64", [1, 2], [2, 3], True),
        ("int64", "str", [1, 2], ["2", "3"], False),
    ],
)
def test_safe_merge_polars_key_dtype_mismatch_is_clear_and_pandas_behavior_is_pinned(
    left_dtype, right_dtype, left_values, right_values, pandas_succeeds
):
    pl = pytest.importorskip("polars")
    from graphistry.Engine import EngineAbstract, safe_merge

    left_pdf = pd.DataFrame({"id": pd.Series(left_values, dtype=left_dtype), "left": ["l0", "l1"]})
    right_pdf = pd.DataFrame({"id": pd.Series(right_values, dtype=right_dtype), "right": ["r0", "r1"]})
    if pandas_succeeds:
        pandas_result = left_pdf.merge(right_pdf, on="id", how="left")
        assert len(pandas_result) == 2
        pandas_behavior = "pandas merges the numeric key dtypes"
    else:
        with pytest.raises(ValueError) as pandas_error:
            left_pdf.merge(right_pdf, on="id", how="left")
        assert "int64" in str(pandas_error.value).lower()
        assert any(name in str(pandas_error.value).lower() for name in ("str", "object"))
        pandas_behavior = "pandas raises ValueError for int and string keys"

    left, right = pl.from_pandas(left_pdf), pl.from_pandas(right_pdf)
    try:
        actual = safe_merge(left, right, on="id", how="left", engine=EngineAbstract.POLARS)
        actual = actual.collect() if isinstance(actual, pl.LazyFrame) else actual
    except (ValueError, pl.exceptions.SchemaError) as exc:
        message = str(exc).lower()
        assert "id" in message
        dtype_names = {
            "int64": "i64",
            "int32": "i32",
            "float64": "f64",
            "str": "str",
        }
        assert dtype_names[left_dtype] in message
        assert dtype_names[right_dtype] in message
    else:
        assert pandas_succeeds, f"{pandas_behavior}; Polars unexpectedly merged the keys"
        assert _canonical_rows(actual.to_pandas()) == _canonical_rows(pandas_result)


@pytest.mark.parametrize(
    "how,expected",
    [
        ("inner", [(1, "l1", "r1")]),
        ("left", [(3, "l3", None), (1, "l1", "r1")]),
        ("right", [(2, None, "r2"), (1, "l1", "r1")]),
        ("outer", [(3, "l3", None), (1, "l1", "r1"), (2, None, "r2")]),
    ],
)
def test_safe_merge_polars_join_order_is_pinned(how, expected):
    pl = pytest.importorskip("polars")
    from graphistry.Engine import EngineAbstract, safe_merge

    left = pl.DataFrame({"k": [3, 1], "left": ["l3", "l1"]})
    right = pl.DataFrame({"k": [2, 1], "right": ["r2", "r1"]})
    actual = safe_merge(left, right, on="k", how=how, engine=EngineAbstract.POLARS)

    assert actual.rows() == expected
    pandas_result = left.to_pandas().merge(right.to_pandas(), on="k", how=how, sort=False)
    if how == "outer":
        assert _canonical_rows(pandas_result) == [
            (1, "l1", "r1"),
            (2, "<NULL>", "r2"),
            (3, "l3", "<NULL>"),
        ]
    else:
        expected_pandas_rows = [
            tuple("<NULL>" if value is None else value for value in row)
            for row in expected
        ]
        assert _canonical_rows(pandas_result) == expected_pandas_rows


@pytest.mark.parametrize(
    "how,pandas_error,polars_error",
    [
        ("cross", pd.errors.MergeError, ValueError),
        ("typo", ValueError, ValueError),
    ],
)
def test_safe_merge_polars_pins_unsupported_how_against_pandas(how, pandas_error, polars_error):
    pl = pytest.importorskip("polars")
    from graphistry.Engine import EngineAbstract, safe_merge

    left_pdf = pd.DataFrame({"k": [1]})
    right_pdf = pd.DataFrame({"k": [1]})
    with pytest.raises(pandas_error):
        safe_merge(left_pdf, right_pdf, on="k", how=how, engine=EngineAbstract.PANDAS)

    with pytest.raises(polars_error):
        safe_merge(
            pl.from_pandas(left_pdf),
            pl.from_pandas(right_pdf),
            on="k",
            how=how,
            engine=EngineAbstract.POLARS,
        )


@pytest.mark.parametrize(
    "engine",
    ["polars", pytest.param("polars-gpu", marks=pytest.mark.skipif(not POLARS_GPU_LANE, reason="requires TEST_POLARS_GPU=1"))],
)
@pytest.mark.parametrize("invalid", ["missing-on", "partial-left-right", "mixed-on-and-left-right"])
def test_safe_merge_polars_invalid_key_specs_raise(engine, invalid):
    pl = pytest.importorskip("polars")
    from graphistry.Engine import EngineAbstract, safe_merge

    left, right = pl.DataFrame({"k": [1]}), pl.DataFrame({"k": [1]})
    if engine == "polars-gpu":
        left, right = left.lazy(), right.lazy()
    kwargs = {
        "missing-on": {},
        "partial-left-right": {"left_on": "k"},
        "mixed-on-and-left-right": {"on": "k", "left_on": "k", "right_on": "k"},
    }[invalid]
    engine_arg = EngineAbstract.POLARS_GPU if engine == "polars-gpu" else EngineAbstract.POLARS
    with pytest.raises(ValueError):
        safe_merge(left, right, engine=engine_arg, **kwargs)
