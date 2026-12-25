"""Cross-engine regression suite for #3029: mixed-type and mismatched-dictionary categoricals
across Polars (CPU), lazy Parquet (pl.scan_parquet), cuDF, and Polars-GPU (cudf_polars).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Union
import warnings

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import graphistry
from graphistry.Engine import (
    Engine,
    _mixed_type_object_columns,
    _pl_concat,
    _unify_arrow_table_dictionaries,
    df_to_engine,
)
from graphistry.arrow_uploader import ArrowUploader as RealArrowUploader
from graphistry.exceptions import ArrowConversionError
from graphistry.tests.gpu_lanes import CUDF_LANE, POLARS_GPU_LANE

ALL_ENGINES = ["pandas", "polars", "cudf", "polars-gpu"]


def _require_engine_runtime(engine: str) -> None:
    if engine in ("polars", "polars-gpu"):
        pytest.importorskip("polars")
    if engine == "cudf":
        pytest.importorskip("cudf", reason="cudf engine lane requires a GPU box")
        if not CUDF_LANE:
            pytest.skip("cuDF lane off: set TEST_CUDF=1")
    if engine == "polars-gpu":
        pytest.importorskip("cudf", reason="polars-gpu lane requires cudf")
        pytest.importorskip("cudf_polars", reason="polars-gpu lane requires cudf_polars")
        if not POLARS_GPU_LANE:
            pytest.skip("polars-gpu lane off: set TEST_POLARS_GPU=1")


def _write_mixed_dict_parquet_pair(tmp_path: Path) -> List[Path]:
    """Write two Parquet partitions where `cat` mixes int64 and string dictionaries
    while `ok` stays a homogeneous string dictionary across both files."""
    p0 = tmp_path / "part0.parquet"
    p1 = tmp_path / "part1.parquet"
    t0 = pa.table(
        {
            "src": [0],
            "dst": [1],
            "cat": pa.DictionaryArray.from_arrays(pa.array([0], pa.int32()), pa.array([1], pa.int64())),
            "ok": pa.DictionaryArray.from_arrays(pa.array([0], pa.int32()), pa.array(["a"], pa.string())),
        }
    )
    t1 = pa.table(
        {
            "src": [1],
            "dst": [0],
            "cat": pa.DictionaryArray.from_arrays(pa.array([0], pa.int32()), pa.array(["x"], pa.string())),
            "ok": pa.DictionaryArray.from_arrays(pa.array([0], pa.int32()), pa.array(["b"], pa.string())),
        }
    )
    pq.write_table(t0, p0)
    pq.write_table(t1, p1)
    return [p0, p1]


def _write_mismatched_enum_parquet_pair(tmp_path: Path) -> List[Path]:
    pl = pytest.importorskip("polars")
    p0 = tmp_path / "enum0.parquet"
    p1 = tmp_path / "enum1.parquet"
    pl.DataFrame(
        {
            "src": [0],
            "dst": [1],
            "cat": pl.Series("cat", ["alpha"], dtype=pl.Enum(["alpha"])),
            "ok": pl.Series("ok", ["k1"], dtype=pl.Categorical),
        }
    ).write_parquet(p0)
    pl.DataFrame(
        {
            "src": [1],
            "dst": [0],
            "cat": pl.Series("cat", ["beta"], dtype=pl.Enum(["beta"])),
            "ok": pl.Series("ok", ["k2"], dtype=pl.Categorical),
        }
    ).write_parquet(p1)
    return [p0, p1]


def test_mixed_type_object_columns_detects_mixed_categorical_only() -> None:
    pdf = pd.DataFrame(
        {
            "src": [0, 1, 2],
            "mixed_cat": pd.Categorical([1, "x", None]),
            "ok_cat": pd.Categorical(["a", "b", "a"]),
            "ok_int_cat": pd.Categorical([10, 20, 10]),
        }
    )
    assert _mixed_type_object_columns(pdf) == ["mixed_cat"]


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_df_to_engine_mixed_categorical_strict_and_autofix(engine: str) -> None:
    _require_engine_runtime(engine)
    pdf = pd.DataFrame(
        {
            "src": [0, 1, 2],
            "dst": [1, 2, 0],
            "mixed_cat": pd.Categorical([1, "x", None]),
            "ok_cat": pd.Categorical(["a", "b", "a"]),
        }
    )
    target = Engine(engine)
    if target == Engine.PANDAS:
        arr_err_cls = ArrowConversionError
        with pytest.raises(arr_err_cls, match="mixed_cat"):
            graphistry.bind().to_arrow(pdf, validate="strict")
        with pytest.warns(RuntimeWarning, match="mixed_cat"):
            arr = graphistry.bind().to_arrow(pdf, validate="autofix")
        assert arr is not None
        assert arr.column("mixed_cat").to_pylist() == ["1", "x", None]
        assert pa.types.is_dictionary(arr.schema.field("ok_cat").type)
        return

    expected_strict_exc = ArrowConversionError if target == Engine.CUDF else NotImplementedError
    with pytest.raises(expected_strict_exc, match="mixed_cat"):
        df_to_engine(pdf, target, validate="strict")

    with pytest.warns(RuntimeWarning, match="mixed_cat"):
        coerced = df_to_engine(pdf, target, validate="autofix")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        quiet = df_to_engine(pdf, target, validate=False)
    assert len(quiet) == 3

    arr = graphistry.bind().to_arrow(coerced, validate="strict")
    assert arr is not None
    assert arr.column("mixed_cat").to_pylist() == ["1", "x", None]
    assert pa.types.is_dictionary(arr.schema.field("ok_cat").type)


def test_polars_eager_mixed_object_and_categorical_to_arrow() -> None:
    pl = pytest.importorskip("polars")
    df = pl.DataFrame(
        {
            "src": [0, 1, 2],
            "dst": [1, 2, 0],
            "mixed_obj": pl.Series("mixed_obj", [1, "x", None], dtype=pl.Object),
            "ok_cat": pl.Series("ok_cat", ["a", "b", "a"], dtype=pl.Categorical),
        }
    )
    plotter = graphistry.bind()
    with pytest.raises(ArrowConversionError, match="mixed_obj"):
        plotter.to_arrow(df, validate="strict")

    with pytest.warns(RuntimeWarning, match="mixed_obj"):
        arr = plotter.to_arrow(df, validate="autofix")
    assert arr is not None
    assert arr.column("mixed_obj").to_pylist() == ["1", "x", None]
    assert pa.types.is_dictionary(arr.schema.field("ok_cat").type)


@pytest.mark.parametrize("kind", ["mixed_dict_types", "mismatched_enums"])
def test_lazy_scan_parquet_mixed_and_mismatched_dictionaries_to_arrow(
    tmp_path: Path, kind: str
) -> None:
    pl = pytest.importorskip("polars")
    paths = (
        _write_mixed_dict_parquet_pair(tmp_path)
        if kind == "mixed_dict_types"
        else _write_mismatched_enum_parquet_pair(tmp_path)
    )
    lf = pl.scan_parquet(paths)
    plotter = graphistry.bind()

    with pytest.raises(ArrowConversionError, match="cat"):
        plotter.to_arrow(lf, validate="strict")

    with pytest.warns(RuntimeWarning, match="cat"):
        arr = plotter.to_arrow(lf, validate="autofix")
    assert arr is not None
    expected_cat = ["1", "x"] if kind == "mixed_dict_types" else ["alpha", "beta"]
    assert arr.column("cat").to_pylist() == expected_cat
    assert pa.types.is_dictionary(arr.schema.field("ok").type)

    # IPC file serialization used by upload() must succeed with unified dictionaries
    buf = RealArrowUploader().arrow_to_buffer(arr)
    assert len(buf) > 0


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_df_to_engine_lazy_scan_parquet_mixed_dictionaries(tmp_path: Path, engine: str) -> None:
    _require_engine_runtime(engine)
    pl = pytest.importorskip("polars")
    paths = _write_mixed_dict_parquet_pair(tmp_path)
    target = Engine(engine)
    expected_exc = ArrowConversionError if target == Engine.CUDF else NotImplementedError

    with pytest.raises(expected_exc, match="cat"):
        df_to_engine(pl.scan_parquet(paths), target, validate="strict")

    with pytest.warns(RuntimeWarning, match="cat"):
        out = df_to_engine(pl.scan_parquet(paths), target, validate="autofix")

    arr = graphistry.bind().to_arrow(out, validate="strict")
    assert arr is not None
    assert arr.column("cat").to_pylist() == ["1", "x"]
    assert pa.types.is_dictionary(arr.schema.field("ok").type)


def test_lazy_scan_parquet_three_plus_files_glob_and_chained_ops(tmp_path: Path) -> None:
    """Ensure >=3 Parquet files, glob expansion, and chained filter/rename/head operators
    are preserved when rewriting mixed-dictionary scans."""
    pl = pytest.importorskip("polars")
    for idx, vals in enumerate([["a", "b"], [10, 20], ["x", "y"]]):
        part_path = tmp_path / f"part_{idx}.parquet"
        cat_dt = pl.Categorical if isinstance(vals[0], str) else pl.Int64
        pl.DataFrame(
            {
                "src": [idx * 2, idx * 2 + 1],
                "dst": [idx * 2 + 1, idx * 2],
                "cat": pl.Series("cat", vals).cast(cat_dt),
                "ok": pl.Series("ok", [f"k{idx}_0", f"k{idx}_1"], dtype=pl.Categorical),
            }
        ).write_parquet(part_path)

    lf = (
        pl.scan_parquet(str(tmp_path / "part_*.parquet"))
        .filter(pl.col("src") >= 2)
        .rename({"cat": "label"})
        .head(3)
    )
    plotter = graphistry.bind()
    with pytest.raises(ArrowConversionError, match="cat"):
        plotter.to_arrow(lf, validate="strict")

    with pytest.warns(RuntimeWarning, match="cat"):
        arr = plotter.to_arrow(lf, validate="autofix")
    assert arr is not None
    assert arr.column("src").to_pylist() == [2, 3, 4]
    assert arr.column("label").to_pylist() == ["10", "20", "x"]
    assert pa.types.is_dictionary(arr.schema.field("ok").type)


def test_unrelated_lazyframe_errors_are_not_misclassified_as_mixed_columns() -> None:
    pl = pytest.importorskip("polars")
    bad_cast_lf = pl.LazyFrame({"x": ["not_an_int"]}).select(pl.col("x").cast(pl.Int64))
    with pytest.raises(pl.exceptions.InvalidOperationError):
        graphistry.bind().to_arrow(bad_cast_lf, validate="autofix")

    left = pl.LazyFrame({"k": [1]})
    right = pl.LazyFrame({"k": ["a"]})
    with pytest.raises(pl.exceptions.SchemaError):
        df_to_engine(left.join(right, on="k"), Engine.POLARS, validate="autofix")


def test_unify_arrow_table_dictionaries_widens_int8_index_overflow() -> None:
    c0 = pa.DictionaryArray.from_arrays(
        pa.array(list(range(100)), type=pa.int8()),
        pa.array([f"a_{i}" for i in range(100)], type=pa.string()),
    )
    c1 = pa.DictionaryArray.from_arrays(
        pa.array(list(range(100)), type=pa.int8()),
        pa.array([f"b_{i}" for i in range(100)], type=pa.string()),
    )
    tbl = pa.Table.from_arrays([pa.chunked_array([c0, c1])], names=["cat"])
    unified = _unify_arrow_table_dictionaries(tbl)
    assert unified.schema.field("cat").type.index_type == pa.int32()
    assert unified.column("cat").chunk(0).dictionary.equals(
        unified.column("cat").chunk(1).dictionary
    )
    assert len(unified.column("cat").to_pylist()) == 200
    buf = RealArrowUploader().arrow_to_buffer(unified)
    roundtrip = pa.ipc.open_file(buf).read_all()
    assert len(roundtrip.column("cat").to_pylist()) == 200


def test_multi_chunk_dictionary_parquet_and_arrow_ipc_upload_preserves_dictionary(
    tmp_path: Path,
) -> None:
    """Homogeneous categoricals across multiple Parquet files have distinct per-chunk dictionaries
    and must unify cleanly for Arrow IPC upload without losing dictionary encoding."""
    pl = pytest.importorskip("polars")
    p0 = tmp_path / "h0.parquet"
    p1 = tmp_path / "h1.parquet"
    pl.DataFrame({"src": [0], "dst": [1], "ok": pl.Series("ok", ["a"], dtype=pl.Categorical)}).write_parquet(p0)
    pl.DataFrame({"src": [1], "dst": [0], "ok": pl.Series("ok", ["b"], dtype=pl.Categorical)}).write_parquet(p1)

    arr = graphistry.bind().to_arrow(pl.scan_parquet([p0, p1]), validate="strict")
    assert arr is not None
    assert pa.types.is_dictionary(arr.schema.field("ok").type)
    assert arr.column("ok").to_pylist() == ["a", "b"]
    buf = RealArrowUploader().arrow_to_buffer(arr)
    roundtrip = pa.ipc.open_file(buf).read_all()
    assert pa.types.is_dictionary(roundtrip.schema.field("ok").type)
    assert roundtrip.column("ok").to_pylist() == ["a", "b"]


def test_pl_concat_mismatched_enums_and_categorical_supertype() -> None:
    pl = pytest.importorskip("polars")
    df_a = pl.DataFrame({"k": pl.Series("k", ["a"], dtype=pl.Enum(["a"]))})
    df_b = pl.DataFrame({"k": pl.Series("k", ["b"], dtype=pl.Enum(["b"]))})
    merged_enum = _pl_concat([df_a, df_b])
    assert merged_enum.schema["k"] == pl.Categorical
    assert merged_enum["k"].to_list() == ["a", "b"]

    df_cat = pl.DataFrame({"k": pl.Series("k", ["a"], dtype=pl.Categorical)})
    df_int = pl.DataFrame({"k": pl.Series("k", [1], dtype=pl.Int64)})
    merged_mixed = _pl_concat([df_cat, df_int])
    assert merged_mixed.schema["k"] == pl.String
    assert merged_mixed["k"].to_list() == ["a", "1"]

    df_list = pl.DataFrame({"k": [[1, 2]]})
    with pytest.raises(pl.exceptions.PolarsError):
        _pl_concat([df_cat, df_list])

    lf_merged = _pl_concat([df_a.lazy(), df_b.lazy()]).collect()
    assert lf_merged["k"].to_list() == ["a", "b"]


def test_cudf_style_category_dtype_detected_without_pandas_categorical_inheritance() -> None:
    """cuDF's CategoricalDtype prints as 'category' without inheriting pd.CategoricalDtype;
    PlotterBase._find_bad_arrow_columns and _coerce_mixed_type_columns must inspect it."""

    class _FakeCuDFCategoryDtype:
        def __str__(self) -> str:
            return "category"

    class _FakeCuDFColumnFrame:
        def __init__(self, fail: bool) -> None:
            self._fail = fail

        def to_arrow(self) -> pa.Table:
            if self._fail:
                raise pa.lib.ArrowTypeError("mixed categories on device")
            return pa.table({"ok": pa.DictionaryArray.from_arrays([0, 1], ["a", "b"])})

    class _FakeCuDFSeries:
        def __init__(self, dtype: Union[str, _FakeCuDFCategoryDtype]) -> None:
            self.dtype = dtype

    class _FakeCuDFDataFrame:
        columns = ["mixed_cat", "ok_cat"]

        def __init__(self, coerced: bool = False) -> None:
            self._coerced = coerced
            self.cast_arg: Optional[Dict[str, type]] = None

        def __getitem__(self, key: Union[str, List[str]]) -> Union[_FakeCuDFColumnFrame, _FakeCuDFSeries]:
            if isinstance(key, list):
                col = key[0]
                return _FakeCuDFColumnFrame(fail=(col == "mixed_cat" and not self._coerced))
            if key == "mixed_cat":
                return _FakeCuDFSeries("str" if self._coerced else _FakeCuDFCategoryDtype())
            return _FakeCuDFSeries(_FakeCuDFCategoryDtype())

        def astype(self, mapping: Dict[str, type]) -> "_FakeCuDFDataFrame":
            nxt = _FakeCuDFDataFrame(coerced=True)
            nxt.cast_arg = mapping
            return nxt

    plotter = graphistry.bind()
    fake_gdf = _FakeCuDFDataFrame()
    assert plotter._find_bad_arrow_columns(fake_gdf, is_cudf=True) == ["mixed_cat"]
    with pytest.warns(RuntimeWarning, match="mixed_cat"):
        fixed_gdf = plotter._coerce_mixed_type_columns(fake_gdf, is_cudf=True, emit_warning=True)
    assert fixed_gdf.cast_arg == {"mixed_cat": str}
