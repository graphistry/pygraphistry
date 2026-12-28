"""Cross-engine regression suite for #3029: mixed-type and mismatched-dictionary categoricals
across Polars (CPU), lazy Parquet (pl.scan_parquet), cuDF, and Polars-GPU (cudf_polars).
"""
from __future__ import annotations

from pathlib import Path
import sys
import types
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple, Union
import warnings

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import graphistry
from graphistry.Engine import (
    Engine,
    _coerce_polars_object_columns_for_engine,
    _cudf_from_pandas_best_effort,
    _find_mismatched_parquet_columns,
    _mixed_type_object_columns,
    _parquet_paths_from_scan_dict,
    _pl_concat,
    _rewrite_parquet_scans_in_lazyframe,
    _unify_arrow_table_dictionaries,
    df_to_engine,
)
from graphistry.arrow_uploader import ArrowUploader as RealArrowUploader
from graphistry.exceptions import ArrowConversionError
from graphistry.tests.gpu_lanes import CUDF_LANE, POLARS_GPU_LANE

if TYPE_CHECKING:
    import polars as pl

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
    expected_cat = ["1", "x"] if kind == "mixed_dict_types" else ["alpha", "beta"]

    if (
        kind == "mismatched_enums"
        and pl.scan_parquet(paths[0]).collect_schema()["cat"]
        == pl.scan_parquet(paths[1]).collect_schema()["cat"]
    ):
        arr = plotter.to_arrow(lf, validate="strict")
        assert arr is not None
        assert arr.column("cat").to_pylist() == expected_cat
        assert len(RealArrowUploader().arrow_to_buffer(arr)) > 0
        return

    with pytest.raises(ArrowConversionError, match="cat"):
        plotter.to_arrow(lf, validate="strict")

    with pytest.warns(RuntimeWarning, match="cat"):
        arr = plotter.to_arrow(lf, validate="autofix")
    assert arr is not None
    assert arr.column("cat").to_pylist() == expected_cat
    assert pa.types.is_dictionary(arr.schema.field("ok").type)

    # IPC file serialization used by upload() must succeed with unified dictionaries
    buf = RealArrowUploader().arrow_to_buffer(arr)
    assert len(buf) > 0


def _write_lazy_pair(tmp_path: Path, kind: str) -> Tuple[List[Path], List[str]]:
    """Partitions whose `cat` disagrees by ``kind``, with the values autofix should produce."""
    pl = pytest.importorskip("polars")
    if kind == "mixed_dict_types":
        return _write_mixed_dict_parquet_pair(tmp_path), ["1", "x"]
    paths = _write_mismatched_enum_parquet_pair(tmp_path)
    if pl.scan_parquet(paths[0]).collect_schema()["cat"] == pl.scan_parquet(paths[1]).collect_schema()["cat"]:
        pytest.skip("this Polars release does not store Enum categories in Parquet")
    return paths, ["alpha", "beta"]


@pytest.mark.parametrize("kind", ["mixed_dict_types", "mismatched_enums"])
@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_df_to_engine_lazy_scan_parquet_mixed_dictionaries(tmp_path: Path, engine: str, kind: str) -> None:
    _require_engine_runtime(engine)
    pl = pytest.importorskip("polars")
    paths, expected_cat = _write_lazy_pair(tmp_path, kind)
    target = Engine(engine)
    expected_exc = ArrowConversionError if target == Engine.CUDF else NotImplementedError

    with pytest.raises(expected_exc, match="cat"):
        df_to_engine(pl.scan_parquet(paths), target, validate="strict")

    with pytest.warns(RuntimeWarning, match="cat"):
        out = df_to_engine(pl.scan_parquet(paths), target, validate="autofix")

    arr = graphistry.bind().to_arrow(out, validate="strict")
    assert arr is not None
    assert arr.column("cat").to_pylist() == expected_cat
    assert pa.types.is_dictionary(arr.schema.field("ok").type)


def _read_parquet_like_cudf(path: str) -> "pl.DataFrame":
    """Read dictionary columns as plain values, as libcudf's Parquet reader does."""
    import polars as pl

    tbl = pq.read_table(path)
    cols = {
        name: tbl[name].cast(tbl[name].type.value_type)
        if pa.types.is_dictionary(tbl[name].type)
        else tbl[name]
        for name in tbl.column_names
    }
    return pl.DataFrame(pl.from_arrow(pa.table(cols)))


@pytest.fixture
def emulated_gpu_collects(monkeypatch: pytest.MonkeyPatch) -> List[bool]:
    """Stand in for cudf-polars on CPU runners; returns one is-GPU flag per Parquet collect.

    Like cudf-polars, it rejects Categorical/Enum in any optimized plan node and runs Parquet
    scans through its own reader, so plans the GPU engine would refuse fail here too."""
    pl = pytest.importorskip("polars")
    real_collect = pl.LazyFrame.collect
    is_gpu_collect: List[bool] = []

    def _translate(traverser, *_args) -> None:  # type: ignore[no-untyped-def]
        root = traverser.get_node()
        scans = []
        pending = [root]
        while pending:
            node_id = pending.pop()
            traverser.set_node(node_id)
            node = traverser.view_current_node()
            schema = dict(traverser.get_schema())
            for dtype in schema.values():
                if dtype in (pl.Categorical, pl.Enum):
                    raise NotImplementedError(f"dtype={dtype!r} conversion not supported")
            if type(node).__name__ == "Scan":
                scans.append((node_id, [str(p) for p in node.paths], schema))
            pending.extend(traverser.get_inputs())
        for node_id, paths, schema in scans:

            def _read(*_a, paths=paths, schema=schema, **_k):  # type: ignore[no-untyped-def]
                out = pl.concat([_read_parquet_like_cudf(p) for p in paths]).select(list(schema))
                assert dict(out.schema) == schema
                return out

            traverser.set_node(node_id)
            traverser.set_udf(_read)
        traverser.set_node(root)

    def _collect(lf, *args, engine="auto", **kwargs):  # type: ignore[no-untyped-def]
        on_gpu = isinstance(engine, pl.GPUEngine)
        assert not on_gpu or engine.config.get("raise_on_fail"), "GPU engine may fall back to CPU"
        if "Parquet SCAN" in lf.explain(optimized=False):  # older Polars also collects for eager ops
            is_gpu_collect.append(on_gpu)
        if on_gpu:
            return real_collect(lf, *args, post_opt_callback=_translate, **kwargs)
        return real_collect(lf, *args, engine=engine, **kwargs)

    monkeypatch.setattr(pl.LazyFrame, "collect", _collect)
    return is_gpu_collect


@pytest.mark.parametrize("kind", ["mixed_dict_types", "mismatched_enums"])
def test_lazy_polars_gpu_mixed_dictionaries_emulated(
    tmp_path: Path, emulated_gpu_collects: List[bool], kind: str
) -> None:
    pl = pytest.importorskip("polars")
    paths, expected_cat = _write_lazy_pair(tmp_path, kind)
    lf = pl.scan_parquet(paths).filter(pl.col("src") >= 0).rename({"cat": "label", "ok": "kept"})
    emulated_gpu_collects.clear()

    with pytest.raises(NotImplementedError, match=r"disagree on the type of column\(s\) \['cat'\]"):
        df_to_engine(lf, Engine.POLARS_GPU, validate="strict")

    with pytest.warns(RuntimeWarning, match=r"\['cat'\]"):
        out = df_to_engine(lf, Engine.POLARS_GPU, validate="autofix")
    assert out["label"].to_list() == expected_cat
    assert out["kept"].dtype == pl.Categorical
    assert len(emulated_gpu_collects) == 3 and all(emulated_gpu_collects), "no CPU fallback"


def test_lazy_polars_gpu_homogeneous_enum_restored_only_for_bare_scan(
    tmp_path: Path, emulated_gpu_collects: List[bool]
) -> None:
    """An Enum sorts by category order, so running operators on its strings could reorder rows."""
    pl = pytest.importorskip("polars")
    enum = pl.Enum(["z", "a"])
    paths = [tmp_path / "e0.parquet", tmp_path / "e1.parquet"]
    for path, cat, ok in zip(paths, [pl.Series([1]), pl.Series(["x"])], ["a", "z"]):
        pl.DataFrame({"cat": cat, "ok": pl.Series([ok], dtype=enum)}).write_parquet(path)
    if pl.scan_parquet(paths[0]).collect_schema()["ok"] != enum:
        pytest.skip("this Polars release does not store Enum categories in Parquet")

    emulated_gpu_collects.clear()
    with pytest.warns(RuntimeWarning, match="cat"):
        out = df_to_engine(pl.scan_parquet(paths), Engine.POLARS_GPU, validate="autofix")
    assert out.schema["ok"] == enum
    assert out["ok"].to_list() == ["a", "z"]

    with pytest.raises(NotImplementedError, match="conversion not supported"):
        df_to_engine(pl.scan_parquet(paths).sort("ok"), Engine.POLARS_GPU, validate="autofix")
    assert all(emulated_gpu_collects)


def test_lazy_polars_gpu_unrelated_failure_is_not_renamed(
    tmp_path: Path, emulated_gpu_collects: List[bool]
) -> None:
    pl = pytest.importorskip("polars")
    path = tmp_path / "one.parquet"
    pl.DataFrame({"ok": pl.Series(["a"], dtype=pl.Categorical)}).write_parquet(path)
    emulated_gpu_collects.clear()
    with pytest.raises(NotImplementedError, match="conversion not supported"):
        df_to_engine(pl.scan_parquet(path), Engine.POLARS_GPU, validate="autofix")
    assert emulated_gpu_collects == [True]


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

    lf_same = _pl_concat([df_a.lazy(), df_a.lazy()])
    assert isinstance(lf_same, pl.LazyFrame)
    assert lf_same.collect()["k"].to_list() == ["a", "a"]


def test_pl_concat_lazy_inputs_do_not_resolve_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    """A lazy concat must stay a plan: no schema resolution until the caller collects."""
    pl = pytest.importorskip("polars")
    calls: List[int] = []
    original = pl.LazyFrame.collect_schema

    def counting(self: "pl.LazyFrame") -> "pl.Schema":
        calls.append(1)
        return original(self)

    monkeypatch.setattr(pl.LazyFrame, "collect_schema", counting)
    lf = pl.LazyFrame({"k": [1, 2]})
    merged = _pl_concat([lf, lf])
    assert isinstance(merged, pl.LazyFrame)
    assert calls == []
    monkeypatch.undo()
    assert merged.collect()["k"].to_list() == [1, 2, 1, 2]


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


def test_unify_arrow_table_dictionaries_preserves_other_columns_and_int16_overflow() -> None:
    c0 = pa.DictionaryArray.from_arrays(
        pa.array(list(range(100)), type=pa.int8()),
        pa.array([f"a_{i}" for i in range(100)], type=pa.string()),
    )
    c1 = pa.DictionaryArray.from_arrays(
        pa.array(list(range(100)), type=pa.int8()),
        pa.array([f"b_{i}" for i in range(100)], type=pa.string()),
    )
    ids = pa.chunked_array([pa.array(list(range(100))), pa.array(list(range(100, 200)))])
    tbl = pa.Table.from_arrays([ids, pa.chunked_array([c0, c1])], names=["id", "cat"])
    arr = graphistry.bind().to_arrow(tbl, validate="strict")
    assert arr is not None
    assert arr.schema.field("cat").type.index_type == pa.int32()
    assert arr.column("id").to_pylist() == list(range(200))

    # Already-unified single-chunk dictionary returns unchanged
    single_tbl = pa.table({"cat": c0})
    assert _unify_arrow_table_dictionaries(single_tbl) is single_tbl

    # PyArrow <=21 (e.g. py3.9) raises ArrowNotImplementedError unifying string_view dictionaries
    if hasattr(pa, "string_view"):
        sv0 = pa.DictionaryArray.from_arrays(
            pa.array([0], type=pa.uint32()),
            pa.array(["alpha"], type=pa.string_view()),
        )
        sv1 = pa.DictionaryArray.from_arrays(
            pa.array([0], type=pa.uint32()),
            pa.array(["beta"], type=pa.string_view()),
        )
        sv_tbl = pa.Table.from_arrays([pa.chunked_array([sv0, sv1])], names=["cat"])
        sv_unified = _unify_arrow_table_dictionaries(sv_tbl)
        assert pa.types.is_dictionary(sv_unified.schema.field("cat").type)
        assert sv_unified.column("cat").to_pylist() == ["alpha", "beta"]
        assert len(RealArrowUploader().arrow_to_buffer(sv_unified)) > 0


def test_polars_object_columns_and_memoization_edge_cases() -> None:
    pl = pytest.importorskip("polars")
    hom_df = pl.DataFrame(
        {
            "src": [0, 1],
            "dst": [1, 0],
            "hom_obj": pl.Series("hom_obj", [10, 20], dtype=pl.Object),
        }
    )
    coerced_hom = _coerce_polars_object_columns_for_engine(hom_df, validate="strict")
    assert coerced_hom["hom_obj"].to_list() == [10, 20]
    assert coerced_hom.schema["hom_obj"] != pl.Object

    mixed_df = pl.DataFrame(
        {
            "src": [0, 1],
            "dst": [1, 0],
            "mixed_obj": pl.Series("mixed_obj", [1, "x"], dtype=pl.Object),
        }
    )
    preserved = df_to_engine(mixed_df, Engine.POLARS)
    assert preserved.schema["mixed_obj"] == pl.Object
    preserved_lazy = df_to_engine(mixed_df.lazy(), Engine.POLARS)
    assert preserved_lazy.schema["mixed_obj"] == pl.Object

    with pytest.raises(NotImplementedError, match="mixed_obj"):
        df_to_engine(mixed_df, Engine.POLARS, validate="strict")
    with pytest.raises(NotImplementedError, match="mixed_obj"):
        df_to_engine(mixed_df.lazy(), Engine.POLARS, validate="strict")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        quiet = df_to_engine(mixed_df, Engine.POLARS, validate=False)
        quiet_lazy = df_to_engine(mixed_df.lazy(), Engine.POLARS, validate=False)
    assert quiet["mixed_obj"].to_list() == ["1", "x"]
    assert quiet_lazy["mixed_obj"].to_list() == ["1", "x"]

    # Polars _table_to_arrow memoization hit/miss
    plotter = graphistry.bind()
    clean_pl = pl.DataFrame(
        {
            "src": [0, 1],
            "dst": [1, 0],
            "ok": pl.Series("ok", ["a", "b"], dtype=pl.Categorical),
        }
    )
    arr1 = plotter._table_to_arrow(clean_pl, memoize=True)
    arr2 = plotter._table_to_arrow(clean_pl, memoize=True)
    assert arr1 is not None and arr2 is not None
    assert arr1.equals(arr2)


def test_lazy_parquet_scan_plan_helpers_and_options(tmp_path: Path) -> None:
    pl = pytest.importorskip("polars")
    paths = _write_mixed_dict_parquet_pair(tmp_path)

    # Exercise include_file_paths, row_index, and with_columns in rewritten scan
    lf_opts = (
        pl.scan_parquet(
            [str(p) for p in paths],
            include_file_paths="source_file",
            row_index_name="row_nr",
            row_index_offset=5,
        )
        .with_columns((pl.col("src") + 10).alias("src_plus"))
    )
    with pytest.warns(RuntimeWarning, match="cat"):
        collected = df_to_engine(lf_opts, Engine.POLARS, validate="autofix")
    assert collected["cat"].to_list() == ["1", "x"]
    assert collected["row_nr"].to_list() == [5, 6]
    assert collected["src_plus"].to_list() == [10, 11]
    assert len(collected["source_file"].to_list()) == 2

    # Direct helper coverage across serialized plan shapes and error fallbacks
    assert _parquet_paths_from_scan_dict({"scan_type": "Csv"}) == []
    assert _parquet_paths_from_scan_dict({"scan_type": "Parquet", "sources": "invalid"}) == []
    glob_pat = str(tmp_path / "part*.parquet")
    assert len(
        _parquet_paths_from_scan_dict(
            {
                "scan_type": {"Parquet": {}},
                "sources": {"Paths": [glob_pat, ""]},
                "unified_scan_args": {"glob": True},
            }
        )
    ) == 2
    assert _parquet_paths_from_scan_dict(
        {
            "scan_type": "Parquet",
            "sources": {"Paths": [{"inner": str(paths[0])}, {"Local": str(paths[1])}]},
            "unified_scan_args": {"glob": False},
        }
    ) == [str(paths[0]), str(paths[1])]
    assert _parquet_paths_from_scan_dict(
        {
            "scan_type": "Parquet",
            "paths": [str(paths[0])],
        }
    ) == [str(paths[0])]

    assert _find_mismatched_parquet_columns(
        [str(paths[0])], ValueError("field named `cat_col` failed")
    ) == ["cat_col"]
    assert _find_mismatched_parquet_columns(
        [str(tmp_path / "missing0.parquet"), str(tmp_path / "missing1.parquet")],
        ValueError("column `bad_col` mismatch"),
    ) == ["bad_col"]

    # Unserializable object gracefully falls back without crashing
    class _BrokenLazyFrame:
        def serialize(self, format: str = "json") -> str:
            raise RuntimeError("cannot serialize")

    rebuilt, bad = _rewrite_parquet_scans_in_lazyframe(
        _BrokenLazyFrame(),  # type: ignore[arg-type]
        ValueError("data type mismatch for column my_col: incoming: String"),
    )
    assert rebuilt is None
    assert bad == ["my_col"]

    # Single-file scan and matching multi-file scan return (None, []) when unrelated error occurs
    single_lf = pl.scan_parquet(paths[0])
    assert _rewrite_parquet_scans_in_lazyframe(single_lf, ValueError("unrelated")) == (None, [])
    p_same0 = tmp_path / "same0.parquet"
    p_same1 = tmp_path / "same1.parquet"
    pl.DataFrame({"a": [1]}).write_parquet(p_same0)
    pl.DataFrame({"a": [2]}).write_parquet(p_same1)
    assert _rewrite_parquet_scans_in_lazyframe(
        pl.scan_parquet([p_same0, p_same1]), ValueError("unrelated")
    ) == (None, [])


def test_cudf_conversion_paths_stubbed_on_cpu(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Exercise Engine.CUDF conversion branches on CPU runners where cudf is not installed."""
    pl = pytest.importorskip("polars")

    class _StubCuDFDataFrame:
        def __init__(self, arrow_or_pdf: Union[pa.Table, pd.DataFrame]) -> None:
            if isinstance(arrow_or_pdf, pa.Table):
                self._cols: Dict[str, List[object]] = {
                    name: arrow_or_pdf.column(name).to_pylist()
                    for name in arrow_or_pdf.column_names
                }
            else:
                self._cols = {str(c): arrow_or_pdf[c].tolist() for c in arrow_or_pdf.columns}

        @classmethod
        def from_arrow(cls, tbl: pa.Table) -> "_StubCuDFDataFrame":
            return cls(tbl)

        def __getitem__(self, key: str) -> List[object]:
            return self._cols[key]

        def __setitem__(self, key: str, val: List[object]) -> None:
            self._cols[key] = val

    def _stub_from_pandas(pdf: pd.DataFrame) -> _StubCuDFDataFrame:
        for col in pdf.columns:
            pa.array(pdf[col], from_pandas=True)
        return _StubCuDFDataFrame(pdf)

    stub_cudf = types.ModuleType("cudf")
    stub_cudf.DataFrame = _StubCuDFDataFrame  # type: ignore[attr-defined]
    stub_cudf.from_pandas = _stub_from_pandas  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cudf", stub_cudf)

    pdf = pd.DataFrame(
        {
            "src": [0, 1],
            "mixed_cat": pd.Categorical([1, "x"]),
        }
    )
    with pytest.raises(ArrowConversionError, match="mixed_cat"):
        _cudf_from_pandas_best_effort(pdf, validate="strict")
    with pytest.warns(RuntimeWarning, match="mixed_cat"):
        out_gdf = _cudf_from_pandas_best_effort(pdf, validate="autofix")
    assert out_gdf["mixed_cat"] == ["1", "x"]

    paths = _write_mixed_dict_parquet_pair(tmp_path)
    with pytest.raises(ArrowConversionError, match="cat"):
        df_to_engine(pl.scan_parquet(paths), Engine.CUDF, validate="strict")
    with pytest.warns(RuntimeWarning, match="cat"):
        lazy_gdf = df_to_engine(pl.scan_parquet(paths), Engine.CUDF, validate="autofix")
    assert lazy_gdf["cat"] == ["1", "x"]


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_lazy_autofix_preserves_scan_limit_before_filter(tmp_path: Path, engine: str) -> None:
    _require_engine_runtime(engine)
    pl = pytest.importorskip("polars")
    paths = []
    for part, values in enumerate(([1, 2], ["x", "y"])):
        path = tmp_path / f"part{part}.parquet"
        table = pa.table({"cat": pa.array(values).dictionary_encode(), "key": [2 * part, 2 * part + 1]})
        pq.write_table(table, path)
        paths.append(path)
    scan = pl.scan_parquet(paths, n_rows=3, row_index_name="row", row_index_offset=7)
    with pytest.warns(RuntimeWarning, match="cat"):
        result = df_to_engine(scan.filter(pl.col("key") > 0), Engine(engine), validate="autofix")
    arrow = graphistry.bind().to_arrow(result, validate="strict")
    assert arrow is not None
    assert arrow.to_pydict() == {"row": [8, 9], "cat": ["2", "x"], "key": [1, 2]}


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_lazy_limit_excludes_string_partition(tmp_path: Path, engine: str) -> None:
    _require_engine_runtime(engine)
    pl = pytest.importorskip("polars")
    paths = []
    for part, values in enumerate(([1, 2], ["x", "y"])):
        path = tmp_path / f"part{part}.parquet"
        pq.write_table(pa.table({"cat": pa.array(values).dictionary_encode()}), path)
        paths.append(path)
    scan = pl.scan_parquet(paths, n_rows=2)
    result = df_to_engine(scan, Engine(engine), validate="autofix")
    arrow = graphistry.bind().to_arrow(result, validate="strict")
    assert arrow is not None
    assert arrow.to_pydict() == {"cat": [1, 2]}


@pytest.mark.parametrize("engine", ALL_ENGINES)
@pytest.mark.parametrize("as_text", [False, True])
def test_mixed_scan_keeps_hive_column(tmp_path: Path, engine: str, as_text: bool) -> None:
    _require_engine_runtime(engine)
    pl = pytest.importorskip("polars")
    paths = []
    for year, values in [(2025, [1, 2]), (2026, ["x", "y"])]:
        path = tmp_path / f"year={year}" / "part.parquet"
        path.parent.mkdir()
        pq.write_table(pa.table({"cat": pa.array(values).dictionary_encode()}), path)
        paths.append(path)
    schema = {"year": pl.String} if as_text else None
    scan = pl.scan_parquet(paths, hive_partitioning=True, hive_schema=schema, n_rows=3)
    if Engine(engine) == Engine.POLARS_GPU:
        control = pl.scan_parquet(paths[:1], hive_partitioning=True, hive_schema=schema)
        try:
            df_to_engine(control, Engine(engine), validate="autofix")
        except NotImplementedError as exc:
            assert "Hive-partitioned scans are not supported" in str(exc.__cause__)
            with pytest.raises(NotImplementedError) as failure:
                df_to_engine(scan, Engine(engine), validate="autofix")
            assert "Hive-partitioned scans are not supported" in str(failure.value.__cause__)
            return
    with pytest.warns(RuntimeWarning, match="cat"):
        result = df_to_engine(scan, Engine(engine), validate="autofix")
    arrow = graphistry.bind().to_arrow(result, validate="strict")
    assert arrow is not None
    years = ["2025", "2025", "2026"] if as_text else [2025, 2025, 2026]
    assert arrow.to_pydict() == {"cat": ["1", "2", "x"], "year": years}


@pytest.mark.parametrize("hive", [None, False, True])
def test_mixed_directory_honors_partition_order_and_limit(tmp_path: Path, hive: Optional[bool]) -> None:
    pl = pytest.importorskip("polars")
    for year, values in [(2026, ["x", "y"]), (2025, [1, 2])]:
        folder = tmp_path / f"year={year}"
        folder.mkdir()
        pq.write_table(pa.table({"cat": pa.array(values).dictionary_encode()}), folder / "part.parquet")
    scan = pl.scan_parquet(tmp_path, hive_partitioning=hive, n_rows=3, row_index_name="gid", row_index_offset=10)
    with pytest.warns(RuntimeWarning, match="cat"):
        table = graphistry.bind().to_arrow(scan.filter(pl.col("gid") > 10), validate="autofix")
    assert table is not None
    assert table["gid"].to_pylist() == [11, 12]
    assert table["cat"].to_pylist() == ["2", "x"]
    if hive is False:
        assert "year" not in table.column_names
    else:
        assert table["year"].to_pylist() == [2025, 2026]


@pytest.mark.parametrize("extra", [".hidden.parquet", "unrelated.txt", "[ab].parquet"])
def test_directory_rewrite_declines_ambiguous_sources(tmp_path: Path, extra: str) -> None:
    from graphistry.Engine import _local_parquet_parts

    (tmp_path / "first.parquet").touch()
    (tmp_path / extra).touch()
    assert _local_parquet_parts(str(tmp_path)) == []
