"""Unit tests for the engine-agnostic frame/series primitives in ``graphistry.Engine``.

These helpers (moved out of the cypher reentry executor) dispatch across
pandas/cuDF/polars, so both branches of each are exercised here. Polars cases are
skipped where polars is not installed (the pandas-only CI lanes); the polars lane
(``bin/test-polars.sh``) runs this file with polars present.
"""
from graphistry.tests.gpu_lanes import CUDF_LANE
import pandas as pd
import pytest
import os

from graphistry.Engine import (
    assign_columns,
    assign_constant_columns,
    drop_columns,
    ensure_eager_df,
    frame_filter,
    is_series_like,
    null_column,
    ordered_left_join,
    row_as_mapping,
    series_filter,
    series_not_null_mask,
    series_to_pylist,
    series_to_arrow,
    series_to_numpy,
)

try:
    import polars as pl
    _HAS_POLARS = True
except ImportError:
    _HAS_POLARS = False

polars_only = pytest.mark.skipif(not _HAS_POLARS, reason="polars not installed")

try:
    import cudf
    _HAS_CUDF = True
except ImportError:
    _HAS_CUDF = False

cudf_only = pytest.mark.skipif(
    not _HAS_CUDF or not CUDF_LANE,
    reason="requires cudf and TEST_CUDF=1",
)

_NULL_COLUMN_CASES = ["int64", "int32", "float64", "bool", "string", "datetime64", "category"]
_NULL_COLUMN_VALUES = {
    "int64": [1, 2, 3],
    "int32": [1, 2, 3],
    "float64": [1.0, 2.5, 3.0],
    "bool": [True, False, True],
    "string": ["first", "second", "third"],
    "datetime64": [pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-02"), pd.Timestamp("2026-01-03")],
    "category": ["first", "second", "first"],
}
_NULL_COLUMN_PANDAS_DTYPES = {
    "int64": "int64",
    "int32": "int32",
    "float64": "float64",
    "bool": "bool",
    "string": "string",
    "datetime64": "datetime64[ns]",
    "category": "category",
}


def _null_column_pandas_source(dtype_name: str) -> pd.DataFrame:
    index = [7, 11, 15]
    return pd.DataFrame(
        {
            "keep": pd.Series(["left", "middle", "right"], index=index),
            "source": pd.Series(
                _NULL_COLUMN_VALUES[dtype_name],
                index=index,
                dtype=_NULL_COLUMN_PANDAS_DTYPES[dtype_name],
            ),
        },
        index=index,
    )


# --- pandas branches (run on every lane) ---------------------------------

def test_is_series_like_pandas() -> None:
    assert is_series_like(pd.Series([1, 2])) is True
    assert is_series_like(object()) is False


def test_is_series_like_decides_by_type_not_by_attribute() -> None:
    class SeriesSubclass(pd.Series):
        pass

    class LooksLikeASeries:
        def dropna(self) -> None:
            return None

    assert is_series_like(SeriesSubclass([1])) is True
    assert is_series_like(pd.DataFrame({"a": [1]})) is False  # a frame also has .dropna
    assert is_series_like(LooksLikeASeries()) is False
    assert is_series_like(None) is False
    assert is_series_like([1, 2]) is False


def test_series_not_null_mask_pandas() -> None:
    assert list(series_not_null_mask(pd.Series([1, None, 3]))) == [True, False, True]


def test_series_filter_pandas_drops_index() -> None:
    s = pd.Series([10, 20, 30])
    out = series_filter(s, pd.Series([True, False, True]))
    assert list(out) == [10, 30]
    assert list(out.index) == [0, 1]  # index reset


def test_frame_filter_pandas_drops_index() -> None:
    df = pd.DataFrame({"a": [1, 2, 3]})
    out = frame_filter(df, pd.Series([False, True, True]))
    assert out["a"].tolist() == [2, 3]
    assert list(out.index) == [0, 1]


def test_ordered_left_join_pandas_preserves_left_order() -> None:
    left = pd.DataFrame({"k": [3, 1, 2]})
    right = pd.DataFrame({"k": [1, 2, 3], "v": [10, 20, 30]})
    out = ordered_left_join(left, right, on="k")
    assert out["v"].tolist() == [30, 10, 20]


def test_row_as_mapping_pandas() -> None:
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    assert dict(row_as_mapping(df, 1)) == {"a": 2, "b": 4}


def test_assign_constant_columns_pandas_and_empty() -> None:
    df = pd.DataFrame({"a": [1, 2]})
    assert assign_constant_columns(df, {"c": 9})["c"].tolist() == [9, 9]
    # empty values short-circuits and returns the frame unchanged
    same = assign_constant_columns(df, {})
    assert same is df


@pytest.mark.parametrize("dtype_name", _NULL_COLUMN_CASES)
def test_null_column_pandas_preserves_object_none_sentinel(dtype_name: str) -> None:
    df = _null_column_pandas_source(dtype_name)
    out = null_column(df, "missing", dtype_from="source")
    assert out["missing"].dtype == object
    assert out["missing"].isna().all()
    assert all(value is None for value in out["missing"])
    assert out.index.equals(df.index)
    assert out["keep"].equals(df["keep"])
    assert out["source"].equals(df["source"])


def test_drop_columns_pandas() -> None:
    df = pd.DataFrame({"a": [1], "b": [2], "c": [3]})
    assert list(drop_columns(df, ["b", "c"]).columns) == ["a"]


def test_series_to_pylist_pandas_and_fallbacks() -> None:
    # pandas Series has no to_arrow -> tolist branch
    assert series_to_pylist(pd.Series([1, 2, 3])) == [1, 2, 3]

    # object exposing to_pandas but not to_arrow (cuDF-shaped) -> to_pandas branch
    class _ToPandasOnly:
        def to_pandas(self) -> pd.Series:
            return pd.Series([7, 8])

    assert series_to_pylist(_ToPandasOnly()) == [7, 8]

    # to_arrow that raises -> falls through the except to the next branch
    class _ArrowRaises:
        def to_arrow(self):  # type: ignore[no-untyped-def]
            raise RuntimeError("boom")

        def tolist(self):  # type: ignore[no-untyped-def]
            return [5, 6]

    assert series_to_pylist(_ArrowRaises()) == [5, 6]

    # to_pandas that raises -> falls through its except to the tolist branch
    class _PandasRaises:
        def to_pandas(self):  # type: ignore[no-untyped-def]
            raise RuntimeError("boom")

        def tolist(self):  # type: ignore[no-untyped-def]
            return [3, 4]

    assert series_to_pylist(_PandasRaises()) == [3, 4]

    # tolist that raises -> falls through its except to the final list() fallback
    class _TolistRaisesIterable:
        def tolist(self):  # type: ignore[no-untyped-def]
            raise RuntimeError("boom")

        def __iter__(self):  # type: ignore[no-untyped-def]
            return iter([9, 10])

    assert series_to_pylist(_TolistRaisesIterable()) == [9, 10]

    # no arrow/pandas/tolist -> final list() fallback over an iterable
    assert series_to_pylist([1, 2]) == [1, 2]


# --- polars branches (polars lane only) ----------------------------------

@polars_only
def test_is_series_like_polars() -> None:
    assert is_series_like(pl.Series([1, 2])) is True
    assert is_series_like(pl.DataFrame({"a": [1]})) is False
    assert is_series_like(pl.DataFrame({"a": [1]}).lazy()) is False


@polars_only
def test_series_not_null_mask_polars() -> None:
    assert series_not_null_mask(pl.Series([1, None, 3])).to_list() == [True, False, True]


@polars_only
def test_series_filter_polars() -> None:
    out = series_filter(pl.Series([10, 20, 30]), pl.Series([True, False, True]))
    assert out.to_list() == [10, 30]


@polars_only
def test_frame_filter_polars() -> None:
    df = pl.DataFrame({"a": [1, 2, 3]})
    out = frame_filter(df, pl.Series([False, True, True]))
    assert out["a"].to_list() == [2, 3]


@polars_only
def test_ordered_left_join_polars_preserves_order_and_coerces_right() -> None:
    left = pl.DataFrame({"k": [3, 1, 2]})
    # right is pandas -> must be coerced to polars before the join
    right = pd.DataFrame({"k": [1, 2, 3], "v": [10, 20, 30]})
    out = ordered_left_join(left, right, on="k")
    assert out["v"].to_list() == [30, 10, 20]


@polars_only
def test_ordered_left_join_polars_list_keys_keeps_left_rows_and_order() -> None:
    left = pl.DataFrame({"s": ["c", "a", "a", "b"], "d": ["a", "b", "b", "c"], "eid": [10, 11, 12, 13]})
    right = pd.DataFrame({"s": ["b", "a", "a"], "d": ["c", "b", "z"], "v": [1, 2, 3]})
    out = ordered_left_join(left, right, on=["s", "d"])
    assert out.columns == ["s", "d", "eid", "v"]
    assert out["eid"].to_list() == [10, 11, 12, 13]
    assert out["v"].to_list() == [None, 2, 2, 1]


def test_ordered_left_join_pandas_list_keys_keeps_left_rows_and_order() -> None:
    left = pd.DataFrame({"s": ["c", "a", "a", "b"], "d": ["a", "b", "b", "c"], "eid": [10, 11, 12, 13]})
    right = pd.DataFrame({"s": ["b", "a", "a"], "d": ["c", "b", "z"], "v": [1, 2, 3]})
    out = ordered_left_join(left, right, on=("s", "d"))
    assert list(out.columns) == ["s", "d", "eid", "v"]
    assert out["eid"].tolist() == [10, 11, 12, 13]
    assert out["v"].fillna(-1).tolist() == [-1, 2, 2, 1]


@polars_only
def test_row_as_mapping_polars() -> None:
    df = pl.DataFrame({"a": [1, 2], "b": [3, 4]})
    assert dict(row_as_mapping(df, 1)) == {"a": 2, "b": 4}


@polars_only
def test_assign_constant_columns_polars() -> None:
    df = pl.DataFrame({"a": [1, 2]})
    assert assign_constant_columns(df, {"c": 9})["c"].to_list() == [9, 9]


@polars_only
def test_null_column_polars_preserves_dtype() -> None:
    df = pl.DataFrame({"bools": [True, False], "ints": [1, 2]})
    out = null_column(df, "missing", dtype_from="bools")
    assert out.schema["missing"] == pl.Boolean
    assert out["missing"].is_null().all()

    out = null_column(df, "missing", dtype_from="ints")
    assert out.schema["missing"] == pl.Int64
    assert out["missing"].is_null().all()


@pytest.mark.parametrize("dtype_name", _NULL_COLUMN_CASES)
@polars_only
def test_null_column_polars_preserves_dtypes_and_other_columns(dtype_name: str) -> None:
    polars_dtypes = {
        "int64": pl.Int64,
        "int32": pl.Int32,
        "float64": pl.Float64,
        "bool": pl.Boolean,
        "string": pl.String,
        "datetime64": pl.Datetime("ns"),
        "category": pl.Categorical,
    }
    source = pl.DataFrame(
        {
            "keep": ["left", "middle", "right"],
            "source": pl.Series("source", _NULL_COLUMN_VALUES[dtype_name], dtype=polars_dtypes[dtype_name]),
        }
    )
    before = source.clone()

    out = null_column(source, "missing", dtype_from="source")

    assert out.schema["missing"] == before.schema["source"]
    assert out["missing"].is_null().all()
    assert out["keep"].equals(before["keep"])
    assert out["source"].equals(before["source"])
    assert out.height == before.height


@cudf_only
@pytest.mark.parametrize("dtype_name", _NULL_COLUMN_CASES)
def test_null_column_cudf_preserves_dtypes_and_other_columns(dtype_name: str) -> None:
    source = cudf.from_pandas(_null_column_pandas_source(dtype_name))
    before = source.copy(deep=True)

    out = null_column(source, "missing", dtype_from="source")

    assert out["missing"].dtype == before["source"].dtype
    assert out["missing"].isna().all()
    assert out.index.equals(before.index)
    assert out["keep"].equals(before["keep"])
    assert out["source"].equals(before["source"])


@polars_only
def test_drop_columns_polars() -> None:
    df = pl.DataFrame({"a": [1], "b": [2], "c": [3]})
    assert list(drop_columns(df, ["b", "c"]).columns) == ["a"]


def test_shared_series_and_column_helpers_across_pandas_and_polars() -> None:
    pdf = pd.DataFrame({"a": [1, 2]})
    assert series_to_numpy(pdf["a"]).tolist() == [1, 2]
    assert series_to_arrow(pdf["a"]).to_pylist() == [1, 2]
    assert assign_columns(pdf, {"b": [3, 4]})["b"].tolist() == [3, 4]

    if _HAS_POLARS:
        pldf = pl.DataFrame({"a": [1, 2]})
        assert series_to_numpy(pldf["a"]).tolist() == [1, 2]
        assert series_to_arrow(pldf["a"]).to_pylist() == [1, 2]
        assert assign_columns(pldf, {"b": [3, 4]})["b"].to_list() == [3, 4]
        assert ensure_eager_df(pldf.lazy()).equals(pldf)


def test_cudf_series_numpy_falls_back_to_arrow_when_unavailable() -> None:
    import pyarrow as pa
    from graphistry.Engine import series_to_numpy

    class ArrowOnlySeries:
        def to_numpy(self):
            raise NotImplementedError

        def to_arrow(self):
            return pa.array([3, 5])

    ArrowOnlySeries.__module__ = "cudf.core.series"
    assert series_to_numpy(ArrowOnlySeries()).tolist() == [3, 5]


def test_arrow_only_series_needs_no_numpy_method() -> None:
    import pyarrow as pa
    from graphistry.Engine import series_to_arrow, series_to_numpy

    class ArrowOnlySeries:
        def to_arrow(self):
            return pa.array([7, 11])

    values = ArrowOnlySeries()
    assert series_to_arrow(values).to_pylist() == [7, 11]
    assert series_to_numpy(values).tolist() == [7, 11]


def test_ensure_eager_df_does_not_call_spark_collect() -> None:
    class SparkLikeFrame:
        collected = False

        def collect(self):
            self.collected = True
            return []

    frame = SparkLikeFrame()
    assert ensure_eager_df(frame) is frame
    assert not frame.collected


def test_series_dtypes_equal_only_converts_zero_row_samples() -> None:
    import pyarrow as pa
    from graphistry.Engine import series_dtypes_equal

    class ArrowSeries:
        def __init__(self, dtype, *, empty=False):
            self.dtype = dtype
            self.empty = empty

        def __getitem__(self, key):
            assert key == slice(None, 0, None)
            return ArrowSeries(self.dtype, empty=True)

        def to_arrow(self):
            assert self.empty
            return pa.array([], type=pa.int64())

    assert series_dtypes_equal(ArrowSeries("left"), ArrowSeries("right"))


@polars_only
def test_series_dtypes_equal_polars_string_and_pandas_object() -> None:
    from graphistry.Engine import series_dtypes_equal

    assert series_dtypes_equal(pl.Series(["a", "b"]), pd.Series(["a", "b"]))


@polars_only
def test_from_igraph_polars_string_node_id_roundtrip() -> None:
    pytest.importorskip("igraph")
    import graphistry

    graph = graphistry.nodes(pl.DataFrame({"id": ["a", "b", "c"]}), "id").edges(
        pl.DataFrame({"src": ["a", "b"], "dst": ["b", "c"]}), "src", "dst"
    )
    roundtrip = graph.from_igraph(graph.to_igraph())

    assert isinstance(roundtrip._nodes, pl.DataFrame)
    assert isinstance(roundtrip._edges, pl.DataFrame)
    assert roundtrip._nodes["id"].to_list() == ["a", "b", "c"]


def test_resolve_engine_skips_pyspark_import_for_non_spark_frames(monkeypatch) -> None:
    import builtins
    from graphistry.Engine import Engine, EngineAbstract, resolve_engine
    from graphistry.utils import lazy_import

    imported = []
    original_import = builtins.__import__

    def tracking_import(name, *args, **kwargs):
        if name.startswith("pyspark"):
            imported.append(name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", tracking_import)
    monkeypatch.setattr(lazy_import, "lazy_cudf_import", lambda: (False, None, None))
    frame = type("CudfLikeFrame", (), {"__module__": "cudf.core.dataframe"})()

    assert resolve_engine(EngineAbstract.AUTO, frame) == Engine.PANDAS
    assert imported == []


def test_resolve_engine_keeps_spark_input_on_pandas_when_cudf_is_available(monkeypatch) -> None:
    import sys
    from types import ModuleType

    from graphistry.Engine import Engine, EngineAbstract, resolve_engine
    from graphistry.utils import lazy_import

    class SparkDataFrame:
        pass

    SparkDataFrame.__module__ = "pyspark.sql.dataframe"
    pyspark = ModuleType("pyspark")
    pyspark.__path__ = []
    sql = ModuleType("pyspark.sql")
    sql.__path__ = []
    sql.DataFrame = SparkDataFrame
    pyspark.sql = sql
    monkeypatch.setitem(sys.modules, "pyspark", pyspark)
    monkeypatch.setitem(sys.modules, "pyspark.sql", sql)
    monkeypatch.setattr(lazy_import, "lazy_cudf_import", lambda: (True, None, None))

    assert resolve_engine(EngineAbstract.AUTO, SparkDataFrame()) == Engine.PANDAS


@polars_only
def test_series_to_pylist_polars_to_arrow() -> None:
    assert series_to_pylist(pl.Series([1, 2, 3])) == [1, 2, 3]


class TestInputSurfacesAcceptPolarsUnderAuto:
    """Every surface that COMPUTES in pandas/cudf resolves polars-frame graphs
    under AUTO via resolve_input_engine (polars is an input format there, not a
    compute engine). Before the migration these raised -- resolve_engine(AUTO)
    now returns POLARS, which these surfaces cannot execute."""

    @staticmethod
    def _polars_graph():
        import graphistry
        nodes = pl.DataFrame({"id": [0, 1, 2], "x": [1.0, 2.0, 3.0]})
        edges = pl.DataFrame({"s": [0, 1], "d": [1, 2]})
        return graphistry.nodes(nodes, "id").edges(edges, "s", "d")

    @polars_only
    def test_dbscan_engine_resolution(self):
        """The regression was a bare AssertionError from the engine check; a
        lane with no dbscan backend installed raises the documented dependency
        ValueError instead, which is equally acceptable here."""
        from graphistry.compute.cluster import resolve_dbscan_engine
        try:
            eng = resolve_dbscan_engine("auto", self._polars_graph())
        except ValueError as e:
            assert "cuml" in str(e) or "sklearn" in str(e), e
        else:
            assert eng in ("sklearn", "cuml")

    @polars_only
    def test_remote_surfaces_resolve_to_supported_engine(self):
        from graphistry.Engine import Engine, resolve_input_engine
        g = self._polars_graph()
        assert resolve_input_engine("auto", g) in (Engine.PANDAS, Engine.CUDF)

    @polars_only
    @pytest.mark.parametrize("surface", ["circle", "fa2", "chain_remote", "python_remote", "cluster"])
    def test_pandas_computing_surfaces_use_input_resolver(self, surface):
        """Pin pandas-computing surfaces to the input resolver, directly or via
        the remote-only wrapper. They must not call modern resolve_engine;
        migrating one to native polars means deliberately flipping it back and
        deleting its row here."""
        import importlib
        mod = importlib.import_module({
            "circle": "graphistry.layout.circle",
            "fa2": "graphistry.layout.fa2",
            "chain_remote": "graphistry.compute.chain_remote",
            "python_remote": "graphistry.compute.python_remote",
            "cluster": "graphistry.compute.cluster",
        }[surface])
        import inspect
        src = inspect.getsource(mod)
        if surface in ("chain_remote", "python_remote"):
            from graphistry.compute.remote_df_io import resolve_remote_engine

            assert "resolve_remote_engine" in src
            assert "resolve_input_engine" in inspect.getsource(resolve_remote_engine)
        else:
            assert "resolve_input_engine" in src
        assert "resolve_engine(" not in src.replace("resolve_input_engine(", "")


def test_arrow_and_polars_series_conversion_and_iterable_assignment():
    import pyarrow as pa

    from graphistry.Engine import series_to_numpy

    values = pa.array([4, 9])
    assert series_to_numpy(values).tolist() == [4, 9]
    assert series_to_arrow(values).to_pylist() == [4, 9]
    assert assign_columns(pd.DataFrame({"id": [1, 2]}), {"value": iter([3, 5])})["value"].tolist() == [3, 5]

    if _HAS_POLARS:
        assert series_to_numpy(pl.Series("value", [6, 7])).tolist() == [6, 7]
