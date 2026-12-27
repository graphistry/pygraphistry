from inspect import getmodule
import warnings
import numpy as np
import pandas as pd
import pyarrow as pa
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, TypeVar, Union
from typing_extensions import Literal
from enum import Enum

from graphistry.models.types import ValidationParam

ShortestPathBackend = Literal["auto", "bfs", "cugraph", "igraph"]

if TYPE_CHECKING:
    # Frame aliases (pandas types for mypy; ``Any`` at runtime). Imported under TYPE_CHECKING
    # and referenced via string annotations below so Engine.py — imported very early — never
    # triggers ``graphistry.compute`` package init at runtime (would be circular).
    from graphistry.compute.typing import ArrowConvertibleSeries, DataFrameT, PolarsFrame, PolarsSeriesT, SeriesT
    from graphistry.Plottable import Plottable
    import cudf
    import cupy
    import polars as pl
    # TypeGuard, NOT TypeIs (PEP 742). TypeIs additionally narrows the negative branch, and to
    # do that soundly it REQUIRES the narrowed type to be consistent with the declared input
    # type. ``is_polars_df`` is called on values declared ``DataFrameT``/``SeriesT`` (i.e.
    # pandas), and a polars frame is not a subtype of a pandas one, so TypeIs is rejected here
    # — it typechecks only where the declared type already contains the narrowed one (as in
    # ``polars/dtypes.py:is_lazy``, whose input is already ``PolarsFrame``).
    from typing_extensions import TypeGuard


class Engine(Enum):
    PANDAS = 'pandas'
    CUDF = 'cudf'
    DASK = 'dask'
    DASK_CUDF = 'dask_cudf'
    POLARS = 'polars'
    # GPU execution TARGET of the lazy Polars engine (cudf_polars): frames stay
    # ``pl.DataFrame`` (handled exactly like POLARS in all frame ops); only the
    # lazy ``.collect()`` runs on GPU. ``resolve_engine`` never RETURNS this for
    # AUTO. ``gfql`` still reaches it under AUTO by a separate route that re-enters
    # with an explicit engine when every bound frame is cuDF and a GPU collect
    # probes usable; that route declines back to the legacy CUDF path.
    POLARS_GPU = 'polars-gpu'

# Engines whose frames use the polars API (unique/with_columns/...) rather than the
# pandas API (drop_duplicates/assign/...). POLARS_GPU is the GPU execution target of
# the same lazy Polars engine — frames stay ``pl.DataFrame``, so it shares the path.
POLARS_ENGINES = (Engine.POLARS, Engine.POLARS_GPU)

class EngineAbstract(Enum):
    PANDAS = Engine.PANDAS.value
    CUDF = Engine.CUDF.value
    DASK = Engine.DASK.value
    DASK_CUDF = Engine.DASK_CUDF.value
    POLARS = Engine.POLARS.value
    POLARS_GPU = Engine.POLARS_GPU.value
    AUTO = 'auto'


# Type alias for engine parameter - accepts both enum values and string literals
# Includes 'auto' for automatic detection
EngineAbstractType = Union[EngineAbstract, Literal['pandas', 'cudf', 'dask', 'dask_cudf', 'polars', 'polars-gpu', 'auto']]

DataframeLike = Any  # pdf, cudf, ddf, dgdf
DataframeLocalLike = Any  # pdf, cudf
GraphistryLke = Any

def resolve_input_engine(engine: EngineAbstractType, g_or_df: Any = None) -> Engine:
    """Legacy INPUT-FORMAT resolution: AUTO maps polars frames to PANDAS.

    For surfaces that consume dataframes as input and compute in pandas/cudf
    (layouts, plotting, featurization). Compute surfaces (GFQL) use
    ``resolve_engine``, where polars is a first-class engine under AUTO.
    Migrating a surface to native polars = switching its call site back to
    ``resolve_engine``.
    """
    eng = resolve_engine(engine, g_or_df)
    abstract = EngineAbstract(engine) if isinstance(engine, str) else engine
    if eng == Engine.POLARS and abstract == EngineAbstract.AUTO:
        return Engine.PANDAS
    return eng


def resolve_engine(
    engine: EngineAbstractType,
    g_or_df: Optional[Any] = None,
) -> Engine:

    from graphistry.utils.lazy_import import lazy_cudf_import

    if isinstance(engine, str):
        engine = EngineAbstract(engine)

    # if an Engine (concrete), just use that
    if engine != EngineAbstract.AUTO:
        return Engine(engine.value)

    if g_or_df is not None:
        # Use dynamic import to avoid Jinja dependency issues from pandas df.style getter
        is_plottable = False
        try:
            from graphistry.plotter import Plotter
            is_plottable = isinstance(g_or_df, Plotter)
        except ImportError:
            pass

        if not is_plottable:
            # Also check Plottable base class
            try:
                from graphistry.Plottable import Plottable
                is_plottable = isinstance(g_or_df, Plottable)
            except ImportError:
                pass
        
        if is_plottable:
            if g_or_df._nodes is not None and g_or_df._edges is not None:
                if not isinstance(g_or_df._nodes, type(g_or_df._edges)):
                    #raise ValueError(f'Edges and nodes must be same type for auto engine selection, got: {type(g_or_df._edges)} and {type(g_or_df._nodes)}')
                    warnings.warn(f'Edges and nodes must be same type for auto engine selection, got: {type(g_or_df._edges)} and {type(g_or_df._nodes)}')                
            g_or_df = g_or_df._edges if g_or_df._edges is not None else g_or_df._nodes
    
        if isinstance(g_or_df, pd.DataFrame):
            return Engine.PANDAS

        # Arrow and Spark are input formats, not compute engines — coerce to pandas at call sites
        if isinstance(g_or_df, pa.Table):
            return Engine.PANDAS

        if 'polars' in str(type(g_or_df).__module__):
            try:
                import polars as pl
                if isinstance(g_or_df, (pl.DataFrame, pl.LazyFrame)):
                    # Polars is a compute engine under AUTO; input-format surfaces
                    # use resolve_input_engine.
                    return Engine.POLARS
            except ImportError:
                pass

        type_module = type(g_or_df).__module__
        if 'pyspark' in type_module:
            try:
                from pyspark.sql import DataFrame as SparkDataFrame
                if isinstance(g_or_df, SparkDataFrame):
                    return Engine.PANDAS
            except ImportError:
                pass
        if 'dask' in type_module and 'cudf' not in type_module:
            import dask.dataframe as dd
            if isinstance(g_or_df, dd.DataFrame):
                return Engine.PANDAS

        if 'cudf.core.dataframe' in str(getmodule(g_or_df)):
            has_cudf_dependancy_, _, _ = lazy_cudf_import()
            if has_cudf_dependancy_:
                import cudf
                if isinstance(g_or_df, cudf.DataFrame):
                    return Engine.CUDF
                raise ValueError(f'Expected cudf dataframe, got: {type(g_or_df)}')
    
    has_cudf_dependancy_, _, _ = lazy_cudf_import()
    if has_cudf_dependancy_:
        return Engine.CUDF
    return Engine.PANDAS

def s_to_arr(engine: Engine):
    """
    cudf.Series -> to_cupy()
    pandas.Series -> to_numpy()
    """
    if engine == Engine.PANDAS:
        return lambda x: x.to_numpy()
    elif engine == Engine.CUDF:
        return lambda x: x.to_cupy()
    raise ValueError(f'Only engines pandas/cudf supported, got: {engine}')

def df_to_pdf(df, engine: Engine):
    if engine == Engine.PANDAS:
        return df
    elif engine == Engine.CUDF:
        return df.to_pandas()
    elif engine == Engine.DASK:
        return df.compute()
    raise ValueError('Only engines pandas/cudf supported')

def _cudf_from_pandas_best_effort(df: pd.DataFrame, *, validate: Optional[ValidationParam] = None, warn: bool = True):
    """pandas -> cuDF honoring the repo-wide ``validate``/``warn`` convention.

    Default (``validate=None`` -> ``autofix``): best-effort per-column coercion of
    mixed-type object columns to string (numeric-looking columns kept numeric), warning
    once. ``strict``/``strict-fast``: raise ``ArrowConversionError`` instead of coercing
    (matching the plot()/upload() boundary and the polars converter's strict mode).
    ``validate=False`` == autofix but suppresses the warning.
    """
    import cudf
    from graphistry.validate.common import normalize_validation_params
    validate_mode, warn = normalize_validation_params('autofix' if validate is None else validate, warn)

    try:
        return cudf.from_pandas(df)
    except Exception as e:
        if validate_mode in ('strict', 'strict-fast'):
            from graphistry.exceptions import ArrowConversionError
            raise ArrowConversionError(columns=_mixed_type_object_columns(df), original_error=e) from e
        failed_cols: List[str] = []
        out_gdf = cudf.from_pandas(df[[]])
        for col in df.columns:
            try:
                out_gdf[col] = cudf.from_pandas(df[[col]])[col]
            except Exception:
                series = df[col]
                if isinstance(series.dtype, pd.CategoricalDtype):
                    series = series.astype(object)
                non_null = series.dropna()
                numeric_values = list(non_null.tolist()) if len(non_null) > 0 else []
                if numeric_values and all(
                    isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)
                    for value in numeric_values
                ):
                    try:
                        numeric_series = pd.to_numeric(series, errors="coerce")
                        if all(float(value).is_integer() for value in numeric_values):
                            numeric_series = numeric_series.astype("Int64")
                        numeric_df = pd.DataFrame({col: numeric_series})
                        out_gdf[col] = cudf.from_pandas(numeric_df)[col]
                        continue
                    except Exception:
                        pass
                failed_cols.append(str(col))
                string_df = pd.DataFrame({col: series.astype("string")})
                out_gdf[col] = cudf.from_pandas(string_df)[col]
        if failed_cols and warn:
            warnings.warn(
                "Best-effort pandas->cuDF coercion converted mixed-type columns to string dtype: "
                + ", ".join(f"{col}[{df[col].dtype}]" for col in failed_cols),
                RuntimeWarning,
            )
        return out_gdf


def is_polars_df(df: object) -> "TypeGuard[PolarsFrame]":
    """True if ``df`` is a polars DataFrame or LazyFrame.

    Import-light module-name check (polars is an optional dependency, so we avoid importing
    it just to ``isinstance``). ``type(df).__module__`` starts with ``polars.`` for both
    ``pl.DataFrame`` and ``pl.LazyFrame``. Single source of truth — the gfql engine had this
    reimplemented in 5 places.

    Declared ``TypeGuard[PolarsFrame]`` rather than ``bool`` so the polars branch of an
    engine-dispatching helper actually narrows: callers pass a value declared ``DataFrameT``
    (pandas at checking time) and the guard is what proves the polars API is available inside
    the branch, with no ``cast`` at the call site. ``object`` (not ``Any``) as the parameter
    type is deliberate — it is the widest input a predicate can accept while still checking
    its own body."""
    return df is not None and "polars" in type(df).__module__


def is_cudf_series(series: object) -> "TypeGuard[cudf.Series]":
    """True if ``series`` is a cuDF ``Series``.

    The module check avoids importing the optional cuDF dependency for other engines;
    the exact ``isinstance`` check prevents look-alike classes from taking the cuDF path.
    """
    if series is None or "cudf" not in type(series).__module__:
        return False
    try:
        import cudf
    except ModuleNotFoundError as exc:
        if exc.name != "cudf":
            raise
        return False

    return isinstance(series, cudf.Series)


def ensure_eager_df(frame: "DataFrameT") -> "DataFrameT":
    """Materialize a lazy frame through its native collection protocol when present."""
    if is_polars_df(frame):
        import polars as pl
        if isinstance(frame, pl.LazyFrame):
            return frame.collect()
    return frame


def _is_arrow_convertible_series(series: object) -> "TypeGuard[ArrowConvertibleSeries]":
    """Runtime protocol check, imported lazily to keep Engine's import path acyclic."""
    from graphistry.compute.typing import ArrowConvertibleSeries

    return isinstance(series, ArrowConvertibleSeries)


def series_to_arrow(
    series: Union["SeriesT", "ArrowConvertibleSeries", "pa.Array", "pa.ChunkedArray"],
) -> Union["pa.Array", "pa.ChunkedArray"]:
    """Return an Arrow array for pandas, Polars, Arrow, or cuDF column data."""
    import pyarrow as pa

    if isinstance(series, (pa.Array, pa.ChunkedArray)):
        values = series
    elif _is_arrow_convertible_series(series):
        values = series.to_arrow()
        if not isinstance(values, (pa.Array, pa.ChunkedArray)):
            raise TypeError("series.to_arrow() must return a PyArrow Array or ChunkedArray")
    else:
        values = pa.array(series, from_pandas=True)
    return values.combine_chunks() if isinstance(values, pa.ChunkedArray) else values


def series_to_numpy(
    series: Union["SeriesT", "ArrowConvertibleSeries", "pa.Array", "pa.ChunkedArray"],
) -> np.ndarray:
    """Convert a pandas, Polars, Arrow, or cuDF series to a host NumPy array."""
    import numpy as np
    import pyarrow as pa

    if isinstance(series, (pa.Array, pa.ChunkedArray)):
        return np.asarray(series.to_numpy(zero_copy_only=False))
    if is_polars_series(series) or is_cudf_series(series) or isinstance(series, pd.Series):
        try:
            return np.asarray(series.to_numpy())
        except Exception:
            pass
    if _is_arrow_convertible_series(series):
        return np.asarray(series.to_arrow().to_numpy(zero_copy_only=False))
    return np.asarray(series)


FrameT = TypeVar("FrameT")


def is_dask_cudf_df(df: FrameT) -> bool:
    """Identify a dask-cuDF frame without importing its optional package."""
    module = getmodule(type(df))
    return module is not None and module.__name__.startswith('dask_cudf')


def is_cupy_array(array: object) -> "TypeGuard[cupy.ndarray]":
    """True if ``array`` is a CuPy array.

    The module check avoids importing the optional GPU dependency for other
    engines; the exact ``isinstance`` check rejects look-alikes.
    """
    if array is None or "cupy" not in type(array).__module__:
        return False
    import cupy

    return isinstance(array, cupy.ndarray)


def active_frames_are_polars(g: "Plottable") -> bool:
    """True if ``g``'s active table (nodes, else edges) is a polars frame."""
    if g._nodes is not None:
        return is_polars_df(g._nodes)
    return is_polars_df(g._edges)


def _polars_to_pandas_exact(df: "pl.DataFrame") -> pd.DataFrame:
    """Avoid float64 rounding of nullable 64-bit integers during Polars conversion."""
    import polars as pl

    out = df.to_pandas()
    repairs = {}
    for name, dtype in df.schema.items():
        if dtype not in (pl.Int64, pl.UInt64):
            continue
        col = df.get_column(name)
        if not col.null_count():
            continue
        low, high = col.min(), col.max()
        if (low is not None and low < -(2**53)) or (high is not None and high > 2**53):
            target_dtype = object if dtype == pl.Int64 else "UInt64"
            repairs[name] = pd.Series(col.to_list(), index=out.index, dtype=target_dtype)
    return out.assign(**repairs) if repairs else out


def _arrow_to_pandas_exact(df: "pa.Table") -> pd.DataFrame:
    """Avoid float64 rounding of nullable 64-bit integers during Arrow conversion."""
    import pyarrow as pa
    import pyarrow.compute as pc

    candidates = []
    for i, field in enumerate(df.schema):
        if not (pa.types.is_int64(field.type) or pa.types.is_uint64(field.type)):
            continue
        col = df.column(i)
        if col.null_count == 0 or col.null_count == len(col):
            continue
        candidates.append((i, field.type, col))

    out = df.to_pandas()
    if not candidates:
        return out

    index_fields = {name for name in (df.schema.pandas_metadata or {}).get("index_columns", []) if isinstance(name, str)}
    data_fields = [i for i, name in enumerate(df.column_names) if name not in index_fields]
    if len(data_fields) != out.shape[1]:
        return out
    frame_position = {field: position for position, field in enumerate(data_fields)}
    labels = out.columns
    for i, arrow_type, col in candidates:
        if i not in frame_position:
            continue
        bounds = pc.min_max(col).as_py()
        if not isinstance(bounds, dict):
            continue
        low, high = bounds.get("min"), bounds.get("max")
        if (low is not None and low < -(2**53)) or (high is not None and high > 2**53):
            target_dtype = pd.Int64Dtype() if pa.types.is_int64(arrow_type) else pd.UInt64Dtype()
            repaired = pd.Series(target_dtype.__from_arrow__(col), index=out.index)
            # Write by position: labels can repeat, and a label such as "self" is not a valid keyword.
            out.columns = pd.RangeIndex(len(labels))
            out[frame_position[i]] = repaired
            out.columns = labels
    return out


def df_to_engine(df, engine: Engine, *, validate: Optional[ValidationParam] = None, warn: bool = True):
    """Convert ``df`` to ``engine``'s frame type.

    ``validate``/``warn`` (see ``graphistry.models.types.ValidationParam``) control how
    mixed-type object columns that cannot go to Arrow are handled. ``validate=None``
    (default) means "use the engine's own default": cuDF defaults ``autofix`` (best-effort
    coerce mixed cols to string + warn, its shipped behavior), polars defaults ``strict``
    (parity-or-raise). ``strict``/``strict-fast`` raise ``ArrowConversionError`` (cuDF) or
    ``NotImplementedError`` (polars); ``autofix`` coerces + warns on both.
    """
    if engine == Engine.PANDAS:
        if isinstance(df, pd.DataFrame):
            return df
        if isinstance(df, pa.Table):
            return _arrow_to_pandas_exact(df)
        type_module = str(type(df).__module__)
        if 'pyspark' in type_module:
            from pyspark.sql import DataFrame as SparkDF
            if isinstance(df, SparkDF):
                return df.toPandas()
        # dask_cudf must be checked before dask: 'dask' appears in 'dask_cudf.core' so
        # reversing the order would incorrectly route dask_cudf frames into the dask branch.
        if 'dask_cudf' in type_module:
            import dask_cudf
            if isinstance(df, dask_cudf.DataFrame):
                return df.compute().to_pandas()
        if 'dask' in type_module:
            import dask.dataframe as dd
            if isinstance(df, dd.DataFrame):
                return df.compute()
        if 'cudf' in type_module:
            import cudf
            if isinstance(df, cudf.DataFrame):
                return df.to_pandas()
        if 'polars' in type_module:
            import polars as pl
            pd_pl_val: ValidationParam = 'strict' if validate is None else validate
            if isinstance(df, pl.LazyFrame):
                df = _collect_polars_lazy_validated(
                    df,
                    validate=pd_pl_val,
                    warn=warn,
                    raise_arrow_error=False,
                )
            if isinstance(df, pl.DataFrame):
                return _polars_to_pandas_exact(df)
        raise ValueError(f'Cannot convert type {type(df)} to pandas')
    elif engine == Engine.CUDF:
        import cudf
        if isinstance(df, cudf.DataFrame):
            return df
        # polars (host) -> Arrow -> cuDF: the mirror of the cuDF -> Arrow -> polars path
        # below — one native interchange, not the polars -> pandas -> cudf double-convert.
        # The pandas detour is lossy in this direction too (polars Int64-with-nulls ->
        # pandas float64+NaN, Boolean -> object), whereas Arrow preserves dtypes and nulls.
        if is_polars_df(df):
            import polars as pl
            cudf_val: ValidationParam = 'autofix' if validate is None else validate
            if isinstance(df, pl.LazyFrame):
                df = _collect_polars_lazy_validated(
                    df,
                    validate=cudf_val,
                    warn=warn,
                    raise_arrow_error=True,
                )
            if isinstance(df, pl.DataFrame):
                df = _coerce_polars_object_columns_for_engine(
                    df,
                    validate=cudf_val,
                    warn=warn,
                    raise_arrow_error=True,
                )
                arrow_tbl = _unify_arrow_table_dictionaries(df.to_arrow())
                return cudf.DataFrame.from_arrow(arrow_tbl)
        if not isinstance(df, pd.DataFrame):
            df = df_to_engine(df, Engine.PANDAS)
        return _cudf_from_pandas_best_effort(df, validate=validate, warn=warn)
    elif engine == Engine.DASK:
        import dask.dataframe as dd
        if isinstance(df, dd.DataFrame):
            return df
        if not isinstance(df, pd.DataFrame):
            df = df_to_engine(df, Engine.PANDAS)
        return dd.from_pandas(df, npartitions=1)
    elif engine in POLARS_ENGINES:
        import polars as pl
        # polars-engine-specific NaN->null coercion lives with the polars engine; local
        # import (lazy/... never imports Engine at module load -> no cycle)
        from graphistry.compute.gfql.lazy.engine.polars.nan_clean import _pl_nan_to_null
        pl_validate: ValidationParam = 'strict' if validate is None else validate
        if isinstance(df, pl.DataFrame):
            if engine == Engine.POLARS_GPU or validate is not None:
                df = _coerce_polars_object_columns_for_engine(
                    df,
                    validate=pl_validate,
                    warn=warn,
                    raise_arrow_error=False,
                )
            return _pl_nan_to_null(df)
        if isinstance(df, pl.LazyFrame):
            # Collect via the target-aware lazy collect so the executor knobs apply:
            # engine=POLARS_GPU collects on the cudf-polars GPU executor (gpu_executor()),
            # engine=POLARS honors cpu_streaming(). A bare df.collect() would materialize on
            # the CPU default executor and ignore both — the POLARS_ENGINES branch does not
            # otherwise distinguish POLARS from POLARS_GPU for a LazyFrame input. Function-local
            # import: lazy/__init__ imports no heavy deps and never imports Engine (no cycle).
            from graphistry.compute.gfql.lazy import target_mode, ExecutionTarget
            _tgt = ExecutionTarget.GPU if engine == Engine.POLARS_GPU else ExecutionTarget.CPU
            with target_mode(_tgt):
                collected = _collect_polars_lazy_validated(
                    df,
                    validate=pl_validate,
                    warn=warn,
                    raise_arrow_error=False,
                )
            if engine == Engine.POLARS_GPU or validate is not None:
                collected = _coerce_polars_object_columns_for_engine(
                    collected,
                    validate=pl_validate,
                    warn=warn,
                    raise_arrow_error=False,
                )
            return _pl_nan_to_null(collected)
        if isinstance(df, pa.Table):
            # ``pl.from_arrow`` is declared ``DataFrame | Series`` because polars cannot
            # overload it on the pyarrow input type (see polars/convert/general.py); a
            # ``pa.Table`` in always yields a DataFrame, so the Series arm is unreachable here.
            return _pl_nan_to_null(pl.from_arrow(_unify_arrow_table_dictionaries(df)))
        if isinstance(df, pd.DataFrame):
            return _pl_from_pandas(df, validate=pl_validate, warn=warn)
        # cuDF (device) -> Arrow -> polars: a single host copy via cuDF's native
        # interchange, not the cuDF -> pandas -> polars double-convert. Besides the
        # extra hop, the pandas detour is lossy (cuDF nullable Int64/boolean ->
        # pandas float+NaN/object), whereas Arrow preserves dtypes and nulls.
        # (Skipping the host round trip entirely for polars-gpu is a deeper
        # follow-up: cudf_polars still ingests a host polars frame today.)
        if 'cudf' in str(type(df).__module__):
            import cudf
            if isinstance(df, cudf.DataFrame):
                # see the pa.Table branch above for the from_arrow union
                return _pl_nan_to_null(pl.from_arrow(df.to_arrow(preserve_index=False)))
        # dask/spark and anything else: route through pandas
        return _pl_from_pandas(df_to_engine(df, Engine.PANDAS), validate=pl_validate, warn=warn)
    raise ValueError(f'Only engines pandas/cudf/dask/polars supported, got: {engine}')


def graph_frames_to_engine(g: "Plottable", engine: Engine) -> "Plottable":
    """Return ``g`` with its node and edge frames converted to ``engine``, keeping bindings."""
    out = g
    if g._nodes is not None:
        out = out.nodes(df_to_engine(g._nodes, engine), g._node)
    if g._edges is not None:
        out = out.edges(df_to_engine(g._edges, engine), g._source, g._destination, edge=g._edge)
    return out


def _unify_arrow_table_dictionaries(table: pa.Table) -> pa.Table:
    """Unify multi-chunk dictionary columns so Arrow IPC file writers and cuDF succeed."""
    if not any(
        isinstance(field.type, pa.DictionaryType) and table.column(i).num_chunks > 1
        for i, field in enumerate(table.schema)
    ):
        return table
    try:
        return table.unify_dictionaries()
    except (pa.lib.ArrowInvalid, pa.lib.ArrowNotImplementedError):
        narrow_idx_types = (pa.int8(), pa.int16(), pa.uint8(), pa.uint16())
        rebuilt_cols: List[pa.ChunkedArray] = []
        for i, field in enumerate(table.schema):
            col = table.column(i)
            field_type = field.type
            if isinstance(field_type, pa.DictionaryType) and col.num_chunks > 1:
                idx_type = (
                    pa.int32()
                    if field_type.index_type in narrow_idx_types
                    else field_type.index_type
                )
                val_type_str = str(field_type.value_type)
                val_type = (
                    pa.large_string()
                    if val_type_str == "string_view"
                    else pa.large_binary()
                    if val_type_str == "binary_view"
                    else field_type.value_type
                )
                target_type = pa.dictionary(idx_type, val_type, ordered=field_type.ordered)
                chunks = [
                    pa.DictionaryArray.from_arrays(
                        chunk.indices.cast(idx_type) if idx_type != field_type.index_type else chunk.indices,
                        chunk.dictionary.cast(val_type) if val_type != field_type.value_type else chunk.dictionary,
                        ordered=field_type.ordered,
                    )
                    for chunk in col.chunks
                    if isinstance(chunk, pa.DictionaryArray)
                ]
                rebuilt_cols.append(pa.chunked_array(chunks, type=target_type))
            else:
                rebuilt_cols.append(col)
        return pa.Table.from_arrays(rebuilt_cols, names=table.column_names).unify_dictionaries()


_JsonVal = Union[str, int, float, bool, None, Dict[str, "_JsonVal"], List["_JsonVal"]]


def _extract_scan_path_str(item: _JsonVal) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, Mapping):
        for key in ("inner", "Local", "Cloud", "path", "uri"):
            if key in item:
                found = _extract_scan_path_str(item[key])
                if found:
                    return found
        if len(item) == 1:
            return _extract_scan_path_str(next(iter(item.values())))
    return ""


def _parquet_paths_from_scan_dict(scan_dict: Mapping[str, _JsonVal]) -> List[str]:
    import glob as _glob

    scan_type = scan_dict.get("scan_type")
    if not (
        scan_type == "Parquet"
        or (isinstance(scan_type, Mapping) and "Parquet" in scan_type)
    ):
        return []
    sources = scan_dict.get("sources")
    raw_paths = (
        sources.get("Paths")
        if isinstance(sources, Mapping)
        else sources
        if isinstance(sources, list)
        else scan_dict.get("paths")
    )
    if not isinstance(raw_paths, list):
        return []
    usa = scan_dict.get("unified_scan_args") or scan_dict.get("file_options")
    expand_globs = not (isinstance(usa, Mapping) and usa.get("glob") is False)
    resolved: List[str] = []
    for item in raw_paths:
        p_str = _extract_scan_path_str(item)
        if not p_str:
            continue
        if expand_globs and _glob.has_magic(p_str):
            resolved.extend(sorted(_glob.glob(p_str)))
        else:
            resolved.append(p_str)
    return resolved


def _find_mismatched_parquet_columns(
    paths: List[str], exc: Optional[Exception] = None
) -> List[str]:
    import polars as pl
    import re

    bad: List[str] = []
    if exc is not None:
        msg = str(exc)
        for pat in (
            r"data type mismatch for column (.*?): incoming:",
            r"column\s+[`'\"]?([A-Za-z0-9_.-]+)[`'\"]?",
            r"field\s+named\s+[`'\"]?([A-Za-z0-9_.-]+)[`'\"]?",
        ):
            match = re.search(pat, msg)
            if match:
                col_name = match.group(1).strip().strip("`'\"")
                if col_name and col_name not in bad:
                    bad.append(col_name)
    if len(paths) < 2:
        return bad
    try:
        schemas = [pl.scan_parquet(p).collect_schema() for p in paths]
    except Exception:
        return bad
    for name in schemas[0].names():
        if name in bad or not all(name in sc for sc in schemas):
            continue
        first_dt = schemas[0][name]
        if any(sc[name] != first_dt for sc in schemas[1:]):
            bad.append(name)
    return bad


def _local_parquet_parts(directory: str) -> List[str]:
    from glob import has_magic
    from pathlib import Path

    if "://" in directory or has_magic(directory):
        return []
    root = Path(directory)
    if root.is_symlink() or not root.is_dir():
        return []
    parts: List[str] = []
    pending = [root]
    while pending:
        for child in pending.pop().iterdir():
            if child.is_symlink() or child.name.startswith(".") or has_magic(child.name):
                return []
            if child.is_dir():
                pending.append(child)
            elif child.is_file() and child.suffix == ".parquet":
                parts.append(str(child))
            else:
                return []
    return sorted(parts)


def _rewrite_parquet_scans_in_lazyframe(
    lf: "pl.LazyFrame",
    exc: Optional[Exception] = None,
    *,
    dictionaries_as_strings: bool = False,
) -> Tuple[Optional["pl.LazyFrame"], List[str]]:
    """Rewrite mismatched Parquet scans to read offending columns as strings.

    ``dictionaries_as_strings`` declares dictionary columns as String in the scan schema itself,
    because cudf-polars rejects any plan node carrying Categorical/Enum, even one that is cast
    next. Homogeneous Enums are only declared so for a bare scan: later operators may depend on
    their category order, which strings do not keep."""
    import io
    import json
    import polars as pl

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = json.loads(lf.serialize(format="json"))
    except Exception:
        return None, _find_mismatched_parquet_columns([], exc)

    all_bad: List[str] = []
    rewritten_any = False
    is_bare_scan = isinstance(tree, dict) and "Scan" in tree

    def _transform_scan(scan_sub: Mapping[str, _JsonVal]) -> Optional[Dict[str, _JsonVal]]:
        nonlocal rewritten_any
        paths = _parquet_paths_from_scan_dict(scan_sub)
        usa = scan_sub.get("unified_scan_args") or scan_sub.get("file_options")
        directory = False
        if (
            len(paths) == 1 and isinstance(usa, Mapping)
            and not usa.get("hidden_file_prefix") and not usa.get("deletion_files")
        ):
            try:
                parts = _local_parquet_parts(paths[0])
            except OSError:
                return None
            if parts:
                paths = parts
                directory = True
        if len(paths) < 2:
            return None
        scan_bad = _find_mismatched_parquet_columns(paths, exc)
        if not scan_bad:
            return None
        scan_slice: Optional[Tuple[int, int]] = None
        # The scan limit applies across files, before downstream filters.
        pre_slice = usa.get("pre_slice") if isinstance(usa, Mapping) else None
        if pre_slice is not None:
            positive = pre_slice.get("Positive") if isinstance(pre_slice, Mapping) else None
            if not isinstance(positive, Mapping):
                raise ValueError("Cannot preserve this Parquet scan slice during categorical conversion")
            offset, length = positive.get("offset"), positive.get("len")
            if not isinstance(offset, int) or not isinstance(length, int) or min(offset, length) < 0:
                raise ValueError("Invalid Parquet scan slice during categorical conversion")
            scan_slice = (offset, length)
            # Files beyond the scan limit must not widen numeric values to strings.
            from pathlib import Path
            if offset == 0 and all(Path(path).is_file() for path in paths):
                import pyarrow.parquet as pq
                remaining = length
                for stop, path in enumerate(paths[:-1], 1):
                    remaining -= pq.read_metadata(path).num_rows
                    if remaining <= 0:
                        paths = paths[:stop]
                        scan_bad = _find_mismatched_parquet_columns(paths)
                        break
        for col_name in scan_bad:
            if col_name not in all_bad:
                all_bad.append(col_name)
        inc_fp: Optional[str] = None
        row_idx_name: Optional[str] = None
        row_idx_offset = 0
        if isinstance(usa, Mapping):
            if isinstance(usa.get("include_file_paths"), str):
                inc_fp = str(usa["include_file_paths"])
            ri = usa.get("row_index")
            if isinstance(ri, Mapping) and isinstance(ri.get("name"), str):
                row_idx_name = str(ri["name"])
                ri_off = ri.get("offset")
                if isinstance(ri_off, int) and not isinstance(ri_off, bool):
                    row_idx_offset = ri_off

        hive_options = usa.get("hive_options") if isinstance(usa, Mapping) else None
        hive_flag = hive_options.get("enabled") if isinstance(hive_options, Mapping) else None
        hive = hive_flag is True or (directory and hive_flag is None)
        hive_schema = None
        if hive:
            # Resolve partition types once across the original scan, including user overrides.
            raw_scan = json.dumps({"Scan": scan_sub})
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                original = pl.LazyFrame.deserialize(io.StringIO(raw_scan), format="json")
            physical_names = set(pl.read_parquet_schema(paths[0]))
            hive_schema = {
                name: dtype for name, dtype in original.collect_schema().items()
                if name not in physical_names and name not in (inc_fp, row_idx_name)
            } or None
        bad_set = set(scan_bad)
        frames: List[pl.LazyFrame] = []
        for p in paths:
            part_lf = pl.scan_parquet(p, hive_partitioning=hive, hive_schema=hive_schema, include_file_paths=inc_fp)
            part_schema = part_lf.collect_schema()
            if dictionaries_as_strings:
                physical = pl.read_parquet_schema(p) if hive else {}
                file_schema = {
                    c: pl.String()
                    if dt == pl.Categorical or (dt == pl.Enum and (c in bad_set or is_bare_scan))
                    else dt
                    for c, dt in part_schema.items()
                    if c != inc_fp and (not hive or c in physical)
                }
                part_lf = pl.scan_parquet(p, hive_partitioning=hive, hive_schema=hive_schema, include_file_paths=inc_fp, schema=file_schema)
                part_schema = part_lf.collect_schema()
            cast_exprs = [
                pl.col(c).cast(pl.String)
                for c, dt in part_schema.items()
                if c in bad_set and dt != pl.String
            ]
            frames.append(part_lf.with_columns(cast_exprs) if cast_exprs else part_lf)

        merged_lf = pl.concat(frames, how="vertical_relaxed")
        if row_idx_name is not None:
            merged_lf = merged_lf.with_row_index(name=row_idx_name, offset=row_idx_offset)
        if scan_slice is not None:
            merged_lf = merged_lf.slice(*scan_slice)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            repl_obj = json.loads(merged_lf.serialize(format="json"))
        if isinstance(repl_obj, dict):
            rewritten_any = True
            return repl_obj
        return None

    def _walk(node: _JsonVal) -> _JsonVal:
        if isinstance(node, dict):
            scan_inner = node.get("Scan")
            if len(node) == 1 and isinstance(scan_inner, Mapping):
                repl = _transform_scan(scan_inner)
                if repl is not None:
                    return repl
            return {k: _walk(v) for k, v in node.items()}
        if isinstance(node, list):
            return [_walk(v) for v in node]
        return node

    new_tree = _walk(tree)
    if not rewritten_any:
        return None, all_bad
    payload = json.dumps(new_tree)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            rebuilt = pl.LazyFrame.deserialize(io.StringIO(payload), format="json")
        except (TypeError, ValueError, pl.exceptions.PolarsError):
            rebuilt = pl.LazyFrame.deserialize(io.BytesIO(payload.encode("utf-8")), format="json")
    return rebuilt, all_bad


def _collect_polars_lazy_validated(
    lf: "pl.LazyFrame",
    *,
    validate: ValidationParam = "autofix",
    warn: bool = True,
    raise_arrow_error: bool = True,
) -> "pl.DataFrame":
    """Collect a Polars LazyFrame on the active target, handling mismatched Parquet dictionaries.

    On the GPU target, autofix re-collects on the GPU engine too; only the String -> Categorical/Enum
    restore of homogeneous result columns runs on host, as cudf-polars has no such dtypes."""
    import polars as pl
    from graphistry.compute.gfql.lazy import ExecutionTarget, active_target, collect as _lazy_collect
    from graphistry.validate.common import normalize_validation_params

    validate_mode, should_warn = normalize_validation_params(validate, warn)
    on_gpu = active_target() == ExecutionTarget.GPU
    # collect() reports every GPU failure as NotImplementedError.
    handled = (NotImplementedError,) if on_gpu else (pl.exceptions.SchemaError, pl.exceptions.ComputeError)
    try:
        return _lazy_collect(lf)
    except handled as exc:
        # GPU errors describe the plan, not a column, so name columns from file schemas alone.
        rebuilt_lf, bad = _rewrite_parquet_scans_in_lazyframe(lf, None if on_gpu else exc)
        if not bad:
            if rebuilt_lf is not None:
                return _lazy_collect(rebuilt_lf)
            raise
        if validate_mode in ("strict", "strict-fast") or rebuilt_lf is None:
            if raise_arrow_error:
                from graphistry.exceptions import ArrowConversionError
                raise ArrowConversionError(columns=bad, original_error=exc) from exc
            raise NotImplementedError(
                f"engine='polars' cannot represent a heterogeneous/mixed-type column "
                f"(mixed-type column(s): {bad}); use engine='pandas', or validate='autofix' to coerce to string"
            ) from exc

        if on_gpu:
            gpu_lf, _ = _rewrite_parquet_scans_in_lazyframe(lf, dictionaries_as_strings=True)
            if gpu_lf is None:
                raise
            out = _lazy_collect(gpu_lf)
            restore = [
                pl.col(name).cast(dt)
                for name, dt in rebuilt_lf.collect_schema().items()
                if dt in (pl.Categorical, pl.Enum) and out.schema[name] == pl.String
            ]
            out = out.with_columns(restore) if restore else out
        else:
            out = _lazy_collect(rebuilt_lf)
        if should_warn:
            warnings.warn(
                f"Coerced mixed-type columns to string for Arrow conversion: {bad}. "
                "Convert explicitly before plot() for better control.",
                RuntimeWarning,
            )
        return out


def _coerce_polars_object_columns_for_engine(
    df: "pl.DataFrame",
    *,
    validate: ValidationParam = "autofix",
    warn: bool = True,
    raise_arrow_error: bool = True,
) -> "pl.DataFrame":
    """Validate or coerce ``pl.Object`` columns so Arrow/GPU conversion never leaks raw pointers."""
    import polars as pl
    from graphistry.validate.common import normalize_validation_params

    obj_cols = [name for name, dt in df.schema.items() if dt == pl.Object]
    if not obj_cols:
        return df

    validate_mode, should_warn = normalize_validation_params(validate, warn)
    bad_cols: List[str] = []
    clean_replacements: List[pl.Series] = []
    first_err: Optional[Exception] = None

    for col in obj_cols:
        vals = df[col].to_list()
        try:
            arr = pa.array(vals)
            clean_replacements.append(pl.Series(col, pl.from_arrow(arr)))
        except (pa.lib.ArrowTypeError, pa.lib.ArrowInvalid, TypeError, ValueError) as exc:
            if first_err is None:
                first_err = exc
            bad_cols.append(col)

    if bad_cols:
        if validate_mode in ("strict", "strict-fast"):
            err = first_err if first_err is not None else TypeError(f"Mixed types in {bad_cols}")
            if raise_arrow_error:
                from graphistry.exceptions import ArrowConversionError
                raise ArrowConversionError(columns=bad_cols, original_error=err) from err
            raise NotImplementedError(
                f"engine='polars' cannot represent a heterogeneous/mixed-type column "
                f"(mixed-type column(s): {bad_cols}); use engine='pandas', or validate='autofix' to coerce to string"
            ) from err

        for col in bad_cols:
            str_vals = [
                None if v is None or (isinstance(v, float) and v != v) else str(v)
                for v in df[col].to_list()
            ]
            clean_replacements.append(pl.Series(col, str_vals, dtype=pl.String))
        if should_warn:
            warnings.warn(
                f"Coerced mixed-type columns to string for Arrow conversion: {bad_cols}. "
                "Convert explicitly before plot() for better control.",
                RuntimeWarning,
            )

    return df.with_columns(clean_replacements) if clean_replacements else df


def _mixed_type_object_columns(df: pd.DataFrame) -> List[str]:
    """Object or categorical columns holding >1 Python scalar type among non-null values.

    Cypher properties and pandas Categoricals can hold heterogeneous scalar types
    (e.g. ``int`` and ``str`` together); polars/Arrow/cuDF cannot represent that in
    one column or dictionary. Used to name the offender in strict/autofix paths."""
    bad: List[str] = []
    for col in df.columns:
        series = df[col]
        if not isinstance(series, pd.Series):
            continue
        dtype = series.dtype
        dtype_str = str(dtype)
        if isinstance(dtype, pd.CategoricalDtype) or dtype_str == "category":
            try:
                pa.array(series, from_pandas=True)
            except (pa.lib.ArrowTypeError, pa.lib.ArrowInvalid, TypeError, ValueError):
                bad.append(str(col))
            continue
        if dtype_str != "object":
            continue
        types = set()
        for value in series.to_numpy():
            if value is None or (isinstance(value, float) and value != value):  # None / NaN
                continue
            types.add(type(value))
            if len(types) > 1:
                bad.append(str(col))
                break
    return bad


def _pl_from_pandas(df, *, validate: ValidationParam = 'strict', warn: bool = True):
    """``pl.from_pandas`` participating in the repo-wide ``validate``/``warn`` convention.

    Polars/Arrow cannot represent a mixed-type (e.g. int+str) object column, which
    pandas allows for dynamically-typed Cypher properties. This mirrors the plot()/
    upload() ``validate`` knob (``graphistry.models.types.ValidationParam``), but —
    unlike the display/upload boundary, which defaults ``autofix`` — the compute path
    defaults ``strict``: silently string-coercing a mixed column diverges from the
    pandas oracle (pandas keeps it ``object`` + Python-compares), a wrong-answer risk.
    So parity-or-raise is the safe default; ``autofix`` is an explicit opt-in.

    - ``strict``/``strict-fast`` (default): raise ``NotImplementedError`` (use
      ``engine='pandas'``, or ``validate='autofix'`` to coerce), instead of surfacing a
      cryptic ``pyarrow.lib.ArrowInvalid`` from deep inside construction.
    - ``autofix`` (or ``validate=False``): coerce the offending mixed-type object
      column(s) to string and, if ``warn``, emit a ``RuntimeWarning`` — matching
      ``_cudf_from_pandas_best_effort``.
    """
    import polars as pl
    from graphistry.validate.common import normalize_validation_params
    validate_mode, warn = normalize_validation_params(validate, warn)
    try:
        return pl.from_pandas(df)
    except Exception as e:
        bad = _mixed_type_object_columns(df)
        if validate_mode == 'autofix' and bad:
            fixed = df.copy()
            for col in bad:
                if isinstance(fixed[col].dtype, pd.CategoricalDtype):
                    fixed[col] = fixed[col].astype(object)
            fixed = fixed.astype({col: 'string' for col in bad})
            try:
                out = pl.from_pandas(fixed)
            except Exception:
                out = None
            if out is not None:
                if warn:
                    warnings.warn(
                        "engine='polars': coerced mixed-type column(s) to string for "
                        f"Arrow conversion: {bad}. Convert explicitly or use "
                        "engine='pandas' for control.",
                        RuntimeWarning,
                    )
                return out
        hint = f" (mixed-type column(s): {bad})" if bad else ""
        raise NotImplementedError(
            "engine='polars' cannot represent a heterogeneous/mixed-type column"
            f"{hint}; use engine='pandas', or validate='autofix' to coerce to string"
        ) from e

def _pl_concat(frames, *, ignore_index: bool = True, sort: bool = False, **_kw):
    """pandas/cudf-signature-compatible row concat for polars.

    polars has no row index and no ``sort`` kwarg; ``ignore_index``/``sort`` are
    accepted-and-ignored so generic call sites (hop/chain) work unchanged.
    ``vertical_relaxed`` aligns to a common supertype like pandas does for
    mixed-but-compatible column dtypes.
    """
    import polars as pl
    frames = list(frames)
    if len(frames) == 0:
        return pl.DataFrame()
    if len(frames) == 1:
        return frames[0]
    if isinstance(frames[0], pl.Series):
        # Series concat only supports the default vertical strategy.
        return pl.concat(frames)
    try:
        # Lazy inputs stay unresolved here: resolving the schema per concat costs planning time.
        return pl.concat(frames, how="vertical_relaxed")
    except pl.exceptions.SchemaError:
        schemas = [fr.collect_schema() for fr in frames]
        all_cols: List[str] = []
        for sc in schemas:
            for col in sc.names():
                if col not in all_cols:
                    all_cols.append(col)
        all_string_cat_cols = set()
        cat_to_string_cols = set()
        for col in all_cols:
            present = [sc[col] for sc in schemas if col in sc]
            if len(present) < 2 or all(dt == present[0] for dt in present[1:]):
                continue
            has_cat_or_enum = any(
                dt == pl.Categorical or isinstance(dt, (pl.Categorical, pl.Enum))
                for dt in present
            )
            if not has_cat_or_enum:
                continue
            all_string_like = all(
                dt in (pl.String, pl.Categorical, pl.Null)
                or isinstance(dt, (pl.Categorical, pl.Enum))
                for dt in present
            )
            if all_string_like:
                all_string_cat_cols.add(col)
            elif not any(dt.is_nested() for dt in present):
                cat_to_string_cols.add(col)
        if not all_string_cat_cols and not cat_to_string_cols:
            raise
        aligned = []
        for fr, sc in zip(frames, schemas):
            exprs = []
            for col in sc.names():
                dt = sc[col]
                if col in all_string_cat_cols:
                    exprs.append(pl.col(col).cast(pl.Categorical))
                elif col in cat_to_string_cols and dt != pl.String:
                    exprs.append(pl.col(col).cast(pl.String))
            aligned.append(fr.with_columns(exprs) if exprs else fr)
        return pl.concat(aligned, how="vertical_relaxed")


def df_concat(engine: Engine):
    if engine == Engine.PANDAS:
        return pd.concat
    elif engine == Engine.CUDF:
        import cudf
        return cudf.concat
    elif engine in POLARS_ENGINES:
        return _pl_concat
    elif engine == Engine.DASK:
        raise NotImplementedError("DASK is an input format, not a compute engine — use engine='auto' or engine='pandas'")
    raise ValueError(f'Only engines pandas/cudf/polars supported, got: {engine}')


def align_shared_column_dtypes(
    reference: DataframeLike,
    candidate: DataframeLike,
) -> DataframeLike:
    """
    Coerce shared columns on ``candidate`` to the dtypes already used by
    ``reference`` when both frames are on the same engine.

    cuDF row-wise concat is stricter than pandas about shared-column dtype
    mismatches, so endpoint rows synthesized from edges need to inherit the
    node table schema before concatenation.
    """

    if reference is None or candidate is None:
        return candidate

    reference_engine = resolve_engine(EngineAbstract.AUTO, reference)
    candidate_engine = resolve_engine(EngineAbstract.AUTO, candidate)
    if candidate_engine != reference_engine:
        candidate = df_to_engine(candidate, reference_engine)

    # Batched assign on an owned result: column-writes into ``candidate`` would
    # mutate the caller's frame (bound-frame immutability contract).
    coerced = {}
    for col in (c for c in candidate.columns if c in reference.columns):
        ref_dtype = getattr(reference[col], "dtype", None)
        cand_dtype = getattr(candidate[col], "dtype", None)
        if ref_dtype is None or cand_dtype is None or str(ref_dtype) == str(cand_dtype):
            continue
        try:
            coerced[col] = candidate[col].astype(ref_dtype)
        except Exception:
            pass
    return candidate.assign(**coerced) if coerced else candidate


def safe_row_concat(
    frames: List[DataframeLike],
    *,
    ignore_index: bool = True,
    sort: bool = False,
) -> DataframeLike:
    """
    Concatenate row-wise while preserving the first frame's engine when cuDF
    refuses mixed/missing-column schemas that pandas accepts.
    """

    if len(frames) == 0:
        return pd.DataFrame()
    if len(frames) == 1:
        return frames[0]

    engine_concrete = resolve_engine(EngineAbstract.AUTO, frames[0])
    concat_fn = df_concat(engine_concrete)
    try:
        return concat_fn(frames, ignore_index=ignore_index, sort=sort)
    except Exception:
        if engine_concrete != Engine.CUDF:
            raise
        pandas_frames = [df_to_engine(frame, Engine.PANDAS) for frame in frames]
        pandas_result = pd.concat(pandas_frames, ignore_index=ignore_index, sort=sort)
        return df_to_engine(pandas_result, Engine.CUDF)

def df_cons(engine: Engine):
    if engine == Engine.PANDAS:
        return pd.DataFrame
    elif engine == Engine.CUDF:
        import cudf
        return cudf.DataFrame
    elif engine in POLARS_ENGINES:
        import polars as pl
        return pl.DataFrame
    raise ValueError(f'Only engines pandas/cudf/polars supported, got: {engine}')


def df_unique(df, engine: Engine):
    """Row-dedupe keeping first occurrence, engine-aware.

    pandas/cuDF use ``drop_duplicates``; polars uses ``unique(maintain_order=True)``
    (``maintain_order`` matches ``drop_duplicates(keep='first')`` — same convention as
    ``compute/gfql/row/frame_ops.distinct``). Avoids calling the pandas-only
    ``drop_duplicates`` on a polars frame (the UNION DISTINCT crash)."""
    if engine in POLARS_ENGINES:
        return df.unique(maintain_order=True)
    return df.drop_duplicates(ignore_index=True)

def s_cons(engine: Engine):
    if engine == Engine.PANDAS:
        return pd.Series
    elif engine == Engine.CUDF:
        import cudf
        return cudf.Series
    elif engine in POLARS_ENGINES:
        import polars as pl
        return pl.Series
    raise ValueError(f'Only engines pandas/cudf/polars supported, got: {engine}')

def s_sqrt(engine: Engine):
    if engine == Engine.PANDAS:
        import numpy as np
        return np.sqrt
    elif engine == Engine.CUDF:
        import cupy as cp
        return cp.sqrt
    raise ValueError(f'Only engines pandas/cudf supported, got: {engine}')

def s_arange(engine: Engine):
    if engine == Engine.PANDAS:
        import numpy as np
        return np.arange
    elif engine == Engine.CUDF:
        import cupy as cp
        return cp.arange
    raise ValueError(f'Only engines pandas/cudf supported, got: {engine}')

def s_full(engine: Engine):
    if engine == Engine.PANDAS:
        import numpy as np
        return np.full
    elif engine == Engine.CUDF:
        import cupy as cp
        return cp.full
    raise ValueError(f'Only engines pandas/cudf supported, got: {engine}')

def s_pi(engine: Engine):
    if engine == Engine.PANDAS:
        import numpy as np
        return np.pi
    elif engine == Engine.CUDF:
        import cupy as cp
        return cp.pi
    raise ValueError(f'Only engines pandas/cudf supported, got: {engine}')

def s_concatenate(engine: Engine):
    if engine == Engine.PANDAS:
        import numpy as np
        return np.concatenate
    elif engine == Engine.CUDF:
        import cupy as cp
        return cp.concatenate
    raise ValueError(f'Only engines pandas/cudf supported, got: {engine}')

def s_sin(engine: Engine):
    if engine == Engine.PANDAS:
        import numpy as np
        return np.sin
    elif engine == Engine.CUDF:
        import cupy as cp
        return cp.sin
    raise ValueError(f'Only engines pandas/cudf supported, got: {engine}')

def s_cos(engine: Engine):
    if engine == Engine.PANDAS:
        import numpy as np
        return np.cos
    elif engine == Engine.CUDF:
        import cupy as cp
        return cp.cos
    raise ValueError(f'Only engines pandas/cudf supported, got: {engine}')

def s_series(engine: Engine):
    if engine == Engine.PANDAS:
        return pd.Series
    elif engine == Engine.CUDF:
        import cudf
        return cudf.Series
    raise ValueError(f'Only engines pandas/cudf supported, got: {engine}')

def s_minimum(engine: Engine):
    if engine == Engine.PANDAS:
        return np.minimum
    elif engine == Engine.CUDF:
        import cupy as cp
        return cp.minimum
    raise ValueError(f'Only engines pandas/cudf supported, got: {engine}')

def s_floor(engine: Engine):
    if engine == Engine.PANDAS:
        import numpy as np
        return np.floor
    elif engine == Engine.CUDF:
        import cupy as cp
        return cp.floor
    else:
        raise ValueError(f'Only engines pandas/cudf supported, got: {engine}')

def s_cumsum(engine: Engine):
    if engine == Engine.PANDAS:
        return lambda x: x.cumsum()
    elif engine == Engine.CUDF:
        return lambda x: x.cumsum()
    else:
        raise ValueError(f'Only engines pandas/cudf supported, got: {engine}')

def s_isna(engine: Engine):
    if engine == Engine.PANDAS:
        return pd.isna
    elif engine == Engine.CUDF:
        import cudf
        return lambda x: x.isnull()
    else:
        raise ValueError(f'Only engines pandas/cudf supported, got: {engine}')

def s_maximum(engine: Engine):
    if engine == Engine.PANDAS:
        return np.maximum
    elif engine == Engine.CUDF:
        import cupy as cp
        return cp.maximum
    raise ValueError(f'Only engines pandas/cudf supported, got: {engine}')


def s_to_numeric(engine: Engine):
    """Return engine-appropriate to_numeric function."""
    if engine == Engine.PANDAS:
        return pd.to_numeric
    elif engine == Engine.CUDF:
        import cudf
        return cudf.to_numeric
    raise ValueError(f'Only engines pandas/cudf supported, got: {engine}')


def s_na(engine: Engine):
    """Return engine-appropriate NA/null value for DataFrame assignment."""
    if engine == Engine.PANDAS:
        return pd.NA
    elif engine == Engine.CUDF:
        # cuDF doesn't have pd.NA; None works for both but explicit is clearer
        return None
    raise ValueError(f'Only engines pandas/cudf supported, got: {engine}. DASK is an input format — coerce to pandas/cudf first.')


def safe_map_series(series: DataframeLike, mapping: Union[dict, pd.Series, DataframeLike]) -> DataframeLike:
    """Map a Series through a dict-like mapping, safe for cudf.

    cudf Series.map(dict/Series) and Series.to_pandas() both trigger numba JIT
    (via numba_cuda.as_cuda_array) which SIGSEGVs on RAPIDS 25.02.
    For cudf, use a merge-based lookup that stays on GPU; to_arrow() transfers
    only the mapping (small) without the numba path.
    For pandas, use native .map().
    """
    try:
        import cudf
    except Exception:
        cudf = None
    if cudf is not None and isinstance(series, cudf.Series):
        if isinstance(mapping, dict):
            lookup = cudf.DataFrame({"__key__": list(mapping.keys()), "__val__": list(mapping.values())})
        elif isinstance(mapping, pd.Series):
            lookup = cudf.DataFrame({"__key__": mapping.index.tolist(), "__val__": mapping.values.tolist()})
        elif isinstance(mapping, cudf.Series):
            # to_arrow() avoids the numba SIGSEGV path (to_pandas() → numba_cuda.as_cuda_array)
            lookup = cudf.DataFrame({"__key__": mapping.index.to_arrow().to_pylist(), "__val__": mapping.to_arrow().to_pylist()})
        else:
            mapping_pd = mapping.to_pandas() if hasattr(mapping, "to_pandas") else mapping
            result_pd = series.to_pandas().map(mapping_pd)
            return cudf.Series(result_pd, index=series.index)
        lookup = lookup.drop_duplicates(subset=["__key__"], keep="last")
        # Left merge preserves left row order in cudf; no sort needed.
        left = cudf.DataFrame({"__key__": series})
        result = left.merge(lookup, on="__key__", how="left")["__val__"].reset_index(drop=True)
        result.index = series.index
        return result
    return series.map(mapping)


# DataFrame type coercion primitives
# See issue #784: https://github.com/graphistry/pygraphistry/issues/784

def safe_concat(
    dfs: List[DataframeLike],
    engine: Union[Engine, EngineAbstract] = EngineAbstract.AUTO,
    ignore_index: bool = False,
    sort: bool = False
) -> DataframeLike:
    """
    Engine-aware DataFrame concatenation with automatic type conversion.

    Handles mixed pandas/cuDF DataFrames by converting all to the target engine
    before concatenation. Prevents TypeErrors from direct pandas/cuDF mixing.

    Args:
        dfs: List of DataFrames to concatenate (pandas or cuDF)
        engine: Target engine for result ('auto', 'pandas', or 'cudf')
               If 'auto', uses first DataFrame's type
        ignore_index: If True, do not use index values on concatenation axis
        sort: Sort non-concatenation axis if not already aligned

    Returns:
        Concatenated DataFrame in target engine type

    Raises:
        ValueError: If dfs is empty and engine is AUTO

    Examples:
        >>> import pandas as pd
        >>> from graphistry.Engine import EngineAbstract, safe_concat
        >>>
        >>> df1 = pd.DataFrame({'a': [1, 2]})
        >>> df2 = pd.DataFrame({'a': [3, 4]})
        >>> result = safe_concat([df1, df2], engine=EngineAbstract.PANDAS)
        >>> len(result)
        4

        >>> # With cuDF (if available)
        >>> import cudf
        >>> pdf = pd.DataFrame({'a': [1, 2]})
        >>> gdf = cudf.DataFrame({'a': [3, 4]})
        >>> # safe_concat handles mixed types - converts to target engine
        >>> result = safe_concat([pdf, gdf], engine=EngineAbstract.CUDF)
        >>> isinstance(result, cudf.DataFrame)
        True
    """
    # Handle empty list
    if len(dfs) == 0:
        if engine == EngineAbstract.AUTO:
            raise ValueError("Cannot infer engine from empty list - specify engine explicitly")
        # Return empty DataFrame of target type
        if isinstance(engine, EngineAbstract):
            engine_val = Engine(engine.value) if engine != EngineAbstract.AUTO else Engine.PANDAS
        else:
            engine_val = engine
        if engine_val == Engine.PANDAS:
            return pd.DataFrame()
        elif engine_val == Engine.CUDF:
            import cudf
            return cudf.DataFrame()
        else:
            raise ValueError(f"Unknown engine: {engine_val}")

    # Resolve target engine
    if isinstance(engine, str):
        engine = EngineAbstract(engine)

    engine_concrete: Engine
    if engine == EngineAbstract.AUTO:
        # Use first DataFrame's engine
        engine_concrete = resolve_engine(EngineAbstract.AUTO, dfs[0])
    else:
        engine_concrete = Engine(engine.value)

    # Convert all DataFrames to target engine
    converted_dfs: List[DataframeLike] = []
    for i, df in enumerate(dfs):
        df_engine = resolve_engine(EngineAbstract.AUTO, df)
        if df_engine != engine_concrete:
            # Type mismatch - convert to target engine
            converted_df = df_to_engine(df, engine_concrete)
            converted_dfs.append(converted_df)
        else:
            converted_dfs.append(df)

    # Use engine-specific concat
    concat_fn = df_concat(engine_concrete)
    result = concat_fn(converted_dfs, ignore_index=ignore_index, sort=sort)

    return result


def safe_merge(
    left: DataframeLike,
    right: DataframeLike,
    on: Optional[Union[str, List[str]]] = None,
    left_on: Optional[Union[str, List[str]]] = None,
    right_on: Optional[Union[str, List[str]]] = None,
    how: Literal['left', 'right', 'outer', 'inner'] = 'inner',
    engine: Union[Engine, EngineAbstract] = EngineAbstract.AUTO
) -> DataframeLike:
    """
    Engine-aware DataFrame merge with automatic type conversion.

    Handles mixed pandas/cuDF DataFrames by converting right DataFrame to match
    left DataFrame's engine before merging. Prevents TypeErrors from direct mixing.

    Args:
        left: Left DataFrame (pandas or cuDF)
        right: Right DataFrame (pandas or cuDF)
        on: Column(s) to join on (must exist in both DataFrames)
        left_on: Column(s) to join on from left DataFrame
        right_on: Column(s) to join on from right DataFrame
        how: Type of merge ('inner', 'outer', 'left', 'right')
        engine: Target engine for result ('auto', 'pandas', or 'cudf')
               If 'auto', uses left DataFrame's type

    Returns:
        Merged DataFrame in target engine type

    Raises:
        ValueError: If both 'on' and 'left_on'/'right_on' are specified

    Examples:
        >>> import pandas as pd
        >>> from graphistry.Engine import EngineAbstract, safe_merge
        >>>
        >>> left = pd.DataFrame({'id': [1, 2], 'val': ['a', 'b']})
        >>> right = pd.DataFrame({'id': [2, 3], 'score': [10, 20]})
        >>> result = safe_merge(left, right, on='id', engine=EngineAbstract.PANDAS)
        >>> len(result)
        1

        >>> # Left join
        >>> result = safe_merge(left, right, on='id', how='left')
        >>> len(result)
        2

        >>> # With cuDF (if available)
        >>> import cudf
        >>> pdf = pd.DataFrame({'id': [1, 2], 'val': ['a', 'b']})
        >>> gdf = cudf.DataFrame({'id': [2, 3], 'score': [10, 20]})
        >>> # safe_merge handles mixed types - converts right to match left
        >>> result = safe_merge(pdf, gdf, on='id')
        >>> isinstance(result, pd.DataFrame)
        True
    """
    # Validate parameters
    if on is not None and (left_on is not None or right_on is not None):
        raise ValueError("Cannot specify both 'on' and 'left_on'/'right_on'")

    # Resolve target engine
    if isinstance(engine, str):
        engine = EngineAbstract(engine)

    engine_concrete: Engine
    if engine == EngineAbstract.AUTO:
        # Use left DataFrame's engine
        engine_concrete = resolve_engine(EngineAbstract.AUTO, left)
    else:
        engine_concrete = Engine(engine.value)

    # Ensure both DataFrames match target engine
    left_engine = resolve_engine(EngineAbstract.AUTO, left)
    right_engine = resolve_engine(EngineAbstract.AUTO, right)

    if left_engine != engine_concrete:
        # Type mismatch - convert left to target engine
        left = df_to_engine(left, engine_concrete)

    if right_engine != engine_concrete:
        # Type mismatch - convert right to target engine
        right = df_to_engine(right, engine_concrete)

    # Perform merge using DataFrame's native merge method
    # Both pandas and cuDF support the same merge API
    if on is not None:
        result = left.merge(right, on=on, how=how)
    elif left_on is not None and right_on is not None:
        result = left.merge(right, left_on=left_on, right_on=right_on, how=how)
    else:
        raise ValueError("Must specify either 'on' or both 'left_on' and 'right_on'")

    return result


# ---------------------------------------------------------------------------
# Engine-agnostic series / frame primitives (pandas / cuDF / polars dispatch).
#
# Pure per-row/per-column dispatch helpers with no domain knowledge — the polars
# branches genuinely RETURN polars objects, which cannot be the pandas frame aliases
# the engine-agnostic signature promises, so the localized ``# type: ignore`` lives
# here at the dispatch point and callers get a clean ``SeriesT`` / ``DataFrameT``
# contract with no ``cast()``.
# Since ``is_polars_df`` / ``is_polars_series`` became TypeGuards the polars branch is
# now genuinely CHECKED against the polars API (the ignores below are scoped to the
# return/argument mismatch alone, no longer blanket ``attr-defined``).
# Annotations are strings so the TYPE_CHECKING-only alias import stays runtime-free.
# ---------------------------------------------------------------------------


def is_polars_series(s: object) -> "TypeGuard[PolarsSeriesT]":
    """True if ``s`` is a polars Series. Same import-light module check as ``is_polars_df``
    (``polars.series.series``), split out only so the SERIES call sites narrow to
    ``pl.Series`` instead of to a frame -- the frame guard would wrongly promise
    ``.height`` / ``.columns`` on a value that is a column."""
    return s is not None and "polars" in type(s).__module__


def is_series_like(s: object) -> "TypeGuard[SeriesT]":
    """True for a pandas, cuDF or polars Series, decided by type.

    A DataFrame is not a Series even though it has ``.dropna``; a caller that accepts a frame checks for
    one explicitly. Declared ``TypeGuard[SeriesT]`` (the engine-agnostic Series alias, as the call sites
    use it) rather than ``bool``, so mypy narrows the checked value; like ``is_polars_series`` it is not
    ``TypeIs``, so the negative branch is left alone.

    Some engine-agnostic callers accept an ``ids`` Series that is pandas under ``engine='pandas'`` and
    polars under ``engine='polars'``; both are valid."""
    return isinstance(s, pd.Series) or is_cudf_series(s) or (s is not None and type(s).__module__.startswith("polars.series"))


def series_dtypes_equal(left: "SeriesT", right: "SeriesT") -> bool:
    """Compare engine-neutral Arrow dtypes, falling back to native dtype equality."""
    left_dtype = left.dtype
    right_dtype = right.dtype
    if str(left_dtype).lower() == str(right_dtype).lower():
        return True

    def zero_row_sample(series: "SeriesT") -> "SeriesT":
        try:
            sample = series[:0]
        except Exception:
            sample = series
        try:
            if pa.types.is_null(series_to_arrow(sample).type) and len(series) > 0:
                return series[:1]
        except Exception:
            pass
        return sample

    def canonical_arrow_type(series: "SeriesT") -> "pa.DataType":
        arrow_type = series_to_arrow(zero_row_sample(series)).type
        type_name = str(arrow_type)
        if pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type) or type_name == "string_view":
            return pa.string()
        if pa.types.is_binary(arrow_type) or pa.types.is_large_binary(arrow_type) or type_name == "binary_view":
            return pa.binary()
        return arrow_type

    try:
        return canonical_arrow_type(left) == canonical_arrow_type(right)
    except Exception:
        return left_dtype == right_dtype


def series_not_null_mask(s: "SeriesT") -> "SeriesT":
    """Non-null boolean mask, engine-aware (polars ``is_not_null`` vs pandas ``notna``)."""
    if is_polars_series(s):
        return s.is_not_null()  # polars Series, not the pandas alias
    return s.notna()


def series_filter(s: "SeriesT", mask: "SeriesT") -> "SeriesT":
    """Filter a Series by a boolean mask, engine-aware, dropping the old index (pandas)."""
    if is_polars_series(s):
        return s.filter(mask)  # polars Series, not the pandas alias
    return s[mask].reset_index(drop=True)


def frame_filter(df: "DataFrameT", mask: "SeriesT") -> "DataFrameT":
    """Filter a DataFrame's rows by a boolean mask, engine-aware, dropping the old index."""
    if is_polars_df(df):
        return df.filter(mask)  # polars frame, not the pandas alias
    return df.loc[mask].reset_index(drop=True)


def ordered_left_join(left: "DataFrameT", right: "DataFrameT", *, on: Union[str, Sequence[str]]) -> "DataFrameT":
    """Left join on one or more same-named key columns, preserving ``left`` row order, engine-aware.
    Polars ``.merge`` does not exist; ``safe_merge`` (pandas/cuDF ``.merge``) cannot run on polars
    frames, so branch to ``.join(..., maintain_order='left')`` which pins the left-row ordering the
    caller needs.

    ``right`` may arrive on a different engine than ``left`` (e.g. natively-projected polars
    ``left`` against a still-pandas base table), so align ``right`` onto ``left``'s engine
    before the polars join."""
    keys = on if isinstance(on, str) else list(on)
    if is_polars_df(left):
        if not is_polars_df(right):
            right = df_to_engine(right, Engine.POLARS)
        return left.join(right, on=keys, how="left", maintain_order="left")
    return safe_merge(left, right, on=keys, how="left")


def row_as_mapping(rows: "DataFrameT", row_index: int) -> Mapping[str, object]:
    """One frame row as a col->scalar mapping, engine-aware (``row[col]`` works for
    both the pandas Series and the polars named-row dict)."""
    if is_polars_df(rows):
        # ``.row()`` is eager-only; the guard cannot rule out a LazyFrame, and callers of
        # this helper are always past collection.
        return rows.row(row_index, named=True)
    return rows.iloc[row_index]  # pandas Series is a str->scalar mapping


def assign_constant_columns(df: "DataFrameT", values: Mapping[str, object]) -> "DataFrameT":
    """Broadcast scalar ``values`` as constant columns, engine-aware."""
    if not values:
        return df
    if is_polars_df(df):
        import polars as pl
        return df.with_columns([pl.lit(v).alias(k) for k, v in values.items()])
    return df.assign(**values)


def null_column(df: "DataFrameT", name: str, *, dtype_from: str) -> "DataFrameT":
    """Return ``df`` with ``name`` set to every-row null with engine-native typing.

    Polars and cuDF preserve the source dtype. Pandas-backed engines retain the
    object sentinel used by raw-binding parity tests.
    """
    if is_polars_df(df):
        import polars as pl

        source_dtype = df.schema[dtype_from]
        return df.with_columns(pl.lit(None, dtype=source_dtype).alias(name))

    source = df[dtype_from]
    if is_cudf_series(source):  # pragma: no cover - cuDF-only; exercised on GPU lanes
        # DGX-gated by test_null_column_cudf_preserves_dtypes_and_other_columns.
        nulls = source.copy(deep=True)
        nulls[:] = None
    else:
        nulls = pd.Series([None] * len(df), index=df.index, dtype=object)
    return df.assign(**{name: nulls})


def drop_columns(df: "DataFrameT", cols: Sequence[str]) -> "DataFrameT":
    """Drop columns by name, engine-aware (polars ``drop(list)`` vs pandas ``drop(columns=)``)."""
    if is_polars_df(df):
        return df.drop(list(cols))
    return df.drop(columns=list(cols))


def assign_columns(df: "DataFrameT", columns: Mapping[str, Iterable[object]]) -> "DataFrameT":
    """Attach named result columns while preserving pandas, Polars, or cuDF frames."""
    def _column_values(values: Iterable[object]) -> Union[Iterable[object], "ArrowConvertibleSeries"]:
        if isinstance(values, (np.ndarray, list)) or is_series_like(values) or _is_arrow_convertible_series(values):
            return values
        return list(values)

    engine = resolve_engine(EngineAbstract.AUTO, df)
    if engine in POLARS_ENGINES:
        import polars as pl
        return df.with_columns([
            pl.Series(name, _column_values(values)) for name, values in columns.items()
        ])
    return df.assign(**{name: _column_values(values) for name, values in columns.items()})


def series_to_pylist(values: "SeriesT") -> List[Any]:
    """Series -> python list, engine-aware, with defensive arrow/pandas fallbacks."""
    if hasattr(values, "to_arrow"):
        try:
            return list(values.to_arrow().to_pylist())
        except Exception:
            pass
    if hasattr(values, "to_pandas"):
        try:
            return list(values.to_pandas().tolist())
        except Exception:
            pass
    if hasattr(values, "tolist"):
        try:
            return list(values.tolist())
        except Exception:
            pass
    return list(values)
