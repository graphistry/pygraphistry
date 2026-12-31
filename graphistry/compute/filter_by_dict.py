from typing import Any, Container, Dict, Iterable, List, Mapping, Optional, Tuple, Type, Union, cast
from importlib import import_module
from functools import lru_cache

import numpy as np
import pandas as pd

from graphistry.Engine import Engine, EngineAbstract, POLARS_ENGINES, df_cons, df_to_engine, is_cudf_series, resolve_engine, s_cons
from graphistry.util import setup_logger

from graphistry.Plottable import Plottable
from graphistry.compute.gfql.node_dtypes_memo import memo_get, memo_put
from .predicates.ASTPredicate import ASTPredicate
from .predicates.is_in import IsIn, integer_column_isin_options
from .typing import DataFrameT, DType, FilterDict, FilterValue, NodeDtypes, SeriesT


logger = setup_logger(__name__)


@lru_cache(maxsize=None)
def _timezone_resolution_errors() -> Tuple[Type[BaseException], ...]:
    try:
        pytz_exceptions = import_module("pytz.exceptions")
    except ModuleNotFoundError:
        return (ValueError,)
    return (
        ValueError,
        pytz_exceptions.AmbiguousTimeError,
        pytz_exceptions.NonExistentTimeError,
    )
def _dtype_text(dtype: Any) -> str:
    from graphistry.compute.gfql.lazy.engine.polars.dtypes import dtype_text
    return dtype_text(dtype)


def _is_numeric_dtype_safe(dtype: Any) -> bool:
    from graphistry.compute.gfql.lazy.engine.polars.dtypes import is_numeric_dtype_safe
    return is_numeric_dtype_safe(dtype)


def _is_string_dtype_safe(dtype: Any) -> bool:
    from graphistry.compute.gfql.lazy.engine.polars.dtypes import is_string_dtype_safe
    return is_string_dtype_safe(dtype)


def _pandas_eq_scalar(series: SeriesT, value: Any) -> SeriesT:  # hygiene-ok: explicit-any -- filter scalars are heterogeneous by contract
    """``series == value``, except a string ``value`` on a pandas object column only compares
    string cells.

    Native object equality calls each cell's ``__eq__``: a numpy array cell raises (or, with
    one element, matches by truthiness) and other cells may warn. Only a string can equal a
    string, so every other cell is a non-match. An all-string column keeps the native compare;
    the gate is one C-level type scan.
    """
    if (
        isinstance(value, str)
        and isinstance(series, pd.Series)
        and isinstance(series.dtype, np.dtype)
        and series.dtype.kind == "O"
    ):
        values = series.to_numpy()
        if pd.api.types.infer_dtype(values, skipna=True) not in ("string", "empty"):
            mask = np.fromiter((isinstance(cell, str) and cell == value for cell in values), dtype=bool, count=len(values))
            return pd.Series(mask, index=series.index, name=series.name)
    exact = _exact_mixed_numeric_eq(series, value)
    if exact is not None:
        return exact
    return series == value


def _exact_mixed_numeric_eq(series: SeriesT, value: Any) -> Optional[SeriesT]:  # hygiene-ok: explicit-any -- filter scalars are heterogeneous by contract
    """Exact int/float scalar equality, or None to keep native compare.

    pandas/cuDF widen an integer column to float64 for a float scalar (and a
    float column rounds a large integer scalar), merging ids above 2**53.
    A float equals an integer only when finite, integral, and in range; an
    integer equals a float only when exactly representable in its dtype.
    Non-exact scalars match nothing (``== NaN`` keeps null cells null).
    """
    import math
    import struct
    from numbers import Integral

    dtype = series.dtype
    if isinstance(value, bool) or isinstance(dtype, pd.SparseDtype):
        return None
    if pd.api.types.is_integer_dtype(dtype) and isinstance(value, (float, np.floating)):
        bounds = np.iinfo(dtype if isinstance(dtype, np.dtype) else dtype.numpy_dtype)
        if math.isfinite(float(value)) and float(value).is_integer() and bounds.min <= int(value) <= bounds.max:
            return series == int(value)
        return series == float("nan")
    if pd.api.types.is_float_dtype(dtype) and isinstance(value, Integral):
        try:
            as_float = float(value)
        except OverflowError:
            return series == float("nan")
        if dtype.itemsize == 4:
            try:
                as_float = struct.unpack("!f", struct.pack("!f", as_float))[0]
            except (OverflowError, struct.error):
                return series == float("nan")
        if math.isfinite(as_float) and int(as_float) == int(value):
            return series == as_float
        return series == float("nan")
    return None


def _is_temporal_dtype(dtype: DType) -> bool:
    try:
        return bool(
            pd.api.types.is_datetime64_any_dtype(dtype)
            or pd.api.types.is_timedelta64_dtype(dtype)
        )
    except (NotImplementedError, TypeError, ValueError):
        return False


def _coerce_temporal_filter_scalar(value: FilterValue, dtype: DType, *, field: str) -> FilterValue:
    if not isinstance(value, str) or not _is_temporal_dtype(dtype):
        return value

    from graphistry.compute.exceptions import ErrorCode, GFQLSchemaError

    is_datetime = pd.api.types.is_datetime64_any_dtype(dtype)

    try:
        if is_datetime:
            parsed = pd.to_datetime(value)
            if parsed is pd.NaT:
                raise ValueError(f"Empty temporal value: {value!r}")
            if (
                isinstance(parsed, pd.Timestamp)
                and parsed.tzinfo is None
                and isinstance(dtype, pd.DatetimeTZDtype)
            ):
                try:
                    return parsed.tz_localize(dtype.tz)
                except _timezone_resolution_errors() as exc:
                    raise GFQLSchemaError(
                        ErrorCode.E302,
                        f'Type mismatch: unresolvable temporal filter value for column "{field}"',
                        field=field,
                        value=value,
                        column_type=str(dtype),
                        suggestion="Use an explicit UTC offset or a resolvable column-local timestamp",
                    ) from exc
            return parsed
        parsed = pd.to_timedelta(value)
        if parsed is pd.NaT:
            raise ValueError(f"Empty duration value: {value!r}")
        return parsed
    except (TypeError, ValueError, OverflowError) as exc:
        raise GFQLSchemaError(
            ErrorCode.E302,
            f'Type mismatch: unparseable temporal filter value for column "{field}"',
            field=field,
            value=value,
            column_type=str(dtype),
            suggestion="Use a parseable pandas timestamp or duration string",
        ) from exc


def _is_membership_filter_value(value: Any) -> bool:
    return isinstance(value, (list, tuple, set, frozenset, pd.Index, pd.Series))


def _coerce_temporal_filter_members(values: Iterable[FilterValue], dtype: DType, *, field: str) -> List[FilterValue]:
    if not _is_temporal_dtype(dtype):
        return list(values)
    return [
        _coerce_temporal_filter_scalar(value, dtype, field=field)
        for value in values
    ]


def _lazy_frame_columns(df: DataFrameT) -> Optional[List[str]]:
    """Column names of a polars LazyFrame, read once from its schema (``.columns`` on a
    LazyFrame resolves the plan and emits ``PerformanceWarning``); None for other frames,
    which keep native ``col in df.columns`` membership."""
    from graphistry.Engine import is_polars_df

    if is_polars_df(df):
        from graphistry.compute.gfql.lazy.engine.polars.dtypes import is_lazy
        if is_lazy(df):
            return df.collect_schema().names()
    return None


def _looks_like_edge_dataframe(df: DataFrameT, columns: Optional[Iterable[object]] = None) -> bool:
    cols = {str(col) for col in (df.columns if columns is None else columns)}
    return {"s", "d"} <= cols or {"src", "dst"} <= cols or "edge_id" in cols


def _normalize_labels_cell(value: Any) -> Tuple[Any, ...]:
    if value is None:
        return ()
    try:
        marker = pd.isna(value)
    except Exception:
        marker = False
    if isinstance(marker, bool) and marker:
        return ()
    if isinstance(value, str):
        return (value,)
    if isinstance(value, (list, tuple, set, frozenset, pd.Index, pd.Series)):
        return tuple(value)
    return (value,)


def _label_series_contains(series: Any, label: str) -> Any:
    try:
        dtype_txt = _dtype_text(series.dtype)
        if dtype_txt != "object" and _is_string_dtype_safe(series.dtype):
            mask = series == label
            if hasattr(mask, "where") and hasattr(series, "isna"):
                return mask.where(~series.isna(), False)
            return mask
    except Exception:
        pass
    if hasattr(series, "to_pandas") and series.__class__.__module__.startswith("cudf"):
        mask_pd = series.to_pandas().apply(lambda value: label in _normalize_labels_cell(value))
        try:
            import cudf
            return cudf.Series(mask_pd.tolist(), index=series.index, dtype="bool")
        except Exception:
            return mask_pd
    return series.apply(lambda value: label in _normalize_labels_cell(value))


def resolve_filter_column(df: DataFrameT, col: str, val: Any) -> Tuple[str, Any]:
    lazy_columns = _lazy_frame_columns(df)
    columns = df.columns if lazy_columns is None else lazy_columns
    if col in columns:
        return col, val

    if col.startswith("label__") and val is True:
        label = col[len("label__") :]
        if "labels" in columns:
            return "labels", label
        if "type" in columns and not _looks_like_edge_dataframe(df, columns):
            return "type", label

    # mirror of the rewrite above, for frames carrying labels as per-label boolean columns
    if col in ("type", "labels") and isinstance(val, str) and f"label__{val}" in columns:
        return f"label__{val}", True

    from graphistry.compute.exceptions import ErrorCode, GFQLSchemaError

    raise GFQLSchemaError(
        ErrorCode.E301,
        f'Column "{col}" does not exist in dataframe',
        field=col,
        value=val,
        suggestion=f'Available columns: {", ".join(columns[:10])}{"..." if len(columns) > 10 else ""}'
    )


def resolve_filter_column_or_absent(
    df: DataFrameT,
    col: str,
    val: Any,  # hygiene-ok: explicit-any -- filter values are heterogeneous by contract
    *,
    context: Optional[str] = None,
) -> Optional[Tuple[str, Any]]:  # hygiene-ok: explicit-any -- mirrors resolve_filter_column's heterogeneous value contract
    """``resolve_filter_column``, but ``None`` when the resolved strictness level
    says an absent column resolves to null rather than raising."""
    from graphistry.compute.exceptions import GFQLSchemaError
    from graphistry.compute.gfql.strictness import absent_filter_key_is_lenient

    try:
        return resolve_filter_column(df, col, val)
    except GFQLSchemaError:  # only an absent column is leniency-eligible; other errors are real
        if absent_filter_key_is_lenient(col, val, context=context):
            return None
        raise


def type_flag_columns(
    columns: Container[str],
    value: Optional[FilterValue],
    *,
    context: Optional[str] = None,
) -> List[str]:
    """Resolve string membership through the same label flags as scalar type equality."""
    if not isinstance(value, IsIn) or "type" in columns:
        return []
    from graphistry.compute.exceptions import ErrorCode, GFQLSchemaError
    from graphistry.compute.gfql.strictness import absent_filter_key_is_lenient, name_is_schema_typo

    options: List[str] = []
    names: List[str] = []
    for option in value.options:
        if not isinstance(option, str):
            return []
        options.append(option)
        names.append(f"label__{option}")
    flags = [name for name in names if name in columns]
    if not flags:
        for option, name in zip(options, names):
            if name_is_schema_typo(option):
                where = f" in {context}" if context else ""
                raise GFQLSchemaError(
                    ErrorCode.E301,
                    f'Label "{option}" (column "{name}") does not exist{where}',
                    field=name,
                    value=True,
                    suggestion=f'Check that label "{option}" is declared in the graph schema',
                )
        return []  # no flag column at all: the ordinary absent-column path reports it once
    for option, name in zip(options, names):
        if name not in columns and not absent_filter_key_is_lenient(name, True, context=context):
            where = f" in {context}" if context else ""
            raise GFQLSchemaError(
                ErrorCode.E301,
                f'Label "{option}" (column "{name}") does not exist{where}',
                field=name,
                value=True,
                suggestion=f'Check that label "{option}" is present in this graph',
            )
    return flags


def _flag_series_is_true(series: SeriesT, *, engine: Optional[Engine] = None) -> SeriesT:
    """Boolean truth mask for a label flag column across pandas and cuDF (bool and 0/1 numeric)."""
    dtype = series.dtype
    if dtype == np.bool_:
        if engine == Engine.PANDAS or isinstance(series, pd.Series):
            return series
        if (engine == Engine.CUDF or is_cudf_series(series)) and series.null_count == 0:
            return series
        return series.fillna(False)
    if pd.api.types.is_bool_dtype(dtype):
        return series.fillna(False).astype(bool)
    if pd.api.types.is_numeric_dtype(dtype):
        return series.eq(1).fillna(False).astype(bool)
    return series.eq(True).fillna(False).astype(bool)


def filter_by_dict(df: DataFrameT, filter_dict: Optional[dict] = None, engine: Union[EngineAbstract, str] = EngineAbstract.AUTO) -> DataFrameT:
    """
    return df where rows match all values in filter_dict
    """

    if isinstance(engine, str):
        engine = EngineAbstract(engine)

    if filter_dict is None or filter_dict == {}:
        return df

    engine_concrete = resolve_engine(engine, df)
    df = df_to_engine(df, engine_concrete)
    logger.debug('filter_by_dict engine: %s => %s', engine, engine_concrete)

    if engine_concrete in POLARS_ENGINES:
        from graphistry.compute.gfql.lazy.engine.polars.predicates import filter_by_dict_polars
        return filter_by_dict_polars(df, filter_dict)  # mask path below is pandas/cuDF-idiom (#1882)

    hits = filter_mask_by_dict(df, filter_dict, engine=engine_concrete)
    return df[hits]


def _prepare_filter_dict(
    df: DataFrameT, filter_dict: Mapping[str, FilterValue],
) -> Tuple[Dict[str, Tuple[str, ASTPredicate]], Dict[str, Tuple[str, FilterValue]], bool]:
    """Resolve columns and validate canonical filter types before any row gather."""
    from graphistry.compute.exceptions import ErrorCode, GFQLSchemaError

    from graphistry.compute.gfql.strictness import absent_column_matches

    predicates: Dict[str, Tuple[str, ASTPredicate]] = {}
    concrete_filters: Dict[str, Tuple[str, Any]] = {}
    absent_never_matches = False
    for col, val in filter_dict.items():
        if col == "type" and type_flag_columns(df.columns, val):
            continue
        resolved = resolve_filter_column_or_absent(df, col, val)
        if resolved is None:
            absent_never_matches = absent_never_matches or not absent_column_matches(val)
            continue
        resolved_col, resolved_val = resolved

        # Type checking for non-predicate values
        if not isinstance(resolved_val, ASTPredicate):
            if _is_membership_filter_value(resolved_val):
                concrete_filters[col] = (
                    resolved_col,
                    _coerce_temporal_filter_members(
                        resolved_val, df[resolved_col].dtype, field=col
                    ),
                )
                continue
            if len(df) == 0:
                concrete_filters[col] = (resolved_col, resolved_val)
                continue
            # Check for obvious type mismatches
            col_dtype = df[resolved_col].dtype
            resolved_val = _coerce_temporal_filter_scalar(resolved_val, col_dtype, field=col)
            if _is_numeric_dtype_safe(col_dtype) and isinstance(resolved_val, str):
                raise GFQLSchemaError(
                    ErrorCode.E302,
                    f'Type mismatch: column "{resolved_col}" is numeric but filter value is string',
                    field=col,
                    value=resolved_val,
                    column_type=str(col_dtype),
                    suggestion=f'Use a numeric value like {col}=123'
                )
            elif _is_string_dtype_safe(col_dtype) and isinstance(resolved_val, (int, float)) and not isinstance(resolved_val, bool):
                raise GFQLSchemaError(
                    ErrorCode.E302,
                    f'Type mismatch: column "{resolved_col}" is string but filter value is numeric',
                    field=col,
                    value=resolved_val,
                    column_type=str(col_dtype),
                    suggestion=f'Use a string value like {col}="value"'
                )
            concrete_filters[col] = (resolved_col, resolved_val)
        else:
            # Validate predicates for appropriate column types
            from .predicates.numeric import NumericASTPredicate, Between
            from .predicates.is_in import IsIn
            from .predicates.str import Contains, Startswith, Endswith, Match, string_predicate_raises_on_nonstring

            col_dtype = df[resolved_col].dtype

            if isinstance(resolved_val, IsIn) and _is_temporal_dtype(col_dtype):
                resolved_val = IsIn(
                    _coerce_temporal_filter_members(
                        resolved_val.options, col_dtype, field=col
                    )
                )

            # Check numeric predicates on non-numeric columns
            if isinstance(resolved_val, (NumericASTPredicate, Between)) and not _is_numeric_dtype_safe(col_dtype):
                raise GFQLSchemaError(
                    ErrorCode.E302,
                    f'Type mismatch: numeric predicate used on non-numeric column "{resolved_col}"',
                    field=col,
                    value=f"{resolved_val.__class__.__name__}(...)",
                    column_type=str(col_dtype),
                    suggestion='Use string predicates like contains() or startswith() for string columns'
                )

            if (
                isinstance(resolved_val, IsIn)
                and _is_numeric_dtype_safe(col_dtype)
                and resolved_val.options
                and all(isinstance(opt, str) for opt in resolved_val.options)
            ):
                raise GFQLSchemaError(
                    ErrorCode.E302,
                    f'Type mismatch: column "{resolved_col}" is numeric but filter value is string',
                    field=col,
                    value=f"{resolved_val.__class__.__name__}(...)",
                    column_type=str(col_dtype),
                    suggestion=f'Use numeric values like {col}=123',
                )

            # A native string predicate on a non-string column is a typed error; Cypher-lowered ones are null (nonstring='null').
            if string_predicate_raises_on_nonstring(resolved_val) and not _is_string_dtype_safe(col_dtype):
                raise GFQLSchemaError(
                    ErrorCode.E302,
                    f'Type mismatch: string predicate used on non-string column "{resolved_col}"',
                    field=col,
                    value=f"{resolved_val.__class__.__name__}(...)",
                    column_type=str(col_dtype),
                    suggestion='Use numeric predicates like gt() or lt() for numeric columns'
                )

            predicates[col] = (resolved_col, resolved_val)

    return predicates, concrete_filters, absent_never_matches


def filter_mask_by_dict(df: DataFrameT, filter_dict: Dict[str, Any], *, engine: Optional[Engine] = None) -> SeriesT:  # hygiene-ok: explicit-any -- filter values are heterogeneous by contract (scalars, lists, ASTPredicate)
    """Boolean row mask ``filter_by_dict`` would apply to an already engine-native
    ``df`` — same column resolution, same typed validation errors, same 3VL
    membership semantics. Exposed so callers that read only a column subset can
    gather it directly (``df.loc[mask, cols]``) without materializing the
    full-width filtered frame.
    """
    engine = resolve_engine(EngineAbstract.AUTO, df) if engine is None else engine
    native_pandas = engine == Engine.PANDAS and type(df) is pd.DataFrame
    flags = type_flag_columns(df.columns, filter_dict.get("type")) if "type" in filter_dict else []
    if flags:
        if native_pandas and all(df[name].dtype == np.bool_ for name in flags):
            acc = df[flags[0]].to_numpy(dtype=np.bool_, copy=True)
            for name in flags[1:]:
                np.logical_or(acc, df[name].to_numpy(dtype=np.bool_, copy=False), out=acc)
            any_type: SeriesT = pd.Series(acc, index=df.index, dtype=bool)
        else:
            any_type = _flag_series_is_true(df[flags[0]], engine=engine)
            for name in flags[1:]:
                any_type = any_type | _flag_series_is_true(df[name], engine=engine)
            if any_type.dtype != np.bool_:
                any_type = any_type.astype(bool)
        rest = {k: v for k, v in filter_dict.items() if k != "type"}
        return any_type & filter_mask_by_dict(df, rest, engine=engine) if rest else any_type
    predicates, concrete_filters, absent_never_matches = _prepare_filter_dict(df, filter_dict)
    def initial_mask(value: bool) -> SeriesT:
        if native_pandas or engine == Engine.CUDF:
            return s_cons(engine)(value, index=df.index, name="x", dtype="bool")
        return df[[]].assign(x=value).x

    if absent_never_matches:
        return initial_mask(False)
    # Reuse the first native pandas comparison instead of allocating and ANDing True.
    hits = None if native_pandas and len(df) else initial_mask(True)
    if concrete_filters:
        for original_col, (resolved_col, resolved_val) in concrete_filters.items():
            if original_col.startswith("label__") and resolved_col == "labels" and isinstance(resolved_val, str):
                mask = _label_series_contains(df[resolved_col], resolved_val)
            elif _is_membership_filter_value(resolved_val):
                # openCypher/SQL 3VL: `null IN [...]` is null -> a NULL cell is NOT a member (and a
                # NULL in the list cannot make a null cell match). `& notna()` excludes null cells —
                # a no-op for pandas (its isin already excludes a NaN cell here) but fixes cuDF, which
                # otherwise matches a null cell against a None/NaN list element.
                sparse = isinstance(df[resolved_col].dtype, pd.SparseDtype)
                members = list(resolved_val) if sparse else integer_column_isin_options(df[resolved_col], list(resolved_val))
                if not sparse and pd.api.types.is_float_dtype(df[resolved_col].dtype):
                    # Drop integer members no float cell can equal.
                    exact_members: list = []
                    for member in members:
                        if isinstance(member, bool) or not isinstance(member, (int, np.integer)):
                            exact_members.append(member)
                        else:
                            import math
                            import struct
                            try:
                                as_float = float(member)
                                if df[resolved_col].dtype.itemsize == 4:
                                    as_float = struct.unpack("!f", struct.pack("!f", as_float))[0]
                            except (OverflowError, struct.error):
                                continue
                            if math.isfinite(as_float) and int(as_float) == int(member):
                                exact_members.append(as_float)
                    members = exact_members
                mask = df[resolved_col].isin(members) & df[resolved_col].notna()
            else:
                mask = _pandas_eq_scalar(df[resolved_col], resolved_val)
            if hits is None:
                mask.name = "x" if mask.name == "x" else None
                hits = mask
            else:
                hits = hits & mask
    if predicates:
        for resolved_col, op in predicates.values():
            if hits is None:
                hits = initial_mask(True)
            hits = hits & op(df[resolved_col])
    return initial_mask(True) if hits is None else hits


def _native_property_scalar_matches_dtype(df: DataFrameT, column: str, value: object, *, include_extended_types: bool = False) -> bool:
    """Admit exact eager scalar types; CPU-only temporal/float checks are opt-in."""
    import polars as pl

    if not isinstance(df, pl.DataFrame) or df.width > 32 or column not in df.columns:
        return False
    dtype = df.get_column(column).dtype
    if include_extended_types and dtype == pl.Float64 and type(value) is float:
        from math import isfinite
        return isfinite(value)
    if include_extended_types and isinstance(dtype, pl.Datetime) and type(value) is str:
        from datetime import datetime
        from graphistry.compute.gfql.lazy.engine.polars.predicates import _parse_temporal_filter_scalar
        return type(_parse_temporal_filter_scalar(value, dtype)) is datetime
    if dtype in (pl.String, pl.Categorical, pl.Enum) and type(value) is str:
        from graphistry.compute.gfql.index.property_keys import string_literals_are_utf8
        return string_literals_are_utf8(value)
    return (
        dtype == pl.Int64 and type(value) is int and -(2**63) <= value < 2**63
        or dtype == pl.UInt64 and type(value) is int and 0 <= value < 2**63
    )



def _supports_native_property_scalar(df: DataFrameT, column: str, value: object) -> bool:
    """Exact eager CPU comparisons; GPU execution retains canonical filtering."""
    from graphistry.compute.gfql.lazy import ExecutionTarget, active_target

    return active_target() != ExecutionTarget.GPU and _native_property_scalar_matches_dtype(df, column, value, include_extended_types=True)


def _filter_native_property_scalar(df: DataFrameT, column: str, value: object) -> DataFrameT:
    """Filter an admitted scalar with native columns, preserving order and ownership."""
    import polars as pl
    series = df.get_column(column)
    if isinstance(series.dtype, pl.Enum) and type(value) is str:
        from graphistry.compute.gfql.lazy.engine.polars.predicates import _literal_admissibility_result

        if _literal_admissibility_result(series.dtype, value) is False:
            return df.head(0)
    if isinstance(series.dtype, pl.Datetime) and isinstance(value, str):
        from graphistry.compute.gfql.lazy.engine.polars.predicates import (
            _parse_temporal_filter_scalar,
            _temporal_ns_tick_count,
        )
        value = _parse_temporal_filter_scalar(value, series.dtype)
        if series.dtype.time_unit == "ns":
            from datetime import datetime as _datetime

            ticks = _temporal_ns_tick_count(value) if isinstance(value, _datetime) else None
            if ticks is None:
                return df.head(0)
            if len(series) == 1:
                single_tick = series.cast(pl.Int64).item()
                if single_tick is not None and single_tick == ticks:
                    return df
                return df.head(0)
            mask = series.cast(pl.Int64) == ticks
            return df_cons(Engine.POLARS)([column.filter(mask) for column in df.iter_columns()])
    mask = series == value
    return df_cons(Engine.POLARS)([series.filter(mask) for series in df.iter_columns()])


def _filter_property_candidates(
    original: DataFrameT, candidates: DataFrameT, filter_dict: Optional[FilterDict], engine: Engine,
    *, filter_validated: bool = False,
) -> DataFrameT:
    """Apply canonical residuals, reusing exact owned property gathers when proven."""
    if engine == Engine.CUDF and filter_validated and candidates is not original and filter_dict and len(filter_dict) == 1:
        import numpy as np
        column, value = next(iter(filter_dict.items()))
        if column in candidates.columns:
            dtype = candidates[column].dtype
            if isinstance(dtype, np.dtype) and (dtype.kind in "iu" and type(value) is int
                    or dtype.kind == "O" and type(value) is str):
                return candidates
    # Float32 and coercing literals retain canonical residuals.
    if engine == Engine.POLARS and filter_validated and candidates is not original and filter_dict and len(filter_dict) == 1:
        from graphistry.compute.gfql.lazy import ExecutionTarget, active_target
        from graphistry.compute.gfql.index.engine_arrays import as_eager_polars_frame
        eager = as_eager_polars_frame(candidates)
        if eager is not None and active_target() != ExecutionTarget.GPU:
            import polars as pl
            column, value = next(iter(filter_dict.items()))
            if column in eager.columns:
                dtype = eager.get_column(column).dtype
                if (dtype.is_integer() and type(value) is int
                        or dtype in (pl.String, pl.Categorical, pl.Enum) and type(value) is str
                        or dtype == pl.Float64 and type(value) is float
                        or isinstance(dtype, pl.Datetime) and type(value) is str
                        and _supports_native_property_scalar(eager, column, value)):
                    if isinstance(dtype, pl.Datetime) and dtype.time_unit == "ns" and type(value) is str:
                        # Refine coarse microsecond candidates with exact nanosecond equality.
                        return _filter_native_property_scalar(eager, column, value)
                    return candidates
    if engine == Engine.PANDAS and candidates is not original and filter_dict:
        if isinstance(candidates, pd.DataFrame) and len(filter_dict) == 1:
            import numpy as np
            column, value = next(iter(filter_dict.items()))
            if column in candidates.columns and type(value) in (int, float, bool, str):
                series = candidates[column]
                dtype = series.dtype
                if filter_validated and type(value) is int and isinstance(dtype, np.dtype) and dtype.kind in "iu":
                    return candidates
                if (filter_validated and type(candidates) is pd.DataFrame and type(value) is str
                        and type(series.array) is pd.Categorical and isinstance(dtype, pd.CategoricalDtype)
                        and type(dtype.categories) is pd.Index):
                    return candidates  # Native dictionary lookup already proves categorical scalar equality.
                native_string_residual = filter_validated and type(value) is str and pd.api.types.is_string_dtype(dtype)
                if (isinstance(dtype, pd.CategoricalDtype)
                        or isinstance(dtype, np.dtype) and dtype.kind in "iufbM"
                        or native_string_residual):
                    if not filter_validated:
                        _prepare_filter_dict(candidates, filter_dict)
                    # The native array owns scalar comparison semantics; object cells compare as in filter_mask_by_dict.
                    object_cells = isinstance(dtype, np.dtype) and dtype.kind == "O"
                    # _pandas_eq_scalar keeps mixed int/float equality exact.
                    comparison = _pandas_eq_scalar(series, value).array if object_cells or type(value) in (int, float) else series.array == value
                    mask = (comparison.to_numpy(dtype=bool, na_value=False)
                            if isinstance(comparison, pd.arrays.BooleanArray) else np.asarray(comparison))
                    if mask.dtype.kind == "b":
                        return candidates if mask.all() else candidates[mask]
        hits = filter_mask_by_dict(candidates, filter_dict, engine=engine)
        # Nullable Boolean.all() ignores NA; sum counts only true rows.
        all_match = pd.api.types.is_bool_dtype(hits.dtype) and hits.sum() == len(hits)
        return candidates if all_match else candidates[hits]
    return filter_by_dict(candidates, filter_dict, engine.value)


def filter_nodes_by_dict(self: Plottable, filter_dict: Optional[dict] = None, engine: Union[EngineAbstract, str] = EngineAbstract.AUTO) -> Plottable:
    """
    filter nodes to those that match all values in filter_dict
    """
    from graphistry.compute.gfql.index.property_lookup import property_candidate_frame

    nodes = self._nodes
    if nodes is not None:
        concrete_engine = resolve_engine(EngineAbstract(engine), nodes)
        candidates = property_candidate_frame(self, "nodes", nodes, filter_dict, concrete_engine)
        nodes2 = _filter_property_candidates(
            nodes, candidates, filter_dict, concrete_engine,
            filter_validated=candidates is not nodes,
        )
    else:
        nodes2 = filter_by_dict(nodes, filter_dict, engine)
    return self.nodes(nodes2)


def filter_edges_by_dict(self: Plottable, filter_dict: Optional[dict] = None, engine: Union[EngineAbstract, str] = EngineAbstract.AUTO) -> Plottable:
    """
    filter edges to those that match all values in filter_dict
    """
    from graphistry.compute.gfql.index.property_lookup import property_candidate_frame

    edges = self._edges
    if edges is not None:
        concrete_engine = resolve_engine(EngineAbstract(engine), edges)
        candidates = property_candidate_frame(self, "edges", edges, filter_dict, concrete_engine)
        edges2 = _filter_property_candidates(
            edges, candidates, filter_dict, concrete_engine,
            filter_validated=candidates is not edges,
        )
    else:
        edges2 = filter_by_dict(edges, filter_dict, engine)
    return self.edges(edges2)


class _LazyNodeDtypes(Mapping[str, DType]):
    """Node dtypes, materialized on first lookup.

    Reading them costs a full engine conversion, and only connected-join pushdown ever asks --
    a path most queries never reach. Computing eagerly charged every string query for a frame
    it then discarded (~65ms per million polars rows). Stay a Mapping so callers are unchanged.
    """

    def __init__(self, g: Plottable, engine: Union[EngineAbstract, str]) -> None:
        self._g = g
        self._engine = engine
        self._resolved: Optional[NodeDtypes] = None

    def _materialize(self) -> NodeDtypes:
        if self._resolved is None:
            self._resolved = _read_node_dtypes(self._g, self._engine)
        return self._resolved

    def __getitem__(self, key: str) -> DType:
        return self._materialize()[key]

    def __iter__(self) -> Any:
        return iter(self._materialize())

    def __len__(self) -> int:
        return len(self._materialize())


def _node_dtypes_for_pushdown(
    g: Plottable,
    engine: Union[EngineAbstract, str] = EngineAbstract.AUTO,
) -> Optional[NodeDtypes]:
    """Node dtypes for the pushdown gate, or None when there is no graph to read."""
    if g._nodes is None:
        # No graph: the caller falls back to value-type rules, as a bare compile_cypher() does.
        # Distinct from failing to read a graph we have, which must fail closed.
        return None
    return _LazyNodeDtypes(g, engine)


def _object_column_holds_non_strings(frame: DataFrameT, column: str, dtype: DType) -> bool:
    """Whether `column` is an object column whose values `.str` would reject.

    `object` says nothing about contents: pandas stores ordinary strings that way, and also a
    numeric column that acquired a `None`. String predicates are admitted on dtype alone -- by
    this gate and by `filter_by_dict` alike -- but `.str` fails on the values, leaking a raw
    AttributeError. Dropping the column leaves the gate with nothing to look up, so it fails
    closed and the residual answers.

    Keep only the kinds that stay valid under SUBSETTING. `StringMethods._validate` admits
    {string, empty, bytes, mixed, mixed-integer}, but it runs on the frame it is handed -- and
    the frame we inspect is the source, while the pushed filter runs on the join's candidate
    subset. `string` and `empty` survive that (a subset of strings is string or empty), but
    `mixed`/`mixed-integer` do not: drop the strings and they collapse to integer/floating/
    boolean, which `.str` rejects. `bytes` is excluded separately -- it passes `_validate` yet
    `str.contains` forbids it.

    Mirroring a rule is not enough when we evaluate it against a different frame than the
    executor does, so admit only what no subset can invalidate.
    """
    import pandas as _pd

    try:
        is_object = bool(_pd.api.types.is_object_dtype(dtype))
    except Exception:
        return False
    if not is_object:
        return False
    try:
        inferred = _pd.api.types.infer_dtype(frame[column], skipna=True)
    except Exception:
        # It IS an object column and we cannot read its values, so we cannot tell whether
        # `.str` would reject them. Omit it and let the residual answer, matching
        # `_read_node_dtypes`, which returns {} for a schema it cannot read.
        return True
    return inferred not in {"string", "empty"}


def _read_node_dtypes(
    g: Plottable,
    engine: Union[EngineAbstract, str] = EngineAbstract.AUTO,
) -> NodeDtypes:
    """Column dtypes the executor will filter on, for the pushdown gate.

    A pushed filter is schema-validated against the real column while the row residual
    evaluates leniently, so the planner needs dtypes to avoid turning a correct empty result
    into a type error. An unreadable schema yields an empty mapping, which fails every column
    lookup and so falls back to the residual. Memoized per node frame: the read scans every
    object column's values, and the compile cache key asks for it on every string query.
    """
    nodes = g._nodes
    if nodes is None:
        return {}
    engine_name = str(getattr(engine, "value", engine))
    cached = memo_get(nodes, engine_name)
    if cached is not None:
        return cached
    dtypes = _read_node_dtypes_uncached(nodes, engine)
    memo_put(nodes, engine_name, dtypes)
    return dtypes


def _read_node_dtypes_uncached(
    nodes: DataFrameT,
    engine: Union[EngineAbstract, str],
) -> NodeDtypes:
    try:
        # Classify the frame the EXECUTOR will filter, not the one the caller handed in.
        # `filter_by_dict` validates post-materialization dtypes, so judging the pre-conversion
        # frame lets the two disagree (polars Decimal reads numeric here, object there).
        #
        # Convert the whole frame, not an empty probe: polars -> pandas is DATA-dependent, so
        # `head(0)` reports a different class than the real conversion for a nullable Boolean
        # (`bool` empty, `object` with a null in it). Identity for pandas; for other engines
        # this costs a real conversion, which is why the caller defers it until a pushdown
        # decision actually needs it.
        engine_value = EngineAbstract(engine) if isinstance(engine, str) else engine
        resolved_engine = resolve_engine(engine_value, nodes)
        if resolved_engine in POLARS_ENGINES:
            import polars as pl
            if isinstance(nodes, pl.LazyFrame):
                schema = nodes.collect_schema()
                return {
                    str(column): dtype
                    for column, dtype in schema.items()
                    if dtype != pl.Object
                }
        probe = df_to_engine(nodes, resolved_engine, warn=False)
        # zip rather than `.items()`: pandas/cuDF expose a column-indexed Series, polars a list.
        dtypes = {str(col): dtype for col, dtype in zip(list(probe.columns), list(probe.dtypes))}
        return {
            col: dtype
            for col, dtype in dtypes.items()
            if not _object_column_holds_non_strings(probe, col, dtype)
        }
    except Exception:
        # We have a graph but could not read its schema, so we know nothing about any column.
        # An empty mapping fails every column lookup, which fails closed to the residual.
        return {}
