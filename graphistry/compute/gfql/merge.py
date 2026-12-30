"""GFQL merge helpers that preserve integer payloads across unmatched rows."""

from typing import Any, Dict, List, Literal, Optional, Protocol, Sequence, Set, Tuple, TypeVar, Union, cast

from graphistry.Engine import Engine, EngineAbstract, df_to_engine, resolve_engine
from graphistry.compute.typing import DataFrameT

MergeHow = Literal["inner", "left", "right", "outer"]
_FLOAT64_EXACT_INT_MAX = 2 ** 53  # float64 holds every integer up to here exactly
_DtypeT = TypeVar("_DtypeT")


class _IntegerDtypeSchema(Protocol):
    kind: str
    itemsize: int


def _merge_output_name(col: str, other_columns: Set[str], suffix: str) -> str:
    """Return a payload's merged name using pandas/cuDF suffix rules."""
    return col + suffix if col in other_columns else col


def _changed_integer_payloads(
    payload_dtypes: Dict[str, _DtypeT],
    other_columns: Set[str],
    merged_dtypes: Dict[str, object],
    suffix: str,
) -> Dict[str, _DtypeT]:
    """Select source integer payloads whose merged output dtype was promoted."""
    changed: Dict[str, _DtypeT] = {}
    for col, dtype in payload_dtypes.items():
        out_col = _merge_output_name(col, other_columns, suffix)
        if out_col in merged_dtypes and merged_dtypes[out_col] != dtype:
            changed[col] = dtype
    return changed


def _nullable_integer_dtype_name(dtype: _IntegerDtypeSchema) -> str:
    """Return nullable integer spelling from the signedness and width schema."""
    nullable_dtype_names = {
        ("i", 1): "Int8",
        ("i", 2): "Int16",
        ("i", 4): "Int32",
        ("i", 8): "Int64",
        ("u", 1): "UInt8",
        ("u", 2): "UInt16",
        ("u", 4): "UInt32",
        ("u", 8): "UInt64",
    }
    return nullable_dtype_names[(dtype.kind, dtype.itemsize)]


def _recover_promoted_integer_payloads(
    left: DataFrameT,
    right: DataFrameT,
    merged: DataFrameT,
    changed_left: Dict[str, _IntegerDtypeSchema],
    changed_right: Dict[str, _IntegerDtypeSchema],
    left_columns: Set[str],
    right_columns: Set[str],
    merge_args: Dict[str, Any],  # hygiene-ok: explicit-any -- engine-native merge kwargs are heterogeneous by API
    suffixes: Tuple[str, str],
) -> DataFrameT:
    """Repeat an eligible merge with nullable integer inputs, then restore source dtypes."""
    if not changed_left and not changed_right:
        return merged

    nullable_dtypes: Dict[_IntegerDtypeSchema, str] = {}
    for dtype in list(changed_left.values()) + list(changed_right.values()):
        if dtype not in nullable_dtypes:
            nullable_dtypes[dtype] = _nullable_integer_dtype_name(dtype)

    left_recovery = left.copy(deep=False) if changed_left else left
    right_recovery = right.copy(deep=False) if changed_right else right
    for col, dtype in changed_left.items():
        left_recovery[col] = left[col].astype(nullable_dtypes[dtype])
    for col, dtype in changed_right.items():
        right_recovery[col] = right[col].astype(nullable_dtypes[dtype])
    recovered = left_recovery.merge(right_recovery, **merge_args)

    for col, dtype in changed_left.items():
        out_col = _merge_output_name(col, right_columns, suffixes[0])
        recovered[out_col] = recovered[out_col].astype(dtype)
    for col, dtype in changed_right.items():
        out_col = _merge_output_name(col, left_columns, suffixes[1])
        recovered[out_col] = recovered[out_col].astype(dtype)
    return recovered


def gfql_merge_preserve_integer_payloads(
    left: DataFrameT,
    right: DataFrameT,
    *,
    on: Optional[Union[str, List[str]]] = None,
    left_on: Optional[Union[str, List[str]]] = None,
    right_on: Optional[Union[str, List[str]]] = None,
    how: MergeHow = "inner",
    engine: Union[Engine, EngineAbstract] = EngineAbstract.AUTO,
    sort: bool = False,
    suffixes: Tuple[str, str] = ("_x", "_y"),
    left_non_payload_columns: Optional[Set[str]] = None,
    right_non_payload_columns: Optional[Set[str]] = None,
) -> DataFrameT:
    """Merge engine-native frames without losing integer precision to null promotion.

    cuDF 26.10 may promote integer payloads from the nullable side of left/outer/right
    joins to float64; pandas promotes NumPy int64/uint64 payloads to float64 when an
    unmatched row introduces NaN, silently rounding integers beyond +/-2**53.
    Run the native merge first; only promoted payload columns take a second merge with
    nullable integer inputs (cuDF restores source dtypes; pandas keeps Int64/UInt64
    only for 64-bit integer columns whose values exceed float64 exact precision).
    Callers may exclude internal marker/order columns that do not carry user values.
    """
    if on is not None and (left_on is not None or right_on is not None):
        raise ValueError("Cannot specify both 'on' and 'left_on'/'right_on'")
    if on is None and (left_on is None or right_on is None):
        raise ValueError("Must specify either 'on' or both 'left_on' and 'right_on'")

    if isinstance(engine, str):
        engine = EngineAbstract(engine)
    if engine == EngineAbstract.AUTO:
        resolved_engine = resolve_engine(EngineAbstract.AUTO, left)
        right_engine = resolve_engine(EngineAbstract.AUTO, right)
        if right_engine != resolved_engine:
            right = cast(DataFrameT, df_to_engine(right, resolved_engine))  # hygiene-ok: explicit-cast -- engine conversion returns an engine-dependent frame.
    else:
        # Explicit engine means the internal caller already resolved both frames.
        resolved_engine = Engine(engine.value)

    is_nullable_how = how in ("left", "outer", "right")
    is_cudf = resolved_engine == Engine.CUDF and is_nullable_how
    is_pandas_nullable = resolved_engine == Engine.PANDAS and is_nullable_how
    left_keys = set([on] if isinstance(on, str) else on or [])
    right_keys = set([on] if isinstance(on, str) else on or [])
    if on is None:
        left_keys = set([left_on] if isinstance(left_on, str) else left_on or [])
        right_keys = set([right_on] if isinstance(right_on, str) else right_on or [])

    left_non_payloads = left_non_payload_columns or set()
    right_non_payloads = right_non_payload_columns or set()
    left_integer_payloads: Dict[str, _IntegerDtypeSchema] = {}
    right_integer_payloads: Dict[str, _IntegerDtypeSchema] = {}
    if is_cudf:
        from cudf.api.types import is_integer_dtype as is_cudf_integer_dtype

        left_integer_payloads = {
            col: left[col].dtype for col in left.columns
            if col not in left_keys and col not in left_non_payloads and is_cudf_integer_dtype(left[col].dtype)
        }
        right_integer_payloads = {
            col: right[col].dtype for col in right.columns
            if col not in right_keys and col not in right_non_payloads and is_cudf_integer_dtype(right[col].dtype)
        }

    merge_args: Dict[str, Any] = {"how": how, "sort": sort, "suffixes": suffixes}
    if on is not None:
        merge_args["on"] = on
    else:
        merge_args["left_on"] = left_on
        merge_args["right_on"] = right_on
    merged = left.merge(right, **merge_args)

    if is_pandas_nullable:
        import pandas as pd

        if isinstance(merged, pd.DataFrame):
            left_columns = set(left.columns)
            right_columns = set(right.columns)
            exact_left = (
                _pandas_promoted_exact_int_dtypes(
                    left,
                    merged,
                    excluded_cols=left_keys | left_non_payloads,
                    other_columns=right_columns,
                    suffix=suffixes[0],
                )
                if how in ("right", "outer")
                else {}
            )
            exact_right = (
                _pandas_promoted_exact_int_dtypes(
                    right,
                    merged,
                    excluded_cols=right_keys | right_non_payloads,
                    other_columns=left_columns,
                    suffix=suffixes[1],
                )
                if how in ("left", "outer")
                else {}
            )
            if exact_left or exact_right:
                del merged
                left_recovery = left.copy(deep=False) if exact_left else left
                right_recovery = right.copy(deep=False) if exact_right else right
                for col, nullable_dtype in exact_left.items():
                    left_recovery[col] = left[col].astype(nullable_dtype)
                for col, nullable_dtype in exact_right.items():
                    right_recovery[col] = right[col].astype(nullable_dtype)
                return left_recovery.merge(right_recovery, **merge_args)
        return cast(DataFrameT, merged)  # hygiene-ok: explicit-cast -- native pandas merge result.

    if not is_cudf:
        return cast(DataFrameT, merged)  # hygiene-ok: explicit-cast -- native non-cuDF merge result.

    left_columns = set(left.columns)
    right_columns = set(right.columns)
    merged_columns = set(merged.columns)
    merged_dtypes: Dict[str, object] = {}
    for col in left_integer_payloads:
        out_col = _merge_output_name(col, right_columns, suffixes[0])
        if out_col in merged_columns:
            merged_dtypes[out_col] = merged[out_col].dtype
    for col in right_integer_payloads:
        out_col = _merge_output_name(col, left_columns, suffixes[1])
        if out_col in merged_columns:
            merged_dtypes[out_col] = merged[out_col].dtype
    changed_left = _changed_integer_payloads(
        left_integer_payloads, right_columns, merged_dtypes, suffixes[0]
    )
    changed_right = _changed_integer_payloads(
        right_integer_payloads, left_columns, merged_dtypes, suffixes[1]
    )
    return _recover_promoted_integer_payloads(
        left,
        right,
        merged,
        changed_left,
        changed_right,
        left_columns,
        right_columns,
        merge_args,
        suffixes,
    )


def _pandas_promoted_exact_int_dtypes(
    source: DataFrameT,
    joined: DataFrameT,
    *,
    excluded_cols: Set[str],
    other_columns: Set[str],
    suffix: str,
) -> Dict[str, str]:
    """Return nullable dtypes for 64-bit integer columns promoted to float64 with precision loss."""
    if len(source) == 0:
        return {}
    import numpy as np
    import pandas as pd

    exact_dtypes: Dict[str, str] = {}
    for col in source.columns:
        if col in excluded_cols or col in exact_dtypes:
            continue
        values = source[col]
        if not isinstance(values, pd.Series):
            continue
        dtype = values.dtype
        out_col = _merge_output_name(col, other_columns, suffix)
        if out_col not in joined.columns:
            continue
        out_values = joined[out_col]
        if not isinstance(out_values, pd.Series):
            continue
        if (
            not isinstance(dtype, np.dtype)
            or not pd.api.types.is_integer_dtype(dtype)
            or dtype.itemsize < 8
            or not pd.api.types.is_float_dtype(out_values.dtype)
        ):
            continue
        if int(values.max()) > _FLOAT64_EXACT_INT_MAX or int(values.min()) < -_FLOAT64_EXACT_INT_MAX:
            exact_dtypes[col] = "UInt64" if pd.api.types.is_unsigned_integer_dtype(dtype) else "Int64"
    return exact_dtypes


def pandas_join_preserve_integer_payloads(
    left: DataFrameT,
    right: DataFrameT,
    *,
    how: MergeHow = "left",
) -> DataFrameT:
    """Index-aligned pandas DataFrame.join that preserves 64-bit integer payloads beyond 2**53."""
    import pandas as pd

    joined = left.join(right, how=how)
    if how not in ("left", "outer", "right") or not isinstance(joined, pd.DataFrame):
        return joined
    left_columns = set(left.columns)
    right_columns = set(right.columns)
    exact_left = (
        _pandas_promoted_exact_int_dtypes(
            left, joined, excluded_cols=set(), other_columns=right_columns, suffix=""
        )
        if how in ("right", "outer")
        else {}
    )
    exact_right = (
        _pandas_promoted_exact_int_dtypes(
            right, joined, excluded_cols=set(), other_columns=left_columns, suffix=""
        )
        if how in ("left", "outer")
        else {}
    )
    if not exact_left and not exact_right:
        return joined
    del joined
    left_recovery = left.copy(deep=False) if exact_left else left
    right_recovery = right.copy(deep=False) if exact_right else right
    for col, nullable_dtype in exact_left.items():
        left_recovery[col] = left[col].astype(nullable_dtype)
    for col, nullable_dtype in exact_right.items():
        right_recovery[col] = right[col].astype(nullable_dtype)
    return left_recovery.join(right_recovery, how=how)


def pandas_left_join_exact_int_dtypes(
    right_payload: DataFrameT,
    joined: DataFrameT,
    join_cols: Sequence[str],
) -> Dict[str, str]:
    """Nullable dtypes for 64-bit integer payload columns promoted to float64 by a pandas left join.

    pandas represents unmatched rows as NaN, promoting int64/uint64 payload columns to float64,
    which is exact only up to 2**53. Columns whose values all fit in float64 keep float64.
    """
    return _pandas_promoted_exact_int_dtypes(
        right_payload,
        joined,
        excluded_cols=set(join_cols),
        other_columns=set(),
        suffix="",
    )
