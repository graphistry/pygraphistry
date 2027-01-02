"""GFQL merge helpers that preserve integer payloads across unmatched rows."""

from typing import Any, Dict, List, Literal, Optional, Protocol, Sequence, Set, Tuple, TypeVar, Union, cast

from graphistry.Engine import Engine, EngineAbstract, df_to_engine, resolve_engine, without_index_names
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
    joins to float64. Run the native merge first; only promoted payload columns take a
    second full merge with nullable integer inputs, then restore source dtypes (int64
    with a null mask when unmatched). Callers may exclude internal marker/order columns
    that are consumed only for nullness or sorting and do not carry user values.
    pandas and other engines keep their native merge.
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

    is_cudf = resolved_engine == Engine.CUDF and how in ("left", "outer", "right")
    left_keys = set([on] if isinstance(on, str) else on or [])
    right_keys = set([on] if isinstance(on, str) else on or [])
    if on is None:
        left_keys = set([left_on] if isinstance(left_on, str) else left_on or [])
        right_keys = set([right_on] if isinstance(right_on, str) else right_on or [])

    left_integer_payloads: Dict[str, _IntegerDtypeSchema] = {}
    right_integer_payloads: Dict[str, _IntegerDtypeSchema] = {}
    if is_cudf:
        from cudf.api.types import is_integer_dtype as is_cudf_integer_dtype

        left_non_payloads = left_non_payload_columns or set()
        right_non_payloads = right_non_payload_columns or set()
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
    left = without_index_names(left, left_keys)
    right = without_index_names(right, right_keys)
    merged = left.merge(right, **merge_args)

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


def pandas_left_join_exact_int_dtypes(
    right_payload: DataFrameT,
    joined: DataFrameT,
    join_cols: Sequence[str],
) -> Dict[str, str]:
    """Nullable dtypes for 64-bit integer payload columns promoted to float64 by a pandas left join.

    pandas represents unmatched rows as NaN, promoting int64/uint64 payload columns to float64,
    which is exact only up to 2**53. Columns whose values all fit in float64 keep float64.
    """
    if len(right_payload) == 0:
        return {}
    import numpy as np
    import pandas as pd

    exact_dtypes: Dict[str, str] = {}
    for col in right_payload.columns:
        dtype = right_payload[col].dtype
        if (
            col in join_cols
            or not isinstance(dtype, np.dtype)
            or not pd.api.types.is_integer_dtype(dtype)
            or dtype.itemsize < 8
            or not pd.api.types.is_float_dtype(joined[col].dtype)
        ):
            continue
        values = right_payload[col]
        if int(values.max()) > _FLOAT64_EXACT_INT_MAX or int(values.min()) < -_FLOAT64_EXACT_INT_MAX:
            exact_dtypes[col] = "UInt64" if pd.api.types.is_unsigned_integer_dtype(dtype) else "Int64"
    return exact_dtypes
