"""GFQL merge helpers that preserve integer payloads across unmatched rows."""

from typing import Any, Dict, List, Literal, Optional, Set, Tuple, Union, cast

from graphistry.Engine import Engine, EngineAbstract, df_to_engine, resolve_engine
from graphistry.compute.typing import DataFrameT

MergeHow = Literal["inner", "left", "right", "outer"]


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
) -> DataFrameT:
    """Merge engine-native frames without losing integer precision to null promotion.

    cuDF 26.10 may promote integer payloads from the nullable side of left/outer/right
    joins to float64. Run the native merge first; only promoted columns take a narrow
    nullable-integer recovery merge. pandas and other engines keep their native merge.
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

    left_integer_payloads: Dict[str, Any] = {}
    right_integer_payloads: Dict[str, Any] = {}
    if is_cudf:
        from cudf.api.types import is_integer_dtype as is_cudf_integer_dtype

        left_integer_payloads = {
            col: left[col].dtype for col in left.columns if col not in left_keys and is_cudf_integer_dtype(left[col].dtype)
        }
        right_integer_payloads = {
            col: right[col].dtype for col in right.columns if col not in right_keys and is_cudf_integer_dtype(right[col].dtype)
        }

    merge_args: Dict[str, Any] = {"how": how, "sort": sort, "suffixes": suffixes}
    if on is not None:
        merge_args["on"] = on
    else:
        merge_args["left_on"] = left_on
        merge_args["right_on"] = right_on
    merged = left.merge(right, **merge_args)

    def output_name(col: str, other: DataFrameT, other_keys: Set[str], suffix: str) -> str:
        return col + suffix if col in other.columns and col not in other_keys else col

    changed_left = {
        col: dtype
        for col, dtype in left_integer_payloads.items()
        if output_name(col, right, right_keys, suffixes[0]) in merged.columns
        and merged[output_name(col, right, right_keys, suffixes[0])].dtype != dtype
    }
    changed_right = {
        col: dtype
        for col, dtype in right_integer_payloads.items()
        if output_name(col, left, left_keys, suffixes[1]) in merged.columns
        and merged[output_name(col, left, left_keys, suffixes[1])].dtype != dtype
    }
    if not is_cudf or (not changed_left and not changed_right):
        return cast(DataFrameT, merged)  # hygiene-ok: native merge preserves the resolved frame engine.

    left_needed = set(left_keys) | set(changed_left)
    right_needed = set(right_keys) | set(changed_right)
    left_needed.update(col for col in right_needed if col in left.columns and col not in left_keys)
    right_needed.update(col for col in left_needed if col in right.columns and col not in right_keys)
    left_projection = left.loc[:, [col for col in left.columns if col in left_needed]].copy()
    right_projection = right.loc[:, [col for col in right.columns if col in right_needed]].copy()
    nullable_dtype = {
        "int8": "Int8",
        "int16": "Int16",
        "int32": "Int32",
        "int64": "Int64",
        "uint8": "UInt8",
        "uint16": "UInt16",
        "uint32": "UInt32",
        "uint64": "UInt64",
    }
    for col in changed_left:
        left_projection[col] = left_projection[col].astype(nullable_dtype[str(left_integer_payloads[col])])
    for col in changed_right:
        right_projection[col] = right_projection[col].astype(nullable_dtype[str(right_integer_payloads[col])])
    recovery = left_projection.merge(right_projection, **merge_args)
    if len(recovery) != len(merged):
        raise RuntimeError("cuDF merge recovery row count differed from native merge")

    for col, dtype in changed_left.items():
        out_col = output_name(col, right, right_keys, suffixes[0])
        merged[out_col] = recovery[out_col].astype(dtype).reset_index(drop=True)
    for col, dtype in changed_right.items():
        out_col = output_name(col, left, left_keys, suffixes[1])
        merged[out_col] = recovery[out_col].astype(dtype).reset_index(drop=True)
    return cast(DataFrameT, merged)  # hygiene-ok: explicit-cast -- native merge preserves the resolved input frame engine.
