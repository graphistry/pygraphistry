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

    cuDF 26.10 promotes integer payloads from the nullable side of left/outer/right
    joins to float64. Carry those payloads as decimal text across the join, then restore
    the source integer schema. The conversion is columnar and schema-driven; pandas
    behavior and all non-cuDF engines use their native merge unchanged.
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

    # Row positions let the recovery merge gather exact source values after promotion.
    used_names = set(left.columns) | set(right.columns)
    left_position = "__gfql_left_row_position__"
    while left_position in used_names:
        left_position += "_"
    right_position = "__gfql_right_row_position__"
    while right_position in used_names or right_position == left_position:
        right_position += "_"

    left_needed = set(left_keys) | set(changed_left)
    right_needed = set(right_keys) | set(changed_right)
    # Include overlapping names to preserve the native result's suffix rules.
    left_needed.update(col for col in right_needed if col in left.columns and col not in left_keys)
    right_needed.update(col for col in left_needed if col in right.columns and col not in right_keys)
    left_projection = left.loc[:, [col for col in left.columns if col in left_needed]].copy()
    right_projection = right.loc[:, [col for col in right.columns if col in right_needed]].copy()
    left_projection[left_position] = range(len(left_projection))
    right_projection[right_position] = range(len(right_projection))
    recovery = left_projection.merge(right_projection, **merge_args)
    if len(recovery) != len(merged):
        raise RuntimeError("cuDF merge recovery row count differed from native merge")

    for col in changed_left:
        out_col = output_name(col, right, right_keys, suffixes[0])
        positions = recovery[left_position]
        matched = positions.notna()
        indices = positions.fillna(0).astype("int64")
        gathered = left[col].take(indices).reset_index(drop=True)
        merged[out_col] = gathered.where(matched.reset_index(drop=True))
    for col in changed_right:
        out_col = output_name(col, left, left_keys, suffixes[1])
        positions = recovery[right_position]
        matched = positions.notna()
        indices = positions.fillna(0).astype("int64")
        gathered = right[col].take(indices).reset_index(drop=True)
        merged[out_col] = gathered.where(matched.reset_index(drop=True))
    return cast(DataFrameT, merged)  # hygiene-ok: explicit-cast -- native merge preserves the resolved input frame engine.
