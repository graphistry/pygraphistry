"""GFQL merge helpers that preserve integer payloads across unmatched rows."""

from typing import Any, Dict, List, Literal, Optional, Tuple, Union, cast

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
    resolved_engine = (
        resolve_engine(EngineAbstract.AUTO, left)
        if engine == EngineAbstract.AUTO
        else Engine(engine.value)
    )
    if resolve_engine(EngineAbstract.AUTO, left) != resolved_engine:
        left = cast(DataFrameT, df_to_engine(left, resolved_engine))  # hygiene-ok: explicit-cast -- resolved engine conversion returns an engine-dependent frame.
    if resolve_engine(EngineAbstract.AUTO, right) != resolved_engine:
        right = cast(DataFrameT, df_to_engine(right, resolved_engine))  # hygiene-ok: explicit-cast -- resolved engine conversion returns an engine-dependent frame.

    left_restore: Dict[str, Any] = {}
    right_restore: Dict[str, Any] = {}
    if resolved_engine == Engine.CUDF and how in ("left", "outer", "right"):
        from cudf.api.types import is_integer_dtype as is_cudf_integer_dtype

        left_keys = set([on] if isinstance(on, str) else on or [])
        right_keys = set([on] if isinstance(on, str) else on or [])
        if on is None:
            left_keys = set([left_on] if isinstance(left_on, str) else left_on or [])
            right_keys = set([right_on] if isinstance(right_on, str) else right_on or [])

        if how in ("right", "outer"):
            left_restore = {
                col: left[col].dtype
                for col in left.columns
                if col not in left_keys and is_cudf_integer_dtype(left[col].dtype)
            }
        if how in ("left", "outer"):
            right_restore = {
                col: right[col].dtype
                for col in right.columns
                if col not in right_keys and is_cudf_integer_dtype(right[col].dtype)
            }

        if left_restore:
            left = left.copy()
            for col in left_restore:
                left[col] = left[col].astype("str")
        if right_restore:
            right = right.copy()
            for col in right_restore:
                right[col] = right[col].astype("str")

    merge_args: Dict[str, Any] = {"how": how, "sort": sort, "suffixes": suffixes}
    if on is not None:
        merge_args["on"] = on
    else:
        merge_args["left_on"] = left_on
        merge_args["right_on"] = right_on
    merged = left.merge(right, **merge_args)

    for col, dtype in left_restore.items():
        output_col = col + suffixes[0] if col in right.columns and col not in right_keys else col
        if output_col in merged.columns:
            merged[output_col] = merged[output_col].astype(dtype)
    for col, dtype in right_restore.items():
        output_col = col + suffixes[1] if col in left.columns and col not in left_keys else col
        if output_col in merged.columns:
            merged[output_col] = merged[output_col].astype(dtype)
    return cast(DataFrameT, merged)  # hygiene-ok: explicit-cast -- native merge preserves the resolved input frame engine.
