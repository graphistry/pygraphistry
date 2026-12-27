import sys
from types import ModuleType
from typing import Any, Optional, Protocol, Sequence, cast, runtime_checkable

import pandas as pd

from graphistry.compute.typing import DataFrameT, DomainT, SeriesT


@runtime_checkable
class _CuDFTypes(Protocol):
    DataFrame: type
    Series: type
    Index: type


def loaded_cudf() -> Optional[ModuleType]:
    """Inspect an already initialized cuDF without importing it during CPU dispatch."""
    module = sys.modules.get("cudf")
    if module is None:
        return None
    try:
        if not isinstance(module, _CuDFTypes):
            return None
        classes = (module.DataFrame, module.Series, module.Index)
    except (ImportError, OSError, RuntimeError):
        return None
    return module if all(isinstance(cls, type) for cls in classes) else None


def _cudf_for(obj: object) -> Optional[ModuleType]:  # hygiene-ok: object-annotation -- runtime check accepts arbitrary CPU and GPU values
    module = loaded_cudf()
    if module is not None and isinstance(obj, (module.DataFrame, module.Series, module.Index)):
        return module
    return None


def dbg_df(df: Optional[Any]) -> str:
    """Safe debug repr for any DataFrame — avoids __repr__/__str__ which triggers numba/CUDA in RAPIDS 25.x.

    Always wrap call sites with `if logger.isEnabledFor(logging.DEBUG):` — Python evaluates
    function arguments eagerly, so dbg_df() runs even at INFO level without that guard.
    """
    if df is None:
        return 'None'
    try:
        return f'{type(df).__name__}[{len(df)}]'
    except Exception:
        return type(df).__name__


def is_cudf_obj(obj: object) -> bool:
    return _cudf_for(obj) is not None


def df_cons(template_df: DataFrameT, data: dict) -> DataFrameT:
    cudf_mod = _cudf_for(template_df)
    if cudf_mod is not None:
        return cudf_mod.DataFrame(data)
    return pd.DataFrame(data)


def column_frame(df: DataFrameT, col: str) -> DataFrameT:
    return cast(DataFrameT, df[[col]])


def column_values(df: DataFrameT, col: str) -> SeriesT:
    return cast(SeriesT, df[col])


def concat_frames(frames: Sequence[DataFrameT]) -> Optional[DataFrameT]:
    non_empty = [f for f in frames if f is not None and len(f) > 0]
    if not non_empty:
        return None
    if len(non_empty) == 1:
        return non_empty[0]
    first = non_empty[0]
    if (cudf := _cudf_for(first)) is not None:
        return cudf.concat(non_empty, ignore_index=True)
    return pd.concat(non_empty, ignore_index=True)


def series_values(series: SeriesT) -> DomainT:
    cudf_mod = _cudf_for(series)
    if cudf_mod is not None:
        if isinstance(series, cudf_mod.Index):
            return series.dropna().unique()
        return cudf_mod.Index(series.dropna().unique())
    if isinstance(series, pd.Index):
        return series.dropna().unique()
    if hasattr(series, "to_pandas"):
        pandas_series = series.to_pandas()
    elif isinstance(series, pd.Series):
        pandas_series = series
    else:
        pandas_series = pd.Series(series)
    return pd.Index(pandas_series.dropna().unique())


def domain_empty(template: Optional[Any] = None) -> DomainT:
    cudf_mod = _cudf_for(template)
    if cudf_mod is not None:
        return cudf_mod.Index([])
    return pd.Index([])


def domain_is_empty(domain: Optional[DomainT]) -> bool:
    return domain is None or len(domain) == 0


def domain_from_values(values: Any, template: Optional[Any] = None) -> DomainT:
    if domain_is_empty(values):
        return domain_empty(template)
    cudf_mod = _cudf_for(values)
    if cudf_mod is not None:
        if isinstance(values, cudf_mod.Index):
            return values
        return cudf_mod.Index(values)
    if isinstance(values, pd.Index):
        return values
    cudf_mod = _cudf_for(template)
    if cudf_mod is not None:
        return cudf_mod.Index(values)
    return pd.Index(values)


def _domain_op(left: Optional[DomainT], right: Optional[DomainT], op: str) -> DomainT:
    if left is None or len(left) == 0:
        if op == "union":
            return right if right is not None else domain_empty(left)
        if op == "intersection":
            return domain_empty(left if left is not None else right)
        return domain_empty(left)
    if right is None or len(right) == 0:
        return domain_empty(left) if op == "intersection" else left
    if isinstance(left, pd.Index) or not is_cudf_obj(left):
        return getattr(left, op)(right)
    method = getattr(left, op)
    try:
        return method(right, sort=False)
    except TypeError:
        return method(right)


def domain_intersect(left: Optional[DomainT], right: Optional[DomainT]) -> DomainT:
    return _domain_op(left, right, "intersection")


def domain_union(left: Optional[DomainT], right: Optional[DomainT]) -> DomainT:
    return _domain_op(left, right, "union")


def domain_diff(left: Optional[DomainT], right: Optional[DomainT]) -> DomainT:
    return _domain_op(left, right, "difference")


def domain_union_all(domains: Sequence[Optional[DomainT]]) -> Optional[DomainT]:
    out = None
    for domain in domains:
        if not domain_is_empty(domain):
            out = domain if out is None else domain_union(out, domain)
    return out


def domain_to_frame(template_df: DataFrameT, domain: Optional[DomainT], col: str) -> DataFrameT:
    if domain is None:
        return df_cons(template_df, {col: []})
    return df_cons(template_df, {col: domain})
