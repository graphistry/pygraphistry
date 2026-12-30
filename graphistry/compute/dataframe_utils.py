from typing import Any, Optional, Sequence, cast

import pandas as pd

try:  # Optional GPU dependency
    import cudf
except Exception:  # pragma: no cover
    cudf = None

from graphistry.compute.typing import DataFrameT, DomainT, SeriesT

_INT64_MAX = 2**63 - 1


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
    return cudf is not None and obj.__class__.__module__.startswith("cudf")


def df_cons(template_df: DataFrameT, data: dict) -> DataFrameT:
    if is_cudf_obj(template_df):
        return cudf.DataFrame(data)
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
    if first.__class__.__module__.startswith("cudf"):
        import cudf

        return cudf.concat(non_empty, ignore_index=True)
    return pd.concat(non_empty, ignore_index=True)


def comparable_endpoints(edges: DataFrameT, src: str, dst: str) -> DataFrameT:
    """Edges with endpoints that pandas can compare and merge: two categoricals with different categories become plain values, in a frame of only these columns."""
    if not isinstance(edges, pd.DataFrame):
        return edges
    ends = [edges[src], edges[dst]]
    if ends[0].dtype == ends[1].dtype or not all(isinstance(end.dtype, pd.CategoricalDtype) for end in ends):
        return edges
    # A missing value would turn integers into floats, which can't hold ids past 2^53
    return pd.DataFrame({end.name: end.astype(object if end.hasnans else end.cat.categories.dtype) for end in ends})


def exact_endpoint_dtypes(edges: DataFrameT, src: str, dst: str) -> DataFrameT:
    """Edges whose signed and uint64 endpoint columns share one 64-bit integer type that holds every id.

    pandas and Polars have no exact common type for such a pair: node ids built from it go
    through float64, which rounds ids past 2^53, so distinct nodes merge and joins miss.
    The pair becomes int64 when the unsigned ids fit it, else uint64 when no signed id is
    negative; otherwise, and for other frames, the edges are returned unchanged.
    """
    from graphistry.Engine import is_polars_df

    if src == dst:
        return edges
    if isinstance(edges, pd.DataFrame):
        return _pandas_exact_endpoints(edges, src, dst)
    if is_polars_df(edges):
        return _polars_exact_endpoints(edges, src, dst)
    return edges


def _exact_target(signed: SeriesT, unsigned: SeriesT) -> Optional[str]:
    """Empty or all-null columns bound nothing: pandas gives NaN or NA for their min/max, Polars None."""
    unsigned_max, signed_min = unsigned.max(), signed.min()
    if pd.isna(unsigned_max) or int(unsigned_max) <= _INT64_MAX:
        return "int64"
    if pd.isna(signed_min) or int(signed_min) >= 0:
        return "uint64"
    return None


def _pandas_exact_endpoints(edges: pd.DataFrame, src: str, dst: str) -> pd.DataFrame:
    dtypes = {col: edges[col].dtype for col in (src, dst) if col in edges.columns}
    if len(dtypes) != 2 or any(isinstance(dtype, pd.ArrowDtype) for dtype in dtypes.values()):
        return edges
    signed = [col for col, dtype in dtypes.items() if pd.api.types.is_signed_integer_dtype(dtype)]
    unsigned = [
        col for col, dtype in dtypes.items()
        if pd.api.types.is_unsigned_integer_dtype(dtype) and dtype.itemsize == 8
    ]
    if len(signed) != 1 or len(unsigned) != 1:
        return edges
    target = _exact_target(edges[signed[0]], edges[unsigned[0]])
    if target is None:
        return edges
    if any(isinstance(dtype, pd.api.extensions.ExtensionDtype) for dtype in dtypes.values()):
        target = {"int64": "Int64", "uint64": "UInt64"}[target]
    return edges.astype({src: target, dst: target})


def _polars_exact_endpoints(edges: DataFrameT, src: str, dst: str) -> DataFrameT:
    import polars as pl

    if not isinstance(edges, pl.DataFrame) or src not in edges.columns or dst not in edges.columns:
        return edges
    dtypes = {src: edges.schema[src], dst: edges.schema[dst]}
    signed = [col for col, dtype in dtypes.items() if dtype.is_signed_integer()]
    unsigned = [col for col, dtype in dtypes.items() if dtype == pl.UInt64]
    if len(signed) != 1 or len(unsigned) != 1:
        return edges
    target = _exact_target(edges[signed[0]], edges[unsigned[0]])
    if target is None:
        return edges
    cast_to = pl.Int64 if target == "int64" else pl.UInt64
    return edges.with_columns(pl.col(src).cast(cast_to), pl.col(dst).cast(cast_to))


def series_values(series: SeriesT) -> DomainT:
    if is_cudf_obj(series):
        if isinstance(series, cudf.Index):
            return series.dropna().unique()
        return cudf.Index(series.dropna().unique())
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
    if is_cudf_obj(template):
        return cudf.Index([])
    return pd.Index([])


def domain_is_empty(domain: Optional[DomainT]) -> bool:
    return domain is None or len(domain) == 0


def domain_from_values(values: Any, template: Optional[Any] = None) -> DomainT:
    if domain_is_empty(values):
        return domain_empty(template)
    if is_cudf_obj(values):
        if isinstance(values, cudf.Index):
            return values
        return cudf.Index(values)
    if isinstance(values, pd.Index):
        return values
    if is_cudf_obj(template):
        return cudf.Index(values)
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
