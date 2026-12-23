"""Device-side write-back ordering for dense positional node ids.

Contract: when the node table's id column is exactly ``0..n-1`` in row order and a node algorithm
returns one row per node keyed by a permutation of ``0..n-1``, the result columns are attached in
that dense order with libcudf operations on the device: scatter by vertex id, a device sort when
scatter refuses (nulls, duplicates, non-cuDF, out-of-range ids), and the caller's keyed merge
otherwise. The node table's row order is preserved in every case. The module does not import CuPy.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional

import pandas as pd

from graphistry.compute.typing import DataFrameT, SeriesT
from graphistry.Engine import is_cudf_series

if TYPE_CHECKING:
    import cudf
    from typing_extensions import TypeGuard


def _is_cudf_dataframe(frame: object) -> "TypeGuard[cudf.DataFrame]":
    try:
        import cudf
    except ImportError:
        return False
    return isinstance(frame, cudf.DataFrame)


def _positional_domain(ids: SeriesT, n: int) -> bool:
    """Prove ``ids`` holds exactly one of each ``0..n-1`` (integer dtype, no nulls, min 0, max n-1, unique n)."""
    if n <= 0 or int(len(ids)) != n:
        return False
    if not pd.api.types.is_integer_dtype(ids.dtype):
        return False
    if bool(ids.isna().any()):
        return False
    if int(ids.min()) != 0 or int(ids.max()) != n - 1:
        return False
    return int(ids.nunique()) == n


def ordered_vertex_ids(ids: Optional[SeriesT]) -> bool:
    """Prove exact positional order (values equal ``0..n-1``) without sorting, hashing, exporting or CuPy."""
    if ids is None or not (is_cudf_series(ids) or isinstance(ids, pd.Series)):
        return False
    if not _positional_domain(ids, int(len(ids))):
        return False
    return bool(ids.is_monotonic_increasing)


def attach_ordered_node_columns(nodes_base: DataFrameT, out: DataFrameT, node_id: str) -> DataFrameT:
    """Attach ordered result columns positionally on a fresh range index, like the keyed merge.

    Both frames are proven in the same dense vertex order. Series assignment into a frame aligns on the
    index in cuDF and pandas, and the keyed merge returns a fresh range index, so both sides are
    re-indexed first: a caller index with gaps, a string index or a shuffled order cannot leak into the
    attachment. The result column itself (a device column for cuDF) is assigned without converting
    through NumPy.
    """
    nodes_gdf = nodes_base.reset_index(drop=True)
    for column in (name for name in out.columns if name != node_id):
        nodes_gdf[column] = out[column].reset_index(drop=True)
    return nodes_gdf


def scatter_dense_columns(out: DataFrameT, node_id: str) -> Optional[DataFrameT]:
    """Scatter the result columns by vertex id into dense ``0..n-1`` order with libcudf only (cuDF only).

    Returns ``None`` when ``out`` is not a cuDF frame, the id column is not an integer permutation of
    ``0..n-1``, or any value column has nulls; the caller then keeps the sort or keyed merge fallback.
    """
    if not _is_cudf_dataframe(out):
        return None
    vertex_series = out[node_id]
    if not is_cudf_series(vertex_series):
        return None
    n = int(len(out))
    if n == 0 or not _positional_domain(vertex_series, n):
        return None
    import cudf

    columns: Dict[str, Any] = {node_id: cudf.Series(range(n), dtype=vertex_series.dtype)}
    for name in out.columns:
        if name == node_id:
            continue
        series = out[name]
        if bool(series.isna().any()):
            return None
        dense = cudf.Series(0, index=pd.RangeIndex(n), dtype=series.dtype)
        dense.iloc[vertex_series] = series
        columns[name] = dense
    return cudf.DataFrame(columns)


def device_ordered_output(nodes_base: DataFrameT, out: DataFrameT, node_id: str) -> Optional[DataFrameT]:
    """Create the dense ``0..n-1`` output row order on the device; ``None`` means fall back to the merge.

    Scatter is the primary strategy; the device sort runs when scatter refuses (nulls, duplicates, non-cuDF,
    out-of-range ids), and ``None`` leaves the caller's keyed merge when the sorted result is still not dense
    ``0..n-1``.
    """
    scattered = scatter_dense_columns(out, node_id)
    if scattered is not None:
        return scattered
    ordered = out.sort_values(node_id).reset_index(drop=True)
    return ordered if ordered_vertex_ids(ordered[node_id]) else None
