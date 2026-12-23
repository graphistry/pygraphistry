"""Device-side write-back ordering for dense positional node ids.

When a node algorithm returns one row per graph node keyed by a dense positional id column (the ids are a
permutation of ``0..n-1``), the keyed hash merge that attaches the result columns to the node table can be
replaced by creating the dense row order on the device with libcudf operations only. The product path never
imports CuPy, so it pays neither the CUDA library import nor the first-use CuPy kernel compilation on the
first call:

- ``scatter``: prove the solver output ids are a permutation of ``0..n-1`` with device reductions
  (integer dtype, no nulls, min 0, max n-1, unique count n), allocate the dense result columns and scatter
  each value column by the id column with ``Series.iloc[id_column] = value_column`` (libcudf scatter);
- ``sort``: sort the result by vertex id on the device (the fallback when scatter refuses: nulls, duplicates,
  non-cuDF frames, ids outside ``0..n-1``);
- ``merge``: the existing keyed merge.

The strategy is fixed: scatter, with the device sort as the fallback when scatter refuses, and the caller's
keyed merge when the sorted result is still not dense ``0..n-1``. The positional attach only runs when the
node table's own id column is proven to be exactly ``0..n-1`` in row order, so the returned node table keeps
its original row order in every case. An ineligible result never changes behavior: the caller keeps its
keyed merge.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional

import numpy as np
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
    """Prove ``ids`` holds exactly one of each ``0..n-1`` with libcudf reductions (no nulls, integer dtype)."""
    if n <= 0 or int(len(ids)) != n:
        return False
    try:
        if not pd.api.types.is_integer_dtype(ids.dtype) or bool(ids.isna().any()):
            return False
        if int(ids.min()) != 0 or int(ids.max()) != n - 1:
            return False
        return int(ids.nunique()) == n
    except (TypeError, ValueError):
        return False


def ordered_vertex_ids(ids: Optional[SeriesT]) -> bool:
    """Prove exact positional order (values equal ``0..n-1``) without sorting, hashing, exporting or CuPy."""
    if ids is None or not (is_cudf_series(ids) or isinstance(ids, pd.Series)):
        return False
    n = int(len(ids))
    if not _positional_domain(ids, n):
        return False
    try:
        return bool(ids.is_monotonic_increasing)
    except (TypeError, ValueError):
        return False


def attach_ordered_node_columns(nodes_base: DataFrameT, out: DataFrameT, node_id: str) -> DataFrameT:
    """Attach ordered result columns positionally (both frames proven in the same dense vertex order).

    Assigns the result column itself (a device column for cuDF) instead of converting through NumPy, which
    cuDF rejects with ``copy=False`` and which would force a host round trip otherwise. ``reset_index`` keeps a
    positional cuDF column assignment aligned without touching the host; the caller only uses this when both
    frames are proven to be in dense ``0..n-1`` order.
    """
    nodes_gdf = nodes_base.copy(deep=False)
    for column in (name for name in out.columns if name != node_id):
        nodes_gdf[column] = out[column].reset_index(drop=True)
    return nodes_gdf


def scatter_dense_columns(out: DataFrameT, node_id: str) -> Optional[DataFrameT]:
    """Scatter the result columns by vertex id into dense ``0..n-1`` order with libcudf only (cuDF only).

    Returns ``None`` when the frame is not cuDF, the id column is not an integer permutation of ``0..n-1``,
    or any value column has nulls, so the caller keeps the sort/merge fallback.
    """
    if not _is_cudf_dataframe(out):
        return None
    vertex_series = out[node_id]
    if not is_cudf_series(vertex_series):
        return None
    n = int(len(out))
    if n == 0 or not _positional_domain(vertex_series, n):
        return None
    try:
        import cudf
    except ImportError:
        return None
    try:
        columns: Dict[str, Any] = {node_id: cudf.Series(range(n), dtype=vertex_series.dtype)}
    except (TypeError, ValueError):
        return None
    for name in out.columns:
        if name == node_id:
            continue
        series = out[name]
        try:
            if bool(series.isna().any()):
                return None
            dense = cudf.Series(0, index=pd.RangeIndex(n), dtype=series.dtype)
            dense.iloc[vertex_series] = series
        except (TypeError, ValueError):
            return None
        columns[name] = dense
    try:
        return cudf.DataFrame(columns)
    except (TypeError, ValueError):
        return None


def device_ordered_output(nodes_base: DataFrameT, out: DataFrameT, node_id: str) -> Optional[DataFrameT]:
    """Create the dense ``0..n-1`` output row order on the device; ``None`` means fall back to the merge.

    Scatter is the measured primary strategy; the device sort is the fallback when scatter refuses
    (non-cuDF frames, nulls, duplicates, out-of-range ids), and ``None`` leaves the caller's keyed merge when
    the sorted result is still not dense ``0..n-1``.
    """
    scattered = scatter_dense_columns(out, node_id)
    if scattered is not None:
        return scattered
    ordered = out.sort_values(node_id).reset_index(drop=True)
    return ordered if ordered_vertex_ids(ordered[node_id]) else None
