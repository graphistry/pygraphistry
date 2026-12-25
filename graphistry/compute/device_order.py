"""Device-side write-back ordering for dense positional node ids.

Contract: when the node table's id column is exactly ``0..n-1`` in row order and a node algorithm returns one row
per node keyed by a permutation of ``0..n-1``, the result columns are attached by position instead of by a keyed
merge: scattered by vertex id on the device, or sorted by it when a value column holds nulls. Every other input is
left to the caller's keyed merge, whose row order is whatever the engine's left merge returns (cuDF does not
promise the left order). The module does not import CuPy.

Device cost: proving the node table's order allocates one boolean column; proving the output a permutation takes
one ``nunique``, which builds a temporary structure that grows with ``n``.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional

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


def _spans_zero_to_n_minus_one(ids: SeriesT, n: int) -> bool:
    """Length, integer dtype, no nulls, minimum 0 and maximum ``n-1``, refused in that order."""
    if n <= 0 or int(len(ids)) != n:
        return False
    if not pd.api.types.is_integer_dtype(ids.dtype):
        return False
    if bool(ids.isna().any()):
        return False
    return int(ids.min()) == 0 and int(ids.max()) == n - 1


def ordered_vertex_ids(ids: Optional[SeriesT]) -> bool:
    """Prove ``ids`` are ``0..n-1`` in row order: the right span, then strictly increasing (no distinct count)."""
    if ids is None or not (is_cudf_series(ids) or isinstance(ids, pd.Series)):
        return False
    n = int(len(ids))
    if not _spans_zero_to_n_minus_one(ids, n):
        return False
    # n strictly increasing integers from 0 to n-1 can only be 0, 1, ..., n-1
    later, earlier = ids.iloc[1:].reset_index(drop=True), ids.iloc[:-1].reset_index(drop=True)
    return bool((later > earlier).all())


def attach_ordered_node_columns(nodes_base: DataFrameT, out: DataFrameT, node_id: str) -> DataFrameT:
    """Attach ordered result columns by position on a fresh range index, as the keyed merge returns one.

    Both frames are proven to be in the same dense vertex order. Series assignment into a frame aligns on the
    index in cuDF and pandas, so both sides are re-indexed first: a caller index with gaps, a string index or a
    shuffled order cannot leak into the attachment. Nothing is converted through NumPy.
    """
    nodes_gdf = nodes_base.reset_index(drop=True)
    for column in (name for name in out.columns if name != node_id):
        nodes_gdf[column] = out[column].reset_index(drop=True)
    return nodes_gdf


def _scatter_by_vertex(out: "cudf.DataFrame", node_id: str, n: int) -> "cudf.DataFrame":
    """Each value column written to row ``vertex id``; ``out[node_id]`` must be a permutation of ``0..n-1``."""
    import cudf

    vertex = out[node_id]
    columns: Dict[str, "cudf.Series"] = {}
    for name in out.columns:
        if name == node_id:
            continue
        series = out[name]
        dense = cudf.Series(0, index=pd.RangeIndex(n), dtype=series.dtype)
        dense.iloc[vertex] = series
        columns[name] = dense
    return cudf.DataFrame(columns)


def device_ordered_output(out: DataFrameT, node_id: str) -> Optional[DataFrameT]:
    """The result columns in dense ``0..n-1`` vertex order, or ``None`` to leave the caller's keyed merge.

    ``None`` for anything but a cuDF frame with numeric or boolean value columns and ids that are a permutation
    of ``0..n-1``. Columns with nulls cannot be scattered into a zero-filled column, so those rows are sorted by
    vertex id instead (a sorted permutation is ``0..n-1``). The scattered frame carries no id column: the caller
    keeps the node table's.
    """
    if not _is_cudf_dataframe(out) or not is_cudf_series(out[node_id]):
        return None
    values = [name for name in out.columns if name != node_id]
    if not values or not all(pd.api.types.is_numeric_dtype(out[name].dtype) for name in values):
        return None
    n = int(len(out))
    if not _spans_zero_to_n_minus_one(out[node_id], n) or int(out[node_id].nunique()) != n:
        return None
    if any(bool(out[name].isna().any()) for name in values):
        return out.sort_values(node_id).reset_index(drop=True)
    return _scatter_by_vertex(out, node_id, n)
