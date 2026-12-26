"""Vectorized CSR lookup — searchsorted membership + range-expansion gather.

Given a frontier of seed ids, return the edge **row positions** of all incident
edges, with no full edge scan and no per-seed Python loop. Works identically on
numpy (pandas/polars) and cupy (cudf) arrays.
"""
from __future__ import annotations

from typing import Any, Optional, Tuple

from graphistry.Engine import is_cupy_array

from .registry import AdjacencyIndex, NodeIdIndex, NodePropIndex
from .types import ArrayLike, ArrayNamespace


def _align_query(
    values: ArrayLike, keys: ArrayLike, xp: ArrayNamespace
) -> Tuple[ArrayLike, ArrayLike, Optional[ArrayLike]]:
    """``(values, keys, in_range)`` ready for searchsorted plus an equality check.

    Same dtype: unchanged. Otherwise both sides widen to a common dtype (never narrow the query: an
    int64 id cast to int32 keys wraps and false-matches), except uint64 against a signed width,
    whose common dtype is float64 and would merge ids beyond 2**53. There the queries the key dtype
    cannot represent are masked out, the rest are cast to the key dtype (exact) and ``in_range``
    marks them; the keys are not converted and the caller reports the original query ids.
    """
    if values.dtype == keys.dtype:
        return values, keys, None
    if values.dtype.kind == "f" and keys.dtype.kind in "iu":
        # Promoting to float64 merges integer ids above 2**53; mask inexact floats.
        bits = 8 * keys.dtype.itemsize
        low = float(-(1 << (bits - 1))) if keys.dtype.kind == "i" else 0.0
        high = float(1 << (bits - 1)) if keys.dtype.kind == "i" else float(1 << bits)
        bounded = ~(values < low) & (values < high)
        safe = xp.where(bounded, values, values.dtype.type(0)).astype(keys.dtype)
        in_range = bounded & (safe.astype(values.dtype) == values)
        return safe, keys, in_range
    if values.dtype.kind in "iu" and keys.dtype.kind == "f":
        # Mask integers not exactly representable in the float key dtype.
        as_float = values.astype(keys.dtype)
        bits = 8 * values.dtype.itemsize
        low = float(-(1 << (bits - 1))) if values.dtype.kind == "i" else 0.0
        high = float(1 << (bits - 1)) if values.dtype.kind == "i" else float(1 << bits)
        bounded = ~(as_float < low) & (as_float < high)
        back = xp.where(bounded, as_float, keys.dtype.type(0)).astype(values.dtype)
        in_range = bounded & (back == values)
        return xp.where(in_range, as_float, keys.dtype.type(0)), keys, in_range
    common = xp.promote_types(values.dtype, keys.dtype)
    if common.kind != "f" or values.dtype.kind not in "iu" or keys.dtype.kind not in "iu":
        return values.astype(common), keys.astype(common), None
    if values.dtype.kind == "u":
        in_range = values <= values.dtype.type((1 << (8 * keys.dtype.itemsize - 1)) - 1)
    else:
        in_range = values > -1
    safe = xp.where(in_range, values, values.dtype.type(0))
    return safe.astype(keys.dtype), keys, in_range


def lookup_edge_rows(index: AdjacencyIndex, frontier: ArrayLike, xp: ArrayNamespace) -> Tuple[ArrayLike, ArrayLike]:
    """frontier (backend array of seed ids, deduped) -> (edge_rows, matched_ids).

    ``edge_rows``  = row positions of all edges incident to the frontier.
    ``matched_ids`` = the subset of ``frontier`` that has >=1 incident edge
                      (needed to reproduce hop()'s first-hop visited semantics).

    Steps (all vectorized):
      pos   = searchsorted(keys, frontier)         # candidate group per seed
      hit   = keys[pos] == frontier                # membership verify
      [start,end) = group_offsets[pos], [pos+1]    # CSR slice per hit
      flat  = expand each [start,end) range        # ordered CSR offsets
      rows  = row_positions[flat]
    """
    keys = index.keys_sorted
    empty = index.row_positions[:0]
    U = int(keys.shape[0])
    if U == 0 or int(frontier.shape[0]) == 0:
        return empty, frontier[:0]

    # Widening a sorted int array preserves order, so searchsorted stays valid.
    f, keys, in_range = _align_query(frontier, keys, xp)

    # A singleton frontier expands one CSR bucket; retain independent result buffers.
    if in_range is None and index.backend == "cupy" and int(f.shape[0]) == 1:
        positions = _csr_hit_positions(keys, f, xp)
        if int(positions.shape[0]) == 0:
            return empty, f[:0]
        bucket_start, bucket_end = _csr_single_group_bounds(index, positions)
        return index.row_positions[bucket_start:bucket_end].copy(), f.copy()

    pos = xp.searchsorted(keys, f)
    pos_clipped = xp.where(pos < U, pos, U - 1)
    hit = keys[pos_clipped] == f
    if in_range is not None:
        hit = hit & in_range
    matched_ids = (f if in_range is None else frontier)[hit]
    pos_hit = pos_clipped[hit]
    if int(pos_hit.shape[0]) == 0:
        return empty, matched_ids

    start = index.group_offsets[pos_hit]
    end = index.group_offsets[pos_hit + 1]
    counts = end - start
    total = int(counts.sum())
    if total == 0:
        return empty, matched_ids

    flat = _expand_ranges(start, counts, total, xp)
    return index.row_positions[flat], matched_ids



def _expand_ranges_cupy(start: ArrayLike, counts: ArrayLike, total: int, xp: ArrayNamespace) -> ArrayLike:
    """Concatenate nonempty CSR ranges in probe order, including repeated groups.

    Interior positions advance by one. At each range boundary, jump from the
    previous range's last position to the next start. A prefix sum then gives
    all row offsets without a segment array or per-row offset gathers.
    """
    steps = xp.ones(total, dtype=xp.int64)
    if total == 0:
        return steps
    steps[:1] = start[:1]
    if int(start.shape[0]) > 1:
        starts = start if start.dtype == xp.int64 else start.astype(xp.int64)
        sizes = counts if counts.dtype == xp.int64 else counts.astype(xp.int64)
        steps[xp.cumsum(sizes[:-1])] = starts[1:] - starts[:-1] - sizes[:-1] + 1
    return xp.cumsum(steps)


def _expand_ranges(start: ArrayLike, counts: ArrayLike, total: int, xp: ArrayNamespace) -> ArrayLike:
    """Concatenate CSR ranges. Each group has at least one row."""
    if is_cupy_array(start):
        return _expand_ranges_cupy(start, counts, total, xp)

    out_off = xp.cumsum(counts) - counts          # output start of each group
    seg = xp.zeros(total, dtype=xp.int64)
    if int(out_off.shape[0]) > 1:
        seg[out_off[1:]] = 1
    seg = xp.cumsum(seg)                            # group index per output position
    pos_in = xp.arange(total, dtype=xp.int64) - out_off[seg]
    return start[seg] + pos_in


def lookup_node_rows(index: NodeIdIndex, ids: ArrayLike, xp: ArrayNamespace) -> ArrayLike:
    """ids (backend array) -> node row positions for those that exist (in id order
    of the index hits). Used to materialize node rows for a result id set."""
    keys = index.keys_sorted
    U = int(keys.shape[0])
    if U == 0 or int(ids.shape[0]) == 0:
        return index.row_positions[:0]
    f, keys, in_range = _align_query(ids, keys, xp)
    pos = xp.searchsorted(keys, f)
    pos_clipped = xp.where(pos < U, pos, U - 1)
    hit = keys[pos_clipped] == f
    if in_range is not None:
        hit = hit & in_range
    return index.row_positions[pos_clipped[hit]]


def _csr_hit_positions(keys: ArrayLike, values: ArrayLike, xp: ArrayNamespace) -> ArrayLike:
    """Group positions in ``keys`` for the ``values`` that are actually present.

    The shared front half of every CSR probe: promote to a common dtype (never
    narrow — an int64 id cast to int32 keys wraps and false-matches), searchsorted,
    then verify membership. Returns the matched group positions.
    """
    U = int(keys.shape[0])
    if U == 0 or int(values.shape[0]) == 0:
        return xp.zeros(0, dtype=xp.int64)
    values, keys, in_range = _align_query(values, keys, xp)
    if in_range is not None:
        positions = xp.searchsorted(keys, values)
        clipped = xp.where(positions < U, positions, U - 1)
        return clipped[in_range & (keys[clipped] == values)]
    import numpy as np
    if isinstance(keys, np.ndarray) and isinstance(values, np.ndarray) and values.size == 1:
        value = values[0]
        position = keys.searchsorted(value)
        if position < U and keys[position] == value:
            return xp.asarray([position], dtype=xp.int64)
        return xp.zeros(0, dtype=xp.int64)
    if int(values.shape[0]) == 1:
        import cupy as cp
        # Only a query position crosses the device boundary, never source rows.
        position = int(cp.asnumpy(xp.searchsorted(keys, values))[0])
        if position < U and keys[position] == values[0]:
            return xp.asarray([position], dtype=xp.int64)
        return xp.zeros(0, dtype=xp.int64)
    pos = xp.searchsorted(keys, values)
    clipped = xp.where(pos < U, pos, U - 1)
    return clipped[keys[clipped] == values]


def _csr_group_sizes(index: Any, positions: ArrayLike) -> ArrayLike:
    """Row count of each CSR group named by ``positions``."""
    return index.group_offsets[positions + 1] - index.group_offsets[positions]


def _csr_single_group_bounds(index: Any, positions: ArrayLike) -> Tuple[int, int]:  # hygiene-ok: explicit-any -- shares the existing CSR interface for property and adjacency records
    """Read one CSR bucket's bounds; GPU probes transfer only three integers."""
    if index.backend == "cupy":
        import cupy as cp
        group = int(cp.asnumpy(positions)[0])
        bounds = cp.asnumpy(index.group_offsets[group:group + 2])
        return int(bounds[0]), int(bounds[1])
    import numpy as np
    group = int(np.asarray(positions)[0])
    return int(index.group_offsets[group]), int(index.group_offsets[group + 1])


def csr_match_count(index: Any, values: ArrayLike, xp: ArrayNamespace) -> int:
    """How many rows a CSR gather of ``values`` would return — offsets only, no
    gather. The planner's free selectivity/degree estimate."""
    positions = _csr_hit_positions(index.keys_sorted, values, xp)
    if int(positions.shape[0]) == 0:
        return 0
    if int(positions.shape[0]) == 1:
        bucket_start, bucket_end = _csr_single_group_bounds(index, positions)
        return bucket_end - bucket_start
    return int(_csr_group_sizes(index, positions).sum())


def csr_gather_rows(index: Any, values: ArrayLike, xp: ArrayNamespace, *, group_positions: Optional[ArrayLike] = None, group_sizes: Optional[ArrayLike] = None, match_count: Optional[int] = None) -> ArrayLike:
    """Row positions of every row whose key is in ``values`` (CSR range expansion)."""
    positions = group_positions if group_positions is not None else _csr_hit_positions(index.keys_sorted, values, xp)
    empty = index.row_positions[:0]
    if int(positions.shape[0]) == 0:
        return empty
    if int(positions.shape[0]) == 1:
        bucket_start, bucket_end = _csr_single_group_bounds(index, positions)
        return index.row_positions[bucket_start:bucket_end]
    start = index.group_offsets[positions]
    counts = group_sizes if group_sizes is not None else _csr_group_sizes(index, positions)
    total = match_count if match_count is not None else int(counts.sum())
    if total == 0:
        return empty
    return index.row_positions[_expand_ranges(start, counts, total, xp)]


def lookup_prop_rows(index: NodePropIndex, values: ArrayLike, xp: ArrayNamespace, *, group_positions: Optional[ArrayLike] = None, group_sizes: Optional[ArrayLike] = None, match_count: Optional[int] = None) -> ArrayLike:
    """values -> node row positions of every row holding one of them.

    Order is unspecified here; callers that need frame order sort.
    """
    return csr_gather_rows(index, values, xp, group_positions=group_positions, group_sizes=group_sizes, match_count=match_count)


def prop_match_count(index: NodePropIndex, values: ArrayLike, xp: ArrayNamespace) -> int:
    """Rows ``lookup_prop_rows`` would return — the free selectivity estimate."""
    return csr_match_count(index, values, xp)


def lookup_degree(index: AdjacencyIndex, frontier: ArrayLike, xp: ArrayNamespace) -> int:
    """Total incident-edge count for a frontier — the hop's fanout estimate,
    computed from CSR offsets before any range expansion."""
    return csr_match_count(index, frontier, xp)
