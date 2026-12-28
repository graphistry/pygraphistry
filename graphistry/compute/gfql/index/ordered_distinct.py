"""Distinct targets of a seeded two-hop walk over one resident adjacency: ids in, ascending ids out."""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from .lookup import lookup_edge_rows
from .registry import AdjacencyIndex

_GROWTH = 4
_INT32 = np.iinfo(np.int32)


def _present(node_keys: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Mask of ``ids`` that are node ids; ``node_keys`` is sorted, unique and of a dtype holding every id."""
    if not node_keys.size:
        return np.zeros(ids.shape, bool)
    values = ids.astype(node_keys.dtype, copy=False)
    at = np.minimum(np.searchsorted(node_keys, values), node_keys.size - 1)
    return node_keys[at] == values


def _sorted_distinct(values: np.ndarray) -> np.ndarray:
    ordered = np.sort(values)
    if not ordered.size:
        return ordered
    keep = np.empty(ordered.size, bool)
    keep[0] = True
    np.not_equal(ordered[1:], ordered[:-1], out=keep[1:])
    return ordered[keep]


def first_distinct(
    targets: np.ndarray, node_keys: np.ndarray, limit: int, first_width: Optional[int] = None,
) -> np.ndarray:
    """The first ``limit`` distinct node ids in ``targets``, ascending, in the dtype of ``targets``.

    ``first_width`` (at least 1) changes the passes made, never the answer."""
    work = targets
    # the cast is exact only if every value fits, dangling ones included
    if targets.dtype == np.int64 and targets.size and _INT32.min <= targets.min() and targets.max() <= _INT32.max:
        work = targets.astype(np.int32)
    width = first_width if first_width is not None else max(
        _GROWTH * limit, work.size // max(work.size.bit_length(), 1))
    while True:
        whole = width >= work.size
        # every value up to the bound is kept, so the window's distinct values are the smallest ones
        window = work if whole else work[work <= np.partition(work, width - 1)[width - 1]]
        found = _sorted_distinct(window)
        found = found[_present(node_keys, found)]
        if found.size >= limit or whole or window.size == work.size:
            return found[:limit].astype(targets.dtype, copy=False)
        width *= _GROWTH


def _group_sizes(adjacency: AdjacencyIndex, keys: np.ndarray) -> np.ndarray:
    at = np.searchsorted(adjacency.keys_sorted, keys)
    return adjacency.group_offsets[at + 1] - adjacency.group_offsets[at]


def ordered_distinct_targets(
    adjacency: AdjacencyIndex, node_keys: np.ndarray, seeds: np.ndarray, limit: int,
    *, share_edges: bool, admits: Callable[[np.ndarray], bool],
) -> Optional[np.ndarray]:
    """``c`` ids of ``seed -> b -> c``: distinct, ascending, at most ``limit``; None when ``admits`` refuses a hop.

    ``seeds`` are unique ids of the key dtype; ``share_edges`` forbids binding one edge row to both hops."""
    seeds = seeds[_present(node_keys, seeds)]
    if not admits(seeds):
        return None
    first, matched = lookup_edge_rows(adjacency, seeds, np)
    ends = adjacency.other_values[first]
    live = _present(node_keys, ends)
    middles, at, arrivals = np.unique(ends[live], return_index=True, return_counts=True)
    if not admits(middles):
        return None
    second, _ = lookup_edge_rows(adjacency, middles, np)
    if share_edges:
        # only a seed's loop that is the sole way into its node would be walked twice
        sources = np.repeat(matched, _group_sizes(adjacency, matched))[live]
        loops = first[live][at][(arrivals == 1) & (sources[at] == middles)]
        if int(loops.shape[0]):
            second = second[~np.isin(second, loops)]
    return first_distinct(adjacency.other_values[second], node_keys, limit)
