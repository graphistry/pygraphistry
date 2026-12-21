"""One forward candidate lookup over an existing, unfiltered CPU adjacency."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from numpy.typing import NDArray

from graphistry.Engine import Engine
from graphistry.compute.gfql.hop_limits import HopLimitError
from .engine_arrays import array_namespace
from .lookup import _csr_hit_positions
from .registry import AdjacencyIndex, EDGE_OUT_ADJ, frame_fingerprint


def _expand(
    rows: NDArray[np.int64],
    starts: NDArray[np.int64],
    counts: NDArray[np.int64],
    total: int,
    contiguous: bool,
) -> NDArray[np.int64]:
    """Gather admitted ranges into storage the reader can reorder."""
    if contiguous:
        first = int(starts[0])
        return rows[first : first + total].copy()

    # Shift each output position by the difference between its input and output group starts.
    shifts = starts - (np.cumsum(counts) - counts)
    flat = np.repeat(shifts, counts)
    flat += np.arange(total, dtype=np.int64)
    return rows[flat]


def _try_bounded_forward_rows(
    index: AdjacencyIndex,
    frontier: np.ndarray,
    *,
    max_edges: int,
    workspace_bytes: int,
    check_running: Callable[[], None],
) -> Optional[NDArray[np.int64]]:
    """Return owned physical positions in unspecified order, or None to scan this frontier.

    The reader supplies the live base index for its exact immutable row domain.
    It restores scan order, takes typed IDs and properties, and validates targets,
    identities and cumulative limits. max_edges caps candidates before target filtering.
    workspace_bytes is the remaining allowance for array payloads here, including
    the output. It excludes resident inputs, reader buffers and runtime overhead.
    """
    check_running()
    if type(max_edges) is not int or max_edges < 0:
        raise ValueError("max_edges must be a nonnegative integer")
    if type(workspace_bytes) is not int or workspace_bytes < 0:
        return None
    if (
        index.kind != EDGE_OUT_ADJ
        or index.engine != Engine.POLARS
        or index.backend != "numpy"
        or index.source_ref is None
        or index.fingerprint[0] != index.n_edges
        or index.fingerprint != frame_fingerprint(index.source_ref, (index.key_col, index.other_col), index.engine)
    ):
        return None
    keys = index.keys_sorted
    for a in (keys, index.group_offsets, index.row_positions, frontier):
        if type(a) is not np.ndarray:
            return None
        array = np.asarray(a)
        if array.ndim != 1 or not array.flags.c_contiguous or not array.flags.aligned:
            return None
    offsets = np.asarray(index.group_offsets)
    rows = np.asarray(index.row_positions)
    if (
        keys.dtype != frontier.dtype
        or not frontier.dtype.isnative
        or frontier.dtype.kind not in "iu"
        or frontier.itemsize not in (4, 8)
        or offsets.dtype != np.int64
        or rows.dtype != np.int64
    ):
        return None
    if (
        keys.shape[0] != index.n_keys
        or offsets.shape[0] != index.n_keys + 1
        or offsets[0] != 0
        or offsets[-1] != rows.size
        or rows.size > index.n_edges
    ):
        raise ValueError("Invalid adjacency directory")
    if not frontier.size or not index.n_keys:
        return np.empty(0, dtype=np.int64)

    # Search positions, clipped positions, gathered keys and mask or hits, even for misses.
    if workspace_bytes < 4 * 8 * frontier.size:
        return None
    xp, _ = array_namespace(Engine.POLARS)
    groups = np.asarray(_csr_hit_positions(keys, xp.asarray(frontier), xp))
    check_running()
    if not groups.size:
        return np.empty(0, dtype=np.int64)
    if groups.size > 1 and np.any(groups[1:] < groups[:-1]):
        groups = np.sort(groups)
    if groups.size > 1 and np.any(groups[1:] == groups[:-1]):
        groups = groups[np.concatenate(([True], groups[1:] != groups[:-1]))]

    starts, ends = offsets[groups], offsets[groups + 1]
    if starts[0] < 0 or ends[-1] > rows.size or np.any(ends <= starts) or np.any(starts[1:] < ends[:-1]):
        raise ValueError("Invalid adjacency ranges")
    counts = ends - starts
    total = int(counts.sum())
    check_running()
    if total > max_edges:
        raise HopLimitError("Parquet hop exceeded max_edges in frontier scan")

    # Four group arrays and a copy. Gaps also need two shift temporaries and a flat index.
    contiguous = int(ends[-1]) - int(starts[0]) == total
    slots = 4 * groups.size + total if contiguous else 6 * groups.size + 2 * total
    if workspace_bytes < 8 * slots:
        return None
    result = _expand(rows, starts, counts, total, contiguous)
    check_running()
    if result.min() < 0 or result.max() >= index.n_edges:
        raise ValueError("Invalid adjacency row positions")
    return result
