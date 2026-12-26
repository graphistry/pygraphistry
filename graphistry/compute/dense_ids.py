"""Integer ids that can index a column directly: the range check, and one flag per id.

Ids are dense enough when they are non-negative and below ``slack`` times the number of vertices, so an array with one
entry per integer up to the largest costs little more than one per vertex. For cuDF columns.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence

import numpy as np

if TYPE_CHECKING:
    from graphistry.compute.typing import SeriesT


def dense_bound(columns: Sequence[SeriesT], vertices: int, slack: float) -> Optional[int]:
    """The largest value in ``columns`` if they are dense ids, else None.

    Dense: int32 or int64, all of one type, no nulls, and every value in ``[0, slack * vertices)``.
    """
    dtype = columns[0].dtype
    if dtype not in (np.int32, np.int64) or any(column.dtype != dtype for column in columns):
        return None
    if any(column.isnull().any() for column in columns):
        return None
    lowest = min(column.min() for column in columns)
    highest = max(column.max() for column in columns)
    if not (lowest >= 0 and highest < slack * vertices):
        return None
    return int(highest)


def id_flags(columns: Sequence[SeriesT], highest: int) -> SeriesT:
    """``highest + 1`` booleans, true at every id that appears in ``columns``.

    ``highest`` must bound every value, as :func:`dense_bound` gives it. Built from cuDF column operations only, which
    are compiled ahead: a CuPy kernel would be compiled at its first use.
    """
    import cudf

    flags = cudf.Series(False, index=range(highest + 1))
    for column in columns:
        flags.iloc[column] = True
    return flags
