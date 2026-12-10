"""Backend-neutral helpers for row-position joins and optional gathers."""

from __future__ import annotations

from typing import Callable, Protocol, Sequence, Tuple, Type

import numpy as np

from graphistry.compute.typing import ArrayLike, DataFrameT


class _Where(Protocol):
    def __call__(
        self, condition: ArrayLike, x: int, y: ArrayLike
    ) -> ArrayLike: ...


class _LogicalOr(Protocol):
    def __call__(self, left: ArrayLike, right: ArrayLike) -> ArrayLike: ...


class _Zeros(Protocol):
    def __call__(self, size: int, *, dtype: Type[object]) -> ArrayLike: ...


class _Put(Protocol):
    def __call__(
        self, target: ArrayLike, indices: ArrayLike, values: bool
    ) -> None: ...


def order_join_positions(
    left_positions: np.ndarray, right_positions: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Order join maps by left row, then right row (including the unmatched sentinel)."""
    order = np.lexsort((right_positions, left_positions))
    return left_positions[order], right_positions[order]


def safe_optional_gather_positions(
    right_positions: ArrayLike,
    right_length: int,
    *,
    where: _Where,
    logical_or: _LogicalOr,
) -> Tuple[ArrayLike, ArrayLike]:
    """Route unmatched right rows to the appended null row and return their mask."""
    unmatched = logical_or(right_positions < 0, right_positions > right_length - 1)
    safe_positions = where(unmatched, right_length, right_positions)
    return safe_positions, unmatched


def match_mask_from_positions(
    row_count: int,
    match_positions: ArrayLike,
    *,
    zeros: _Zeros,
    put: _Put,
    bool_dtype: Type[object],
) -> ArrayLike:
    """Build a positional boolean match mask with the requested array backend."""
    matched = zeros(row_count, dtype=bool_dtype)
    put(matched, match_positions, True)
    return matched


def join_key_columns(
    left: DataFrameT, right: DataFrameT, join_columns: Sequence[str]
) -> Tuple[DataFrameT, DataFrameT]:
    """Select only the named join keys from each row frame."""
    columns = list(join_columns)
    return left[columns], right[columns]


def assemble_optional_gather(
    joined: DataFrameT,
    optional_rows: DataFrameT,
    optional_columns: Sequence[str],
    join_columns: Sequence[str],
    left_positions: ArrayLike,
    right_positions: ArrayLike,
    *,
    where: _Where,
    logical_or: _LogicalOr,
    concat: Callable[..., DataFrameT],
) -> DataFrameT:
    """Gather ordered left rows and null-extended optional payload rows."""
    safe_positions, _ = safe_optional_gather_positions(
        right_positions, len(optional_rows), where=where, logical_or=logical_or
    )
    left_out = joined.take(left_positions).reset_index(drop=True)
    payload_columns = [
        column for column in optional_columns if column not in join_columns
    ]
    if not payload_columns:
        return left_out
    right_payload = optional_rows[payload_columns].reset_index(drop=True)
    null_payload = right_payload.iloc[:0].reindex([0]).reset_index(drop=True)
    padded_payload = concat([right_payload, null_payload], ignore_index=True)
    right_out = padded_payload.take(safe_positions).reset_index(drop=True)
    right_out = right_out.astype(
        {column: right_payload[column].dtype for column in payload_columns}
    )
    return concat([left_out, right_out], axis=1).reset_index(drop=True)
