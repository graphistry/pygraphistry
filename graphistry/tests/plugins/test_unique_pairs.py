"""The integer-key pair de-duplication returns exactly what ``np.unique(axis=0)`` returns."""
from typing import Any, List

import numpy as np
import pytest

from graphistry.plugins._cpu_graph_substrate import (
    edge_multiplicity,
    simple_undirected_pairs,
    unique_pairs,
    unique_pairs_inverse,
)


def _cases() -> Any:
    rng = np.random.default_rng(0)
    yield "empty", np.empty((0, 2), dtype=np.int64)
    yield "one", np.array([[3, 3]])
    for size, span in ((50, 3), (2000, 40), (2000, 10**6)):
        yield f"random-{size}-{span}", rng.integers(0, span, (size, 2))
    yield "wide-but-keyable", np.array([[3_037_000_498, 0], [0, 3_037_000_498], [3_037_000_498, 0]])
    yield "too-wide", np.array([[2**62, 1], [1, 2**62], [2**62, 1]])
    yield "negative", np.array([[-1, 2], [2, -1], [-1, 2]])
    yield "int32", rng.integers(0, 9, (60, 2)).astype(np.int32)


@pytest.mark.parametrize("name,pairs", list(_cases()), ids=[name for name, _ in _cases()])
def test_matches_row_unique(name: str, pairs: np.ndarray) -> None:
    rows, inverse, counts = np.unique(pairs.astype(np.int64), axis=0, return_inverse=True, return_counts=True)

    assert np.array_equal(unique_pairs(pairs), rows) and unique_pairs(pairs).dtype == np.int64
    got_rows, got_inverse = unique_pairs_inverse(pairs)
    assert np.array_equal(got_rows, rows) and np.array_equal(got_inverse, inverse.reshape(-1))
    got_rows, got_counts = edge_multiplicity(pairs)
    assert np.array_equal(got_rows, rows) and np.array_equal(got_counts, counts) and got_rows.flags.c_contiguous
    flipped = np.sort(pairs.astype(np.int64), axis=1)
    assert np.array_equal(simple_undirected_pairs(pairs), np.unique(flipped, axis=0))


def test_ordinary_node_ids_never_sort_two_column_records(monkeypatch: Any) -> None:
    original = np.unique
    axes: List[Any] = []

    def spy(values: Any, *args: Any, **kwargs: Any) -> Any:
        axes.append(kwargs.get("axis"))
        return original(values, *args, **kwargs)

    monkeypatch.setattr(np, "unique", spy)
    pairs = np.array([[0, 1], [1, 0], [0, 1]])

    edge_multiplicity(pairs)
    simple_undirected_pairs(pairs)

    assert axes and all(axis is None for axis in axes)
