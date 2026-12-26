"""CSR adjacency arrays stay 64-bit and are not copied a second time when already 64-bit."""
import importlib
from typing import Any, List

import numpy as np
import pytest

from graphistry.Engine import Engine

build = importlib.import_module("graphistry.compute.gfql.index.build")
degrees = importlib.import_module("graphistry.compute.gfql.index.degrees")

KEYS = np.array([5, 1, 5, 3, 1, 5], dtype=np.int64)  # unsorted, so the general sort path runs


def test_row_positions_are_the_sort_order_itself(monkeypatch: Any) -> None:
    original = np.argsort
    orders: List[Any] = []

    def argsort(values: Any, *args: Any, **kwargs: Any) -> Any:
        orders.append(original(values, *args, **kwargs))
        return orders[-1]

    monkeypatch.setattr(np, "argsort", argsort)

    unique, offsets, positions = build._csr_from_keys(KEYS, np, engine=Engine.PANDAS)

    assert np.shares_memory(positions, orders[0])
    assert (positions.dtype, offsets.dtype) == (np.int64, np.int64)
    assert unique.tolist() == [1, 3, 5] and offsets.tolist() == [0, 2, 3, 6]
    assert sorted(positions[:2].tolist()) == [1, 4] and sorted(positions[3:].tolist()) == [0, 2, 5]


class _Offsets(np.ndarray):
    copies: List[Any] = []

    def astype(self, dtype: Any, *args: Any, **kwargs: Any) -> Any:
        out = super().astype(dtype, *args, **kwargs)
        if out.dtype == self.dtype and not np.shares_memory(out, self):
            type(self).copies.append(dtype)
        return out


def test_degree_gather_does_not_recopy_the_differences() -> None:
    index = type("Index", (), {"keys_sorted": np.array([1, 3, 5]),
                              "group_offsets": np.array([0, 2, 3, 6], dtype=np.int64).view(_Offsets)})()
    _Offsets.copies = []

    out = degrees._degree_for_nodes(index, np.array([5, 2, 1]), np)

    assert out.tolist() == [3, 0, 2] and out.dtype == np.int64
    assert _Offsets.copies == []


@pytest.mark.parametrize("edges", [2**31 + 5])
def test_offsets_past_int32_keep_their_value(edges: int) -> None:
    index = type("Index", (), {"keys_sorted": np.array([7]), "group_offsets": np.array([0, edges], dtype=np.int64)})()

    assert degrees._degree_for_nodes(index, np.array([7]), np).tolist() == [edges]
