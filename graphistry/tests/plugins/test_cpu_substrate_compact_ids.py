"""Endpoint mapping for compact integer node IDs: same rows and errors as the hash lookup."""
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pytest

import graphistry
from graphistry.plugins import _cpu_graph_substrate as substrate


def prepare(nodes: Any, edges: Any) -> Any:
    return substrate.prepare_dense_graph_input(graphistry.nodes(nodes, "id").edges(edges, "s", "d"), False, {})


def frames(kind: str, ids: np.ndarray, src: np.ndarray, dst: np.ndarray) -> Any:
    nodes, edges = pd.DataFrame({"id": ids}), pd.DataFrame({"s": src, "d": dst})
    if kind == "pandas":
        return nodes, edges
    pl = pytest.importorskip("polars")
    nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    return (nodes.lazy(), edges.lazy()) if kind == "polars-lazy" else (nodes, edges)


KINDS = ["pandas", "polars", "polars-lazy"]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("dtype", ["int8", "int16", "int32", "int64", "uint8", "uint32"])
def test_compact_ids_map_to_node_rows_without_hashing(monkeypatch: Any, kind: str, dtype: str) -> None:
    rng = np.random.default_rng(3)
    ids = rng.permutation(100).astype(dtype)
    if dtype.startswith("int"):
        ids = (ids.astype(np.int64) - 50).astype(dtype)
    picks = rng.integers(0, 100, (2, 500))
    nodes, edges = frames(kind, ids, ids[picks[0]], ids[picks[1]])

    def hashed(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("compact integer IDs went through the hash lookup")

    monkeypatch.setattr(substrate.pc, "index_in", hashed)
    data = prepare(nodes, edges)

    assert data.pairs.dtype == np.int64 and data.pairs.flags.c_contiguous
    assert np.array_equal(data.pairs, picks.T)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("bad", [-1, 5, 2**62, -(2**62)])
def test_unknown_endpoints_are_still_rejected(kind: str, bad: int) -> None:
    ids = np.array([0, 1, 2, 4], dtype=np.int64)  # 3 is inside the range but is not a node
    for missing in (bad, 3):
        nodes, edges = frames(kind, ids, np.array([0, missing]), np.array([1, 2]))
        with pytest.raises(ValueError, match="unknown endpoint IDs"):
            prepare(nodes, edges)


@pytest.mark.parametrize("ids", [[0, 10**12, 7], [-(2**62), 0, 2**62], [2**63 - 3, 2**63 - 2, 2**63 - 1]],
                         ids=["sparse", "extreme", "near-int64-max"])
def test_wide_ranges_keep_exact_rows(ids: list) -> None:
    values = np.array(ids, dtype=np.int64)
    data = prepare(pd.DataFrame({"id": values}), pd.DataFrame({"s": values[[2, 0]], "d": values[[1, 2]]}))

    assert data.pairs.tolist() == [[2, 1], [0, 2]]


def test_no_edges() -> None:
    empty = np.array([], dtype=np.int64)

    assert prepare(pd.DataFrame({"id": [1, 2]}), pd.DataFrame({"s": empty, "d": empty})).pairs.shape == (0, 2)
