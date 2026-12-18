"""Observe actual host builder selection through native frame entry points."""

import numpy as np
import pytest
from graphistry.Engine import Engine
from graphistry.compute.gfql.index import build
from graphistry.compute.gfql.index.registry import EDGE_OUT_ADJ


@pytest.mark.parametrize("engine", [Engine.POLARS, Engine.POLARS_GPU])
@pytest.mark.parametrize("size", [99_999, 100_000, 100_001])
def test_polars_host_csr(monkeypatch, engine, size):
    pl = pytest.importorskip("polars")
    keys = np.random.default_rng(2730).permutation(np.arange(size, dtype=np.int64))
    frame = pl.DataFrame({"id": keys, "src": keys // 8, "dst": np.arange(size)})
    calls = []
    helper = build._csr_from_keys_polars

    def spy(values):
        result = helper(values)
        calls.append(result is not None)
        return result

    monkeypatch.setattr(build, "_csr_from_keys_polars", spy)
    adj = build.build_adjacency_index(frame, EDGE_OUT_ADJ, "src", "dst", None, engine, ("src", "dst"))
    node = build.build_node_id_index(frame, "id", engine)
    prop = build.build_property_index(frame, "src", engine)
    assert calls == [size >= 100_000] * 3
    assert node is not None and prop is not None
    np.testing.assert_array_equal(keys[node.row_positions], np.arange(size))
    for idx in (adj, prop):
        np.testing.assert_array_equal(keys[idx.row_positions] // 8, np.arange(size) // 8)
        np.testing.assert_array_equal(np.sort(idx.row_positions), np.arange(size))
