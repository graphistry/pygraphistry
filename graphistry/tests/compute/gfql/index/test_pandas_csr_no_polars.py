"""Pandas CSR construction must never attempt to import an optional frame engine."""

import builtins
import numpy as np
import pandas as pd
import pytest
from graphistry.Engine import Engine
from graphistry.compute.gfql.index import build
from graphistry.compute.gfql.index.registry import EDGE_OUT_ADJ


@pytest.mark.parametrize("kind", ["adjacency", "node_id", "property"])
@pytest.mark.parametrize("size", [99_999, 100_000, 100_001])
def test_pandas_stays_numpy(kind, size, monkeypatch):
    keys = np.random.default_rng(2730).permutation(np.arange(size, dtype=np.int64))
    frame = pd.DataFrame({"id": keys, "src": keys // 8, "dst": np.arange(size)})
    original = builtins.__import__
    attempts = []

    def forbid(name, *args, **kwargs):
        if name.split(".")[0] == "polars":
            attempts.append(name)
            raise ImportError("optional engine unavailable")
        return original(name, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(builtins, "__import__", forbid)
        if kind == "adjacency":
            idx = build.build_adjacency_index(frame, EDGE_OUT_ADJ, "src", "dst", None, Engine.PANDAS, ("src", "dst"))
        elif kind == "node_id":
            idx = build.build_node_id_index(frame, "id", Engine.PANDAS)
        else:
            idx = build.build_property_index(frame, "src", Engine.PANDAS)
    assert idx is not None and idx.backend == "numpy"
    assert attempts == []
    if kind == "node_id":
        np.testing.assert_array_equal(keys[idx.row_positions], np.arange(size))
    else:
        values = frame.src.to_numpy()
        np.testing.assert_array_equal(np.sort(idx.row_positions), np.arange(size))
        np.testing.assert_array_equal(values[idx.row_positions], np.sort(values))
        np.testing.assert_array_equal(idx.group_offsets, np.r_[np.arange(0, size, 8), size])
