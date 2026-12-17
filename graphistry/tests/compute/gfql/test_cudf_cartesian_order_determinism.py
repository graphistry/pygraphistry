"""Repeat-run pins for cuDF disconnected-pattern Cartesian bindings."""
from graphistry.tests.gpu_lanes import CUDF_LANE

import hashlib
import os

import numpy as np
import pandas as pd
import pytest

import graphistry


pytestmark = pytest.mark.skipif(
    not CUDF_LANE, reason="cuDF tests need TEST_CUDF=1"
)


def _ordered_and_rowset_digests(frame):
    rows = frame.to_pandas()
    hashes = pd.util.hash_pandas_object(rows, index=False).to_numpy(dtype=np.uint64)
    return (
        hashlib.sha256(hashes.tobytes()).hexdigest(),
        hashlib.sha256(np.sort(hashes).tobytes()).hexdigest(),
        len(rows),
    )


@pytest.mark.parametrize("ids", [["x", "y", "z"], [-7, 0, 41]])
def test_cudf_cartesian_bindings_repeat_order_for_generic_ids(ids):
    cudf = pytest.importorskip("cudf")
    nodes = cudf.from_pandas(
        pd.DataFrame({"id": ids, "small": [True] * len(ids), "payload": [2, 3, 5]})
    )
    graph = graphistry.nodes(nodes, "id")
    query = (
        "MATCH (a {small: true}), (b {small: true}), (c {small: true}) "
        "RETURN a.id AS a, b.id AS b, c.id AS c"
    )

    samples = [
        _ordered_and_rowset_digests(graph.gfql(query, engine="cudf")._nodes)
        for _ in range(12)
    ]
    assert len(set(samples)) == 1
    assert samples[0][2] == len(ids) ** 3
