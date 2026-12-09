"""Same-engine repeatability probes for GFQL row-producing operations."""

import hashlib
import os

import numpy as np
import pandas as pd
import pytest

import graphistry
from graphistry.compute.exceptions import GFQLUnsupportedError


QUERY_SITES = {
    "connected-merge": "MATCH (a)-[e]->(b) RETURN a.id AS a, e.seq AS e, b.id AS b",
    "cartesian-merge": (
        "MATCH (a {active: true}), (b {active: true}) "
        "RETURN a.id AS a, b.id AS b"
    ),
    "distinct": "MATCH (a)-[e]->(b) RETURN DISTINCT b.kind AS kind",
    "exists-multikey": (
        "MATCH (a)-[e]->(b) WHERE EXISTS { (a)-[r]->(b) } "
        "RETURN a.id AS a, b.id AS b"
    ),
    "anti-exists-multikey": (
        "MATCH (a)-[e]->(b) WHERE NOT (b)-[]->(a) "
        "RETURN a.id AS a, e.seq AS e, b.id AS b"
    ),
    "optional-multikey": (
        "MATCH (a)-[e]->(b) OPTIONAL MATCH (a)-[r]->(b) "
        "RETURN a.id AS a, b.id AS b"
    ),
    "unwind-literal": "MATCH (n) UNWIND [1, 2, 3] AS x RETURN n.id AS id, x",
    "unwind-list": (
        "UNWIND [1, 2, 3] AS x WITH collect(x) AS xs "
        "UNWIND xs AS y RETURN y"
    ),
    "group-order": "MATCH (n) RETURN n.kind AS kind, count(*) AS count",
}
ENGINES = ("pandas", "polars", "polars-gpu", "cudf")


def _graph(engine):
    nodes = pd.DataFrame(
        {
            "id": [0, 1, 2, 3, 4, 5],
            "active": [True, False, True, True, False, True],
            "kind": ["x", "y", "x", "z", "y", "x"],
            "items": [[2, 1], [3], [], [1, 1], [2, 3], [3, 2]],
        }
    )
    edges = pd.DataFrame(
        {
            "src": [0, 0, 1, 1, 2, 2, 3, 4, 5, 5],
            "dst": [1, 2, 2, 3, 3, 4, 4, 5, 0, 1],
            "seq": np.arange(10, dtype=np.int64),
        }
    )
    if engine == "cudf":
        cudf = pytest.importorskip("cudf")
        nodes = cudf.from_pandas(nodes)
        edges = cudf.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


def _digest(frame, *, pandas_frame):
    rows = frame if pandas_frame else frame.to_pandas()
    hashes = pd.util.hash_pandas_object(rows, index=False).to_numpy(dtype=np.uint64)
    return (
        hashlib.sha256(hashes.tobytes()).hexdigest(),
        hashlib.sha256(np.sort(hashes).tobytes()).hexdigest(),
        len(rows),
    )


def _engine_available(engine):
    if engine == "pandas":
        return True
    if engine == "cudf":
        return os.environ.get("TEST_CUDF") == "1"
    if engine in ("polars", "polars-gpu"):
        pytest.importorskip("polars")
        if engine == "polars":
            return True
        if os.environ.get("TEST_POLARS_GPU") != "1":
            return False
        import polars as pl

        try:
            pl.DataFrame({"v": [1]}).lazy().collect(
                engine=pl.GPUEngine(raise_on_fail=True)
            )
            return True
        except Exception:
            return False
    return False


def _is_in_memory_executor_mismatch(error):
    current = error
    while current is not None:
        if "Unknown executor 'in-memory'" in str(current):
            return True
        current = current.__cause__
    return False


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("site", sorted(QUERY_SITES))
def test_row_order_repeats_on_same_engine(engine, site):
    if not _engine_available(engine):
        pytest.skip(f"{engine} engine unavailable in this lane")
    if engine == "cudf":
        pytest.importorskip("cudf")
    graph = _graph(engine)
    query = QUERY_SITES[site]
    samples = []
    for _ in range(8):
        try:
            frame = graph.gfql(query, engine=engine)._nodes
        except Exception as error:
            if engine == "polars" and site == "anti-exists-multikey":
                assert "does not yet natively support cypher row op 'anti_semi_apply'" in str(error)
                pytest.skip("Polars currently declines anti-semi apply")
            if engine == "polars" and site == "exists-multikey" and "semi_apply_mark" in str(error):
                pytest.skip("this Polars version declines two-alias EXISTS; see #2578")
            if (
                engine == "polars"
                and site == "unwind-list"
                and "does not yet natively support cypher row op 'unwind'" in str(error)
            ):
                pytest.skip("this Polars version declines property-list UNWIND")
            if engine == "polars-gpu" and (
                isinstance(error, (NotImplementedError, GFQLUnsupportedError))
                or _is_in_memory_executor_mismatch(error)
            ):
                pytest.skip("installed cudf-polars cannot execute this query plan")
            raise
        samples.append(_digest(frame, pandas_frame=engine == "pandas"))
    assert len(set(samples)) == 1, f"{engine} changed {site} row order or row set"


def test_polars_two_alias_exists_order_or_decline_is_unchanged():
    """Issue #2578 tracks adding this currently unsupported query shape."""
    if not _engine_available("polars"):
        pytest.skip("Polars CPU engine unavailable in this lane")
    graph = _graph("polars")
    query = QUERY_SITES["exists-multikey"]
    try:
        first = graph.gfql(query, engine="polars")._nodes
    except NotImplementedError as error:
        assert "semi_apply_mark" in str(error)
        return
    samples = [_digest(first, pandas_frame=False)]
    for _ in range(7):
        samples.append(_digest(graph.gfql(query, engine="polars")._nodes, pandas_frame=False))
    assert len(set(samples)) == 1
