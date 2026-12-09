"""Repeated cuDF row-order pins across variable-length shapes and route controls."""

import hashlib
import json
import os

import numpy as np
import pytest

import graphistry
from graphistry.Engine import Engine, df_cons
from graphistry.tests.compute.gfql.routes.switch import ROUTES, _targets, routes_off


CUDF_ONLY = pytest.mark.skipif(
    os.environ.get("TEST_CUDF") != "1", reason="cuDF tests need TEST_CUDF=1"
)


CASES = {
    "seeded-forward": (
        "MATCH (p {id: 1})-[*1..3]->(q) RETURN p.id AS p, q.id AS q",
        False,
        False,
    ),
    "unseeded-forward": (
        "MATCH (p)-[*1..2]->(q) RETURN p.id AS p, q.id AS q",
        False,
        False,
    ),
    "reverse": (
        "MATCH (p {id: 1})<-[*1..3]-(q) RETURN p.id AS p, q.id AS q",
        False,
        False,
    ),
    "undirected": (
        "MATCH (p {id: 1})-[*1..2]-(q) RETURN p.id AS p, q.id AS q",
        False,
        False,
    ),
    "where-filtered": (
        "MATCH (p)-[*1..3]->(q) WHERE p.k = 1 AND p.id < 200 "
        "RETURN p.id AS p, q.id AS q",
        False,
        False,
    ),
    "duplicate-edges": (
        "MATCH (p {id: 1})-[*1..2]->(q) RETURN p.id AS p, q.id AS q",
        True,
        False,
    ),
    "min-hops-zero": (
        "MATCH (p {id: 1})-[*0..2]->(q) RETURN p.id AS p, q.id AS q",
        False,
        False,
    ),
    "wide-nodes": (
        "MATCH (p {id: 1})-[*1..3]->(q) RETURN p.id AS p, q.id AS q",
        False,
        True,
    ),
}

FAST_ROUTES = ("indexed-kernel", "native-fast", "bindings-skip-traversal")
REPEATS = 5


def _graph(*, duplicates, wide, engine="cudf"):
    cons = df_cons(Engine.CUDF if engine == "cudf" else Engine.PANDAS)
    node_count = 6000
    ids = np.arange(node_count, dtype=np.int64)
    node_data = {"id": ids, "k": (ids % 5).astype(np.int8)}
    if wide:
        for column in range(20):
            node_data[f"wide_{column}"] = ids + column
    nodes = cons(node_data)

    edge_count = 6500
    source = np.arange(edge_count, dtype=np.int64) % node_count
    destination = (source * 17 + 31) % node_count
    if duplicates:
        source = np.concatenate([source, source[:128]])
        destination = np.concatenate([destination, destination[:128]])
    edges = cons({"s": source, "d": destination})
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _digests(frame, *, pandas_frame=False):
    rows = frame if pandas_frame else frame.to_pandas()
    ordered = rows.to_json(orient="split", double_precision=15).encode("utf-8")
    row_set = json.dumps(
        sorted(tuple(row) for row in rows.itertuples(index=False, name=None)),
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(ordered).hexdigest(), hashlib.sha256(row_set).hexdigest()


def _run_five(g, query, mode, monkeypatch):
    if mode == "default":
        disabled = ()
        watched = ()
    elif mode == "general-path":
        disabled = ROUTES
        watched = ()
    else:
        disabled = tuple(route for route in ROUTES if route != mode)
        watched = _targets([mode])

    served = []
    policy = "force" if mode == "indexed-kernel" else "off"
    with routes_off(disabled), monkeypatch.context() as patch:
        for module, name in watched:
            original = getattr(module, name)

            def spy(*args, _original=original, _name=name, **kwargs):
                result = _original(*args, **kwargs)
                if _name == "may_skip_unread_middle_traversal":
                    served.append(bool(result))
                else:
                    served.append(result is not None)
                return result

            patch.setattr(module, name, spy)

        digests = [
            _digests(g.gfql(query, engine="cudf", index_policy=policy)._nodes)
            for _ in range(REPEATS)
        ]
    assert len(set(digests)) == 1, f"{mode} changed its ordered rows or row set"
    if mode in FAST_ROUTES:
        assert served and not any(served), f"{mode} unexpectedly served a varlen query"
    return digests[0]


@pytest.mark.parametrize("shape", sorted(CASES))
@CUDF_ONLY
def test_cudf_variable_length_order_is_stable_across_route_controls(shape, monkeypatch):
    query, duplicates, wide = CASES[shape]
    g = _graph(duplicates=duplicates, wide=wide)

    general = _run_five(g, query, "general-path", monkeypatch)
    assert _run_five(g, query, "default", monkeypatch) == general
    for route in FAST_ROUTES:
        assert _run_five(g, query, route, monkeypatch) == general


@pytest.mark.parametrize("engine", ["pandas", "polars", "polars-gpu", "cudf"])
@pytest.mark.parametrize("shape", sorted(CASES))
def test_variable_length_order_repeats_within_each_engine(engine, shape):
    if engine in ("polars", "polars-gpu"):
        pl = pytest.importorskip("polars")
        if engine == "polars-gpu":
            if os.environ.get("TEST_POLARS_GPU") != "1":
                pytest.skip("Polars GPU tests need TEST_POLARS_GPU=1")
            try:
                pl.DataFrame({"v": [1]}).lazy().collect(
                    engine=pl.GPUEngine(raise_on_fail=True)
                )
            except Exception as error:
                pytest.skip(f"Polars GPU unavailable: {error}")
    elif engine == "cudf":
        if os.environ.get("TEST_CUDF") != "1":
            pytest.skip("cuDF tests need TEST_CUDF=1")
        pytest.importorskip("cudf")

    query, duplicates, wide = CASES[shape]
    g = _graph(duplicates=duplicates, wide=wide, engine=engine)
    digests = []
    for _ in range(REPEATS):
        try:
            frame = g.gfql(query, engine=engine)._nodes
        except NotImplementedError as error:
            if engine == "polars-gpu" and "Unknown executor 'in-memory'" in str(error):
                pytest.skip("installed cudf-polars declines this variable-length query plan")
            raise
        digests.append(_digests(frame, pandas_frame=engine == "pandas"))
    assert len(set(digests)) == 1, f"{engine} changed its ordered rows or row set"
