"""Route forcing for test amplification.

``GFQL_ROUTES_OFF=<route>[,<route>...]`` makes the named hot paths decline for the whole
session, so every existing test — written against one specialization or against the
general path — is replayed through the other routes. Failures that appear only under a
mode are the cases where that route and the rest disagree.

Routes: polars-point-rows, point-rows, polars-single-node, native-fast (pandas/cuDF chain fast path), polars-seeded (polars seeded lane),
polars-plain (polars plain single-hop branches), index-hop (hop() index path),
indexed-kernel (indexed connected-bindings kernel), cypher-fast (the four Cypher lanes).

A test that asserts a route SERVES (trace, latency, served-by spy) is an engagement pin, not
a result pin: mark it ``@pytest.mark.route_engaged("<route>", ...)`` and it is skipped when
one of its routes is off, so the replay reports result divergences only
(``bin/test-routes-off.sh``).

polars-gpu lane (#2600): unless ``TEST_POLARS_GPU=1``, ``cudf_polars`` is made unimportable for
the whole session, so ``engine="polars-gpu"`` cases skip or decline as on a machine without it.
With ``TEST_POLARS_GPU=1``, one collect runs at startup on the GPU engine GFQL builds (same
executor); if it fails, ``cudf_polars`` is hidden too and the report header gives the reason.
"""
import os
import sys
from typing import Optional

import pytest


def _polars_gpu_lane_on(environ=os.environ) -> bool:
    return environ.get("TEST_POLARS_GPU") == "1"


def _polars_gpu_unusable_reason() -> Optional[str]:
    try:
        import polars as pl
        from graphistry.compute.gfql.lazy import gpu_executor

        engine = pl.GPUEngine(executor=gpu_executor(), raise_on_fail=True)
        pl.LazyFrame({"x": [1, 2]}).select(pl.col("x").sum()).collect(engine=engine)
    except Exception as exc:
        return repr(exc)
    return None


def _hide_cudf_polars(modules=sys.modules) -> None:
    # A None entry makes ``import cudf_polars`` raise ImportError and find_spec("cudf_polars") return None
    modules["cudf_polars"] = None


_POLARS_GPU_UNUSABLE = _polars_gpu_unusable_reason() if _polars_gpu_lane_on() else None
if not _polars_gpu_lane_on() or _POLARS_GPU_UNUSABLE is not None:
    _hide_cudf_polars()


def pytest_report_header(config):
    if _POLARS_GPU_UNUSABLE is not None:
        return f"TEST_POLARS_GPU=1 but polars-gpu cannot run here, its cases skip: {_POLARS_GPU_UNUSABLE}"
    return None


def _routes_off():
    raw = os.environ.get("GFQL_ROUTES_OFF", "")
    return {r.strip() for r in raw.split(",") if r.strip()}


def pytest_collection_modifyitems(config, items):
    off = _routes_off()
    if not off:
        return
    for item in items:
        for mark in item.iter_markers("route_engaged"):
            hit = off & set(mark.args)
            if hit:
                item.add_marker(pytest.mark.skip(reason="engagement pin for route(s) off: " + ",".join(sorted(hit))))


@pytest.fixture(autouse=True, scope="session")
def _gfql_routes_off():
    routes = _routes_off()
    if not routes:
        yield
        return
    from graphistry.tests.compute.gfql.routes.switch import routes_off
    with routes_off(routes):
        yield
