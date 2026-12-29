"""Route forcing for test amplification.

``GFQL_ROUTES_OFF=<route>[,<route>...]`` makes the named hot paths decline for the whole
session, so every existing test — written against one specialization or against the
general path — is replayed through the other routes. Failures that appear only under a
mode are the cases where that route and the rest disagree.

Routes: polars-point-rows, point-rows, polars-single-node, native-fast (pandas/cuDF chain fast path), polars-seeded (polars seeded lane),
polars-plain (generalized Polars single-hop branch), index-hop (hop() index path),
indexed-kernel (indexed connected-bindings kernel), cypher-fast (the four Cypher lanes),
edge-where-semijoin.

A test that asserts a route SERVES (trace, latency, served-by spy) is an engagement pin, not
a result pin: mark it ``@pytest.mark.route_engaged("<route>", ...)`` and it is skipped when
one of its routes is off, so the replay reports result divergences only
(``bin/test-routes-off.sh``).

cuDF lane (#2501): unless ``TEST_CUDF=1``, ``cudf`` is made unimportable for the whole
session, so every ``pytest.importorskip("cudf")`` skips and a bare ``import cudf`` raises
``ImportError`` even where cuDF is installed. With ``TEST_CUDF=1``, cuDF must build a
Series once at startup, or the session stops with an error instead of skipping.

polars-gpu lane (#2600): unless ``TEST_POLARS_GPU=1``, ``cudf_polars`` is made unimportable
for the whole session, so ``engine="polars-gpu"`` cases skip or decline as on a machine
without it. With ``TEST_POLARS_GPU=1``, one collect runs at startup on the GPU engine GFQL
builds (same executor), or the session stops with an error instead of skipping.
"""

import os
import sys
from typing import Optional

import pytest

from graphistry.tests.gpu_lanes import CUDF_LANE, POLARS_GPU_LANE


_XDIST_CONTROLLER_ACTIVE = False
_XDIST_FAILURES = []


def _hide_cudf(modules=sys.modules) -> None:
    # A None entry makes ``import cudf`` raise ImportError and importlib.util.find_spec("cudf") return None
    modules["cudf"] = None


def _check_cudf_runtime() -> None:
    try:
        import cudf

        cudf.Series([1, 2, 3])
    except Exception as exc:
        raise pytest.UsageError(f"TEST_CUDF=1 but cuDF cannot run here: {exc!r}") from exc


if not CUDF_LANE:
    _hide_cudf()


def pytest_configure(config):
    global _XDIST_CONTROLLER_ACTIVE, _XDIST_FAILURES
    pluginmanager = getattr(config, "pluginmanager", None)
    _XDIST_CONTROLLER_ACTIVE = (
        pluginmanager is not None and pluginmanager.hasplugin("xdist") and "workerinput" not in vars(config)
    )
    _XDIST_FAILURES = []
    if CUDF_LANE:
        _check_cudf_runtime()
    if POLARS_GPU_LANE:
        reason = _polars_gpu_unusable_reason()
        if reason is not None:
            raise pytest.UsageError(f"TEST_POLARS_GPU=1 but polars-gpu cannot run here: {reason}")


def _record_xdist_failure(message: str) -> None:
    if _XDIST_CONTROLLER_ACTIVE:
        _XDIST_FAILURES.append(message)


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node, error) -> None:
    """Remember xdist workers that die before reporting a clean session result."""
    if error is not None:
        _record_xdist_failure(f"worker {node} exited with error: {error}")


def pytest_internalerror(excrepr, excinfo) -> None:
    _record_xdist_failure(f"pytest internal error: {excrepr}")


def pytest_collectreport(report) -> None:
    if report.failed:
        _record_xdist_failure(f"collection failed: {report.nodeid}")


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session, exitstatus) -> None:
    if not _XDIST_CONTROLLER_ACTIVE or not _XDIST_FAILURES:
        return
    if exitstatus in (pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED):
        reporter = session.config.pluginmanager.getplugin("terminalreporter")
        if reporter is not None:
            reporter.write_sep("!", "xdist worker/collection failure; refusing a clean/empty result")
            for failure in _XDIST_FAILURES:
                reporter.write_line(f"- {failure}")
        session.exitstatus = pytest.ExitCode.INTERNAL_ERROR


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


if not POLARS_GPU_LANE:
    _hide_cudf_polars()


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
