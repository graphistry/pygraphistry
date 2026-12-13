"""Pins for the central polars-gpu lane rule in graphistry/tests/conftest.py (#2600)."""

import importlib.util
import os
import sys
import types

import pytest

from graphistry.tests.gpu_lanes import POLARS_GPU_LANE, polars_gpu_lane_on

CONFTEST_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "conftest.py")


def _load_conftest() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("graphistry_tests_conftest_2600", CONFTEST_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CONFTEST = _load_conftest()


@pytest.mark.parametrize("environ, on", [
    ({}, False),
    ({"TEST_POLARS_GPU": "0"}, False),
    ({"TEST_POLARS_GPU": ""}, False),
    ({"TEST_POLARS_GPU": "true"}, False),
    ({"TEST_POLARS_GPU": "1"}, True),
])
def test_only_test_polars_gpu_1_turns_the_lane_on(environ, on):
    assert polars_gpu_lane_on(environ) is on


def test_hiding_cudf_polars_makes_it_unimportable():
    modules = {"cudf_polars": types.ModuleType("cudf_polars")}
    CONFTEST._hide_cudf_polars(modules)
    assert modules["cudf_polars"] is None


@pytest.mark.skipif(POLARS_GPU_LANE, reason="checks the lane-off session; TEST_POLARS_GPU=1 turns it on")
def test_lane_off_session_refuses_cudf_polars():
    assert sys.modules["cudf_polars"] is None
    assert importlib.util.find_spec("cudf_polars") is None
    with pytest.raises(pytest.skip.Exception):
        pytest.importorskip("cudf_polars")


def _fake_cudf_polars(execute) -> types.ModuleType:
    module = types.ModuleType("cudf_polars")
    module.execute_with_cudf = execute  # type: ignore[attr-defined]
    return module


def test_probe_reports_an_executor_the_installed_cudf_polars_lacks(monkeypatch):
    pytest.importorskip("polars")

    def execute(nt, duration_since_start=None, *, config):
        raise ValueError(f"Unknown executor '{config.config['executor']}'")

    monkeypatch.setitem(sys.modules, "cudf_polars", _fake_cudf_polars(execute))
    reason = CONFTEST._polars_gpu_unusable_reason()
    assert reason is not None and "Unknown executor 'in-memory'" in reason


def test_probe_passes_when_the_gpu_collect_runs(monkeypatch):
    pytest.importorskip("polars")

    def execute(nt, duration_since_start=None, *, config):
        return None  # Polars then runs the plan itself, so the collect succeeds

    monkeypatch.setitem(sys.modules, "cudf_polars", _fake_cudf_polars(execute))
    assert CONFTEST._polars_gpu_unusable_reason() is None


def test_enabled_lane_stops_session_when_gpu_probe_fails(monkeypatch):
    monkeypatch.setattr(CONFTEST, "POLARS_GPU_LANE", True)
    monkeypatch.setattr(CONFTEST, "_polars_gpu_unusable_reason", lambda: "unsupported executor")
    with pytest.raises(pytest.UsageError, match="TEST_POLARS_GPU=1 but polars-gpu cannot run"):
        CONFTEST.pytest_configure(None)
