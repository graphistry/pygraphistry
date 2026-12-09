"""Pins for the central cuDF lane rule in graphistry/tests/conftest.py (#2501)."""

import importlib.util
import os
import sys
import types

import pytest

CONFTEST_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "conftest.py")


def _load_conftest() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("graphistry_tests_conftest_2501", CONFTEST_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CONFTEST = _load_conftest()


@pytest.mark.parametrize("environ, on", [
    ({}, False),
    ({"TEST_CUDF": "0"}, False),
    ({"TEST_CUDF": ""}, False),
    ({"TEST_CUDF": "true"}, False),
    ({"TEST_CUDF": "1"}, True),
])
def test_only_test_cudf_1_turns_the_lane_on(environ, on):
    assert CONFTEST._cudf_lane_on(environ) is on


def test_hiding_cudf_makes_it_unimportable():
    modules = {"cudf": types.ModuleType("cudf")}
    CONFTEST._hide_cudf(modules)
    assert modules["cudf"] is None


@pytest.mark.skipif(os.environ.get("TEST_CUDF") == "1", reason="checks the lane-off session; TEST_CUDF=1 turns it on")
def test_lane_off_session_skips_and_refuses_cudf():
    assert sys.modules["cudf"] is None
    assert importlib.util.find_spec("cudf") is None
    with pytest.raises(ImportError):
        import cudf  # noqa: F401
    with pytest.raises(pytest.skip.Exception):
        pytest.importorskip("cudf")


def test_runtime_check_passes_when_cudf_builds_a_series(monkeypatch):
    monkeypatch.setitem(sys.modules, "cudf", types.SimpleNamespace(Series=list))
    CONFTEST._check_cudf_runtime()


@pytest.mark.parametrize("fake_cudf", [
    None,
    types.SimpleNamespace(Series=lambda values: 1 / 0),
], ids=["not-importable", "no-usable-device"])
def test_runtime_check_stops_the_session_when_cudf_cannot_run(monkeypatch, fake_cudf):
    monkeypatch.setitem(sys.modules, "cudf", fake_cudf)
    with pytest.raises(pytest.UsageError, match="TEST_CUDF=1 but cuDF cannot run here"):
        CONFTEST._check_cudf_runtime()
