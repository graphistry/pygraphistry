"""The polars-gpu target needs cuDF-Polars, not the cudf package."""
import sys
import types
from typing import Any

import pytest

from graphistry.compute.gfql import cudf_compat


def test_the_version_gate_works_without_the_cudf_package(monkeypatch: Any) -> None:
    fake = types.ModuleType("cudf_polars")
    fake.__version__ = "26.10.00"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cudf_polars", fake)
    monkeypatch.setitem(sys.modules, "cudf", None)  # ``import cudf`` raises
    cudf_compat.cudf_version.cache_clear()
    try:
        assert cudf_compat.cudf_version() == (26, 10)
    finally:
        cudf_compat.cudf_version.cache_clear()


def test_the_version_gate_survives_a_cudf_import_that_fails_otherwise(monkeypatch: Any) -> None:
    """A broken CUDA install can fail the import with something other than ImportError."""

    class BrokenCudf:
        def find_spec(self, name: str, path: Any = None, target: Any = None) -> None:
            if name == "cudf":
                raise RuntimeError("CUDA driver initialization failed")
            return None

    fake = types.ModuleType("cudf_polars")
    fake.__version__ = "26.02.01"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cudf_polars", fake)
    monkeypatch.delitem(sys.modules, "cudf", raising=False)
    monkeypatch.setattr(sys, "meta_path", [BrokenCudf(), *sys.meta_path])
    cudf_compat.cudf_version.cache_clear()
    try:
        assert cudf_compat.cudf_version() == (26, 2)
    finally:
        cudf_compat.cudf_version.cache_clear()


def test_the_version_gate_declines_clearly_when_neither_package_imports(monkeypatch: Any) -> None:
    monkeypatch.setitem(sys.modules, "cudf", None)  # ``import cudf`` raises
    monkeypatch.setitem(sys.modules, "cudf_polars", None)
    cudf_compat.cudf_version.cache_clear()
    try:
        with pytest.raises(NotImplementedError, match="neither cudf nor cudf_polars"):
            cudf_compat.cudf_version()
    finally:
        cudf_compat.cudf_version.cache_clear()
