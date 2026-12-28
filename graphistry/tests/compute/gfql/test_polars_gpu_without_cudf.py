"""Each GPU capability gate must read its own package's version."""
import sys
from types import SimpleNamespace
from typing import Any, Iterator, Optional

import pytest

from graphistry.Engine import Engine
from graphistry.compute.gfql import cudf_compat
from graphistry.compute.gfql.call.executor import _compute_engine_for_offengine_call


@pytest.fixture(autouse=True)
def clear_versions() -> Iterator[None]:
    cudf_compat.cudf_version.cache_clear()
    cudf_compat.cudf_polars_version.cache_clear()
    yield
    cudf_compat.cudf_version.cache_clear()
    cudf_compat.cudf_polars_version.cache_clear()


@pytest.mark.parametrize("native, plugin", [
    ("26.02.01", "26.02.01"),
    ("26.02.01", "26.10.00"),
    ("26.10.00", "26.02.01"),
    ("26.10.00", None),
    (None, "26.10.00"),
    (None, None),
])
def test_independent_gpu_requirements(
    monkeypatch: Any, native: Optional[str], plugin: Optional[str]
) -> None:
    cudf = None if native is None else SimpleNamespace(
        __version__=native, DataFrame=type("DataFrame", (), {}),
        Series=type("Series", (), {}), from_pandas=lambda frame: frame,
    )
    cudf_polars = None if plugin is None else SimpleNamespace(__version__=plugin)
    monkeypatch.setitem(sys.modules, "cudf", cudf)
    monkeypatch.setitem(sys.modules, "cudf_polars", cudf_polars)

    if plugin is None:
        with pytest.raises(NotImplementedError, match="cudf_polars"):
            cudf_compat.cudf_polars_version()
    else:
        assert cudf_compat.cudf_polars_version() == (26, int(plugin.split(".")[1]))

    if native is None:
        with pytest.raises(NotImplementedError, match="cuDF"):
            cudf_compat.cudf_version()
        with pytest.raises(NotImplementedError, match="cuDF is unavailable"):
            _compute_engine_for_offengine_call(Engine.POLARS_GPU, "compute_cugraph")
    else:
        assert cudf_compat.cudf_version() == (26, int(native.split(".")[1]))
        assert _compute_engine_for_offengine_call(Engine.POLARS_GPU, "compute_cugraph") == Engine.CUDF


def test_polars_version_never_imports_native_cudf(monkeypatch: Any) -> None:
    class BrokenCudf:
        def find_spec(self, name: str, path: Any = None, target: Any = None) -> None:
            if name == "cudf":
                pytest.fail("Polars GPU version lookup imported native cuDF")

    monkeypatch.setitem(sys.modules, "cudf_polars", SimpleNamespace(__version__="26.02.01"))
    monkeypatch.delitem(sys.modules, "cudf", raising=False)
    monkeypatch.setattr(sys, "meta_path", [BrokenCudf(), *sys.meta_path])
    assert cudf_compat.cudf_polars_version() == (26, 2)


def test_native_cudf_cannot_supply_the_polars_gpu_aggregate_gate(monkeypatch: Any) -> None:
    pl = pytest.importorskip("polars")
    from graphistry.compute.gfql.lazy import ExecutionTarget, target_mode
    from graphistry.compute.gfql.lazy.engine.polars.row_pipeline import _agg_expr

    monkeypatch.setattr(cudf_compat, "cudf_version", lambda: (26, 10))
    monkeypatch.setitem(sys.modules, "cudf_polars", None)
    with target_mode(ExecutionTarget.GPU), pytest.raises(NotImplementedError, match="cudf_polars"):
        _agg_expr("count_distinct", "value", ["value"], "n", {"value": pl.Int64})
