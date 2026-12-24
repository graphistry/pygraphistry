"""`import graphistry` must not import cuDF, an optional GPU dependency that is slow to import."""
import subprocess
import sys
import types

import pandas as pd
import pytest

import graphistry
from graphistry import PlotterBase
from graphistry.compute.dataframe_utils import (
    concat_frames,
    df_cons,
    domain_empty,
    domain_from_values,
    is_cudf_obj,
    series_values,
)
from graphistry.gfql.ref.enumerator import _to_pandas


def test_import_graphistry_does_not_load_cudf():
    # record the attempt, so this also fails where cuDF is not installed
    code = (
        "import sys\n"
        "tried = []\n"
        "class Record:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'cudf': tried.append(name)\n"
        "sys.meta_path.insert(0, Record())\n"
        "import graphistry\n"
        "print(len(tried), 'cudf' in sys.modules)\n"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.split() == ["0", "False"], proc.stdout


def test_pandas_paths_do_not_import_cudf(monkeypatch):
    monkeypatch.setitem(sys.modules, "cudf", None)  # any `import cudf` from here raises ImportError
    frame = pd.DataFrame({"a": [1, 2]})
    assert is_cudf_obj(frame) is False
    assert df_cons(frame, {"a": [3]}).equals(pd.DataFrame({"a": [3]}))
    assert len(concat_frames([frame, frame])) == 4
    assert list(series_values(pd.Series([1, 2, 2])).tolist()) == [1, 2]
    assert len(domain_empty()) == 0
    assert list(domain_from_values([1, 2])) == [1, 2]
    assert _to_pandas(frame).equals(frame)
    assert sys.modules.get("cudf") is None


def test_is_cudf_obj_reads_sys_modules_and_never_imports_cudf(monkeypatch):
    from graphistry.Engine import is_cudf_object

    monkeypatch.delitem(sys.modules, "cudf", raising=False)

    class CudfNamedClass:
        __module__ = "cudf.core.dataframe"

    assert is_cudf_obj(pd.DataFrame({"a": [1]})) is False
    assert is_cudf_object(None) is False
    assert is_cudf_obj(CudfNamedClass()) is False
    assert "cudf" not in sys.modules
    fake = types.ModuleType("cudf")
    fake.DataFrame = type("FakeCudfFrame", (), {"__module__": "cudf.core.dataframe"})
    fake.Series = type("FakeCudfSeries", (), {"__module__": "cudf.core.series"})
    fake.Index = type("FakeCudfIndex", (), {"__module__": "cudf.core.index"})
    monkeypatch.setitem(sys.modules, "cudf", fake)
    assert is_cudf_obj(fake.DataFrame()) is True
    assert is_cudf_object(fake.Series()) is True
    assert is_cudf_obj(fake.Index()) is True
    assert is_cudf_obj(pd.DataFrame({"a": [1]})) is False
    assert is_cudf_object(None) is False


@pytest.mark.parametrize("upload", ["to_arrow", "plot_dispatch"])
def test_uploading_a_polars_graph_never_tries_to_import_cudf(monkeypatch, upload):
    pl = pytest.importorskip("polars")
    tried = []

    class Record:
        def find_spec(self, name, path=None, target=None):
            if name in ("cudf", "dask_cudf"):
                tried.append(name)

    for name in ("cudf", "dask_cudf"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(sys, "meta_path", [Record(), *sys.meta_path])
    for cached in (PlotterBase.maybe_cudf, PlotterBase.maybe_dask_cudf):  # a cached answer would hide an attempt
        cached.cache_clear()
    g = graphistry.edges(pl.DataFrame({"s": [0], "d": [1]}), "s", "d")

    if upload == "to_arrow":
        assert g.to_arrow().num_rows == 1
    else:
        g._plot_dispatch(g._edges, None, "name", "description")

    assert tried == []


def test_the_enumerator_converts_a_frame_or_series_that_offers_to_pandas():
    """A cuDF frame and a cuDF series both do; no cuDF import is needed to use that."""

    class Frame:
        def to_pandas(self):
            return pd.DataFrame({"a": [1]})

    class Series:
        def to_pandas(self):
            return pd.Series([1, 2])

    assert _to_pandas(Frame())["a"].tolist() == [1]
    assert _to_pandas(Series())[0].tolist() == [1, 2]
