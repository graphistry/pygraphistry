"""`import graphistry` must not import cuDF (optional GPU dependency, about 1 s of import latency)."""
import subprocess
import sys
import types

import pandas as pd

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
    code = "import sys; import graphistry; print('cudf' in sys.modules)"
    proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "False", proc.stdout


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


def test_enumerator_converts_only_cudf_frames_through_the_cudf_branch(monkeypatch):
    fake_cudf = types.ModuleType("cudf")

    class FakeFrame:
        __module__ = "cudf.core.dataframe"

        def to_pandas(self):
            return pd.DataFrame({"a": [1]})

    class FakeSeries:
        __module__ = "cudf.core.series"

        def to_pandas(self):
            return pd.Series([1, 2])

    fake_cudf.DataFrame = FakeFrame
    fake_cudf.Series = FakeSeries
    fake_cudf.Index = type("FakeIndex", (), {"__module__": "cudf.core.index"})
    monkeypatch.setitem(sys.modules, "cudf", fake_cudf)
    converted = _to_pandas(FakeFrame())
    assert isinstance(converted, pd.DataFrame) and list(converted["a"]) == [1]
    assert list(_to_pandas(FakeSeries())[0]) == [1, 2]
