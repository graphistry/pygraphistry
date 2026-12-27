import subprocess
import sys

CHILD = r"""
import importlib.util, sys

class Spy:
    seen = []
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("cudf", "cupy", "cugraph", "rmm", "dask_cudf"):
            self.seen.append(name)
        return None

sys.meta_path.insert(0, Spy())
importlib.util.find_spec("cupy")
assert Spy.seen == ["cupy"], Spy.seen
del Spy.seen[:]
%s
print(",".join(sorted(set(Spy.seen))))
"""


def _attempted(body: str) -> str:
    proc = subprocess.run(
        [sys.executable, "-c", CHILD % body],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = proc.stdout.strip().splitlines()
    return lines[-1] if lines else ""


def test_import_graphistry_does_not_touch_gpu_libraries() -> None:
    assert _attempted("import graphistry") == ""


def test_pandas_gfql_does_not_touch_gpu_libraries() -> None:
    body = (
        "import pandas as pd, graphistry\n"
        "from graphistry.compute.ast import n, e_forward\n"
        "g = graphistry.edges(pd.DataFrame({'s': [1], 'd': [2]}), 's', 'd')\n"
        "g.gfql([n(), e_forward(), n()])"
    )
    assert _attempted(body) == ""


def test_check_cudf_helper_remains_callable() -> None:
    from graphistry.embed_utils import check_cudf

    ok, mod = check_cudf()
    assert isinstance(ok, bool)
    assert mod is not None


def test_cudf_loaded_after_graphistry_is_recognized() -> None:
    from types import SimpleNamespace
    from typing import cast
    from unittest.mock import patch

    import pandas as pd

    from graphistry.compute import dataframe_utils as frames
    from graphistry.embed_utils import _is_cudf_df, check_cudf
    from graphistry.gfql.ref.enumerator import _to_pandas

    class Frame:
        def __init__(self, data: dict) -> None:
            self.data = pd.DataFrame(data)

        def to_pandas(self) -> pd.DataFrame:
            return self.data

    class Index(list):
        pass

    class Series(pd.Series):
        pass

    frame = Frame({"id": [1]})
    with patch.dict(sys.modules, {"cudf": None}):
        assert not frames.is_cudf_obj(frame)
        assert not _is_cudf_df(frame)
        assert check_cudf() == (False, object)

    module = SimpleNamespace(DataFrame=Frame, Index=Index, Series=Series)
    with patch.dict(sys.modules, {"cudf": module}):
        assert check_cudf() == (True, module)
        assert _is_cudf_df(frame)
        assert not _is_cudf_df(frame.data)
        assert isinstance(frames.df_cons(cast(pd.DataFrame, frame), {"id": [2]}), Frame)
        result = _to_pandas(frame)
        assert result.equals(frame.data) and result is not frame.data
        series = Series([1, 1, None, 2])
        values = frames.series_values(series)
        assert isinstance(values, Index) and values == [1, 2]
        assert frames.domain_from_values(values) is values
        assert isinstance(frames.domain_from_values(series), Index)
        assert isinstance(frames.domain_from_values([3], frame), Index)
        assert isinstance(frames.domain_empty(frame), Index)


def test_partial_cudf_import_keeps_pandas_dispatch() -> None:
    from types import ModuleType
    from unittest.mock import patch

    import pandas as pd

    from graphistry.compute.dataframe_utils import is_cudf_obj
    from graphistry.embed_utils import _is_cudf_df
    from graphistry.gfql.ref.enumerator import _to_pandas

    df = pd.DataFrame({"id": [1]})
    with patch.dict(sys.modules, {"cudf": ModuleType("cudf")}):
        assert not is_cudf_obj(df)
        assert not _is_cudf_df(df)
        pd.testing.assert_frame_equal(_to_pandas(df), df)


def test_broken_cudf_does_not_block_cpu_detection() -> None:
    from types import ModuleType
    from unittest.mock import patch

    import pandas as pd

    from graphistry.compute.dataframe_utils import is_cudf_obj

    class Broken(ModuleType):
        def __getattr__(self, name: str) -> type:
            raise RuntimeError("GPU driver unavailable")

    with patch.dict(sys.modules, {"cudf": Broken("cudf")}):
        assert not is_cudf_obj(pd.Series([1]))
