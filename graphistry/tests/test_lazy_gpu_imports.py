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
