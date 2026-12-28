"""pandas GFQL, policy statistics and static plots do not need Polars: absent, or broken on import."""
import subprocess
import sys
import textwrap

import pytest

QUERY = "MATCH (a)-[]->(b) RETURN count(*) AS n"

PROGRAM = textwrap.dedent("""
    import sys

    class UnusablePolars:
        def find_spec(self, name, path=None, target=None):
            if name == "polars" or name.startswith("polars."):
                raise {error}("polars is unusable in this test")
            return None

    sys.meta_path.insert(0, UnusablePolars())

    import pandas as pd
    import graphistry
    from graphistry import e_forward, n

    g = graphistry.edges(pd.DataFrame({{"s": [0, 1], "d": [1, 2]}}), "s", "d")
    assert g.gfql({query})._nodes["n"].tolist() == [2]
    assert g.hop(hops=1)._edges.shape[0] == 2
    assert sorted(g.materialize_nodes()._nodes["id"].tolist()) == [0, 1, 2]

    seen = []
    g.gfql([n(), e_forward(), n()], policy={{"prechain": lambda context: seen.append(context.get("graph_stats"))}})
    assert any(stats and stats.get("edges") == 2 for stats in seen), seen

    assert g.plot_static(engine="mermaid-code", max_nodes=10, max_edges=10)
    try:
        g.plot_static(engine="mermaid-code", max_edges=1)
    except ValueError as error:
        assert "max_edges=1" in str(error)
    else:
        raise AssertionError("max_edges was not enforced")
    assert "polars" not in sys.modules
    print("OK")
""")


@pytest.mark.parametrize("error", ["ImportError", "ModuleNotFoundError", "RuntimeError", "AttributeError", "OSError"])
def test_pandas_works_without_a_usable_polars(error):
    program = PROGRAM.format(error=error, query=repr(QUERY))
    done = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0 and done.stdout.strip().endswith("OK"), done.stderr[-2000:]
