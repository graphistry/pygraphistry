import pandas as pd
import pytest

from graphistry.Engine import Engine
from graphistry.plugins.dispatch import _select_backend


@pytest.mark.parametrize(
    "engine,available,expected",
    [
        (Engine.PANDAS, ("igraph", "scipy", "graphblas"), "graphblas"),
        (Engine.POLARS, ("igraph", "scipy", "networkit"), "scipy"),
        (Engine.PANDAS, ("networkit", "igraph"), "networkit"),
        (Engine.CUDF, ("cugraph", "graphblas"), "cugraph"),
        (Engine.POLARS_GPU, ("cugraph", "scipy"), "cugraph"),
    ],
)
def test_auto_dispatch_uses_engine_and_preference(engine, available, expected):
    assert _select_backend(engine, "auto", available) == expected


def test_auto_dispatch_fails_when_engine_has_no_supported_backend():
    with pytest.raises(ImportError, match="requires cuGraph"):
        _select_backend(Engine.CUDF, "auto", ("scipy", "igraph"))
    with pytest.raises(ImportError, match="CPU PageRank requires"):
        _select_backend(Engine.PANDAS, "auto", ())


def test_compute_pagerank_uses_scipy_and_supports_local_cypher():
    pytest.importorskip("scipy")

    import graphistry
    from graphistry.compute.ast import call

    edges = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    g = graphistry.edges(edges, "src", "dst").materialize_nodes()
    result = g.compute_pagerank(backend="scipy")
    assert result._nodes is not None
    assert result._nodes["pagerank"].sum() == pytest.approx(1.0)

    automatic = g.compute_pagerank()
    assert automatic._nodes is not None
    assert automatic._nodes["pagerank"].sum() == pytest.approx(1.0)

    rows = g.gfql([call("compute_pagerank", {"backend": "scipy"})])
    assert rows._nodes is not None
    assert rows._nodes["pagerank"].sum() == pytest.approx(1.0)

    cypher = g.gfql("CALL graphistry.pagerank({backend: 'scipy'}) YIELD nodeId, pagerank RETURN nodeId, pagerank")
    assert cypher._nodes is not None and len(cypher._nodes) == 3
    assert set(cypher._nodes.columns) == {"nodeId", "pagerank"}

    written = g.gfql("CALL graphistry.pagerank.write({backend: 'scipy'})")
    assert written._edges is not None and len(written._edges) == 3
