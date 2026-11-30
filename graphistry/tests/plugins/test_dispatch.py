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


def test_compute_pagerank_uses_igraph_supported_parameters():
    pytest.importorskip("igraph")

    import graphistry

    edges = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    g = graphistry.edges(edges, "src", "dst").materialize_nodes()
    result = g.compute_pagerank(backend="igraph")
    assert result._nodes is not None
    assert result._nodes["pagerank"].sum() == pytest.approx(1.0)

    with pytest.raises(ValueError, match="does not support parameters.*tol"):
        g.compute_pagerank(backend="igraph", params={"tol": 1e-8})
    with pytest.raises(ValueError, match="does not support tol or max_iter"):
        g.compute_pagerank(backend="igraph", tol=1e-8)
    with pytest.raises(ValueError, match="does not support tol or max_iter"):
        g.compute_pagerank(backend="igraph", max_iter=50)


@pytest.mark.parametrize(
    "backend,dependency",
    [("graphblas", "graphblas"), ("scipy", "scipy"), ("networkit", "networkit")],
)
def test_compute_pagerank_uses_each_explicit_cpu_backend(backend, dependency):
    pytest.importorskip(dependency)

    import graphistry

    edges = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    g = graphistry.edges(edges, "src", "dst").materialize_nodes()
    result = g.compute_pagerank(backend=backend)
    assert result._nodes is not None
    assert result._nodes["pagerank"].sum() == pytest.approx(1.0, rel=1e-5)


@pytest.mark.skipif(
    __import__("os").environ.get("TEST_CUGRAPH") != "1",
    reason="Requires TEST_CUGRAPH=1 on a CUDA host",
)
def test_compute_pagerank_cugraph_binds_weight_column():
    pytest.importorskip("cugraph")
    pytest.importorskip("cudf")

    import graphistry

    edges = pd.DataFrame({
        "src": ["a", "a", "b", "c"],
        "dst": ["b", "c", "c", "a"],
        "weight": [3.0, 1.0, 2.0, 4.0],
    })
    g = graphistry.edges(edges, "src", "dst").materialize_nodes()
    result = g.compute_pagerank(backend="cugraph", engine="cudf", weights="weight")
    assert result._nodes is not None
    assert result._nodes["pagerank"].sum() == pytest.approx(1.0, rel=1e-5)


def test_compute_pagerank_polars_gfql_does_not_bridge(monkeypatch):
    pytest.importorskip("polars")
    pytest.importorskip("scipy")

    import polars as pl
    import graphistry
    from graphistry.compute.ast import call
    from graphistry.compute.gfql.call import executor

    edges = pl.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    g = graphistry.edges(edges, "src", "dst").materialize_nodes(engine="polars")

    def reject_bridge(*args, **kwargs):
        pytest.fail("native Polars PageRank attempted an off-engine frame bridge")

    monkeypatch.setattr(executor, "_bridge_graph_for_offengine_call", reject_bridge)
    result = g.gfql([call("compute_pagerank", {"backend": "scipy"})], engine="polars")
    assert isinstance(result._nodes, pl.DataFrame)
    assert result._nodes["pagerank"].sum() == pytest.approx(1.0)


def test_compute_pagerank_rejects_cugraph_weight_sequences():
    import graphistry

    edges = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    g = graphistry.edges(edges, "src", "dst").materialize_nodes()
    with pytest.raises(ValueError, match="weights to be an edge column name"):
        g.compute_pagerank(backend="cugraph", weights=[1.0, 1.0, 1.0])
