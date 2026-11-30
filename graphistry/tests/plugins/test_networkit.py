"""Tests for the optional upstream NetworKit graph plugin."""

import builtins
import inspect
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


class FakeGraph:
    def __init__(self, n, weighted=False, directed=False):
        self.n = n
        self.weighted = weighted
        self.directed = directed
        self.edge_input = None

    def addEdges(self, data):
        self.edge_input = data

    def numberOfNodes(self):
        return self.n

    def degree(self, node):
        return 2


def _fake_networkit():
    instances = []

    class Scores:
        def __init__(self, graph, **kwargs):
            self.graph = graph
            self.kwargs = kwargs
            self.maxIterations = None
            instances.append(self)

        def run(self):
            return self

        def scores(self):
            return [1.0 / self.graph.n] * self.graph.n

    class Partition:
        def __init__(self, graph):
            self.graph = graph

        def getVector(self):
            return [node % 2 for node in range(self.graph.n)]

    class PLM:
        def __init__(self, graph):
            self.graph = graph

        def run(self):
            return self

        def getPartition(self):
            return Partition(self.graph)

    class LocalClusteringCoefficient(Scores):
        def scores(self):
            return [1.0] * self.graph.n

    return SimpleNamespace(
        Graph=FakeGraph,
        centrality=SimpleNamespace(
            PageRank=Scores,
            Betweenness=Scores,
            EstimateBetweenness=Scores,
            LocalClusteringCoefficient=LocalClusteringCoefficient,
        ),
        community=SimpleNamespace(PLM=PLM),
        _test_instances=instances,
    )


def _graph():
    import graphistry

    edges = pd.DataFrame({"src": ["a", "b", "c", "a"], "dst": ["b", "c", "a", "b"]})
    return graphistry.edges(edges, "src", "dst").materialize_nodes()


def test_to_networkit_uses_dense_numpy_edge_arrays(monkeypatch):
    from graphistry.plugins import networkit as plugin

    monkeypatch.setattr(plugin, "_networkit", _fake_networkit)
    graph = _graph().to_networkit(directed=False)
    assert isinstance(graph, FakeGraph)
    assert graph.edge_input is not None
    edge_arrays = graph.edge_input[1] if graph.weighted else graph.edge_input
    assert all(isinstance(values, np.ndarray) for values in edge_arrays)
    assert edge_arrays[0].dtype == np.int64
    assert edge_arrays[1].dtype == np.int64


@pytest.mark.parametrize("algorithm", ["pagerank", "betweenness", "louvain"])
def test_compute_networkit_algorithms_attach_node_values(monkeypatch, algorithm):
    from graphistry.plugins import networkit as plugin

    monkeypatch.setattr(plugin, "_networkit", _fake_networkit)
    result = _graph().compute_networkit(algorithm, directed=False)
    assert result._nodes is not None
    assert algorithm in result._nodes


def test_compute_networkit_triangle_counts_are_integer_and_ignore_parallel_edges(monkeypatch):
    from graphistry.plugins import networkit as plugin

    monkeypatch.setattr(plugin, "_networkit", _fake_networkit)
    result = _graph().compute_networkit("triangles", directed=False)
    assert result._nodes is not None
    assert result._nodes["triangles"].tolist() == [1, 1, 1]


def test_networkit_cypher_call_and_write(monkeypatch):
    from graphistry.plugins import networkit as plugin

    monkeypatch.setattr(plugin, "_networkit", _fake_networkit)
    graph = _graph()
    rows = graph.gfql(
        "CALL graphistry.networkit.pagerank() YIELD nodeId, pagerank RETURN nodeId, pagerank"
    )
    assert rows._nodes is not None and {"nodeId", "pagerank"}.issubset(rows._nodes.columns)
    written = graph.gfql("CALL graphistry.networkit.louvain.write({out_col: 'cluster'})")
    assert written._nodes is not None and "cluster" in written._nodes.columns


def test_networkit_reports_missing_optional_dependency(monkeypatch):
    real_import = builtins.__import__

    def without_networkit(name, *args, **kwargs):
        if name == "networkit":
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_networkit)
    from graphistry.plugins import networkit as plugin

    with pytest.raises(ImportError, match="require the upstream networkit package"):
        plugin.to_networkit(_graph())


def test_networkit_exposes_pagerank_and_sampled_betweenness_parameters(monkeypatch):
    from graphistry.plugins import networkit as plugin

    nk = _fake_networkit()
    monkeypatch.setattr(plugin, "_networkit", lambda: nk)
    graph = _graph()
    graph.compute_networkit("pagerank", directed=False, damping=0.7, tol=1e-7, max_iter=25)
    pagerank = nk._test_instances[-1]
    assert pagerank.kwargs == {"damp": 0.7, "tol": 1e-7}
    assert pagerank.maxIterations == 25

    graph.compute_networkit("betweenness", directed=False, params={"nSamples": 2, "normalized": True})
    assert nk._test_instances[-1].kwargs == {"nSamples": 2, "normalized": True}


def test_networkit_weighted_numpy_addedges_matches_upstream_11():
    pytest.importorskip("networkit")
    edges = pd.DataFrame({"src": ["a", "b", "c", "a"], "dst": ["b", "c", "a", "b"]})
    import graphistry

    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    converted = graph.to_networkit(directed=False, weights=(2.0, 3.0, 5.0, 7.0))
    assert converted.numberOfEdges() == 3
    assert sorted(float(weight) for _, _, weight in converted.iterEdgesWeights()) == [3.0, 5.0, 9.0]


def test_networkit_upstream_pagerank_and_sampled_betweenness_parameters():
    pytest.importorskip("networkit")
    graph = _graph()
    ranked = graph.compute_networkit("pagerank", directed=False, damping=0.7, tol=1e-7, max_iter=25)
    assert ranked._nodes is not None
    assert np.isfinite(ranked._nodes["pagerank"].to_numpy()).all()
    sampled = graph.compute_networkit(
        "betweenness", directed=False, params={"nSamples": 2, "normalized": True}
    )
    assert sampled._nodes is not None
    assert np.isfinite(sampled._nodes["betweenness"].to_numpy()).all()


def test_networkit_undirected_pagerank_matches_igraph_with_duplicate_and_reciprocal_edges():
    pytest.importorskip("networkit")
    pytest.importorskip("igraph")
    edges = pd.DataFrame({
        "src": ["a", "a", "b", "b", "c", "a"],
        "dst": ["b", "b", "a", "c", "b", "c"],
    })
    import graphistry

    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    actual = graph.compute_networkit("pagerank", directed=False)._nodes.set_index("id")["pagerank"]
    expected = graph.compute_igraph("pagerank", directed=False)._nodes.set_index("id")["pagerank"]
    pd.testing.assert_series_equal(actual.sort_index(), expected.sort_index(), check_names=False, atol=1e-5)


def test_plottable_networkit_signature_exposes_algorithm_options():
    from graphistry.Plottable import Plottable

    params = inspect.signature(Plottable.compute_networkit).parameters
    assert {"damping", "tol", "max_iter", "k", "normalized", "params"}.issubset(params)
