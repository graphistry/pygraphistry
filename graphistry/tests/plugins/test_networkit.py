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


@pytest.mark.parametrize(
    ("algorithm", "expected_type"),
    [
        ("pagerank", "float64"),
        ("betweenness", "float64"),
        ("louvain", "int64"),
        ("triangles", "int64"),
    ],
)
def test_networkit_algorithm_schema_matches_runtime_dtype(algorithm, expected_type):
    pytest.importorskip("networkit")
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import schema_effect_for_call

    result = _graph().compute_networkit(algorithm)
    assert result._nodes is not None
    effect = schema_effect_for_call("compute_networkit", {"alg": algorithm})
    assert effect is not None
    actual_dtype = str(result._nodes[algorithm].dtype)
    assert actual_dtype == expected_type
    assert effect.adds_node_properties[algorithm] == ScalarType(actual_dtype)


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


def test_networkit_louvain_defaults_to_undirected_and_rejects_directed(monkeypatch):
    from graphistry.plugins import networkit as plugin

    nk = _fake_networkit()
    graphs = []

    class RecordingGraph(FakeGraph):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            graphs.append(self)

    nk.Graph = RecordingGraph
    monkeypatch.setattr(plugin, "_networkit", lambda: nk)
    graph = _graph()
    graph.compute_networkit("louvain")
    assert graphs[-1].directed is False
    with pytest.raises(ValueError, match="requires directed=False"):
        graph.compute_networkit("louvain", directed=True)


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
    import graphistry

    edge_cases = [
        (
            pd.DataFrame({
                "src": ["a", "a", "b", "b", "c", "a", "a", "a"],
                "dst": ["b", "b", "a", "c", "b", "c", "a", "a"],
            }),
            None,
        ),
        (
            pd.DataFrame({
                "src": ["a", "a", "b", "b", "c", "a", "a", "a"],
                "dst": ["b", "b", "a", "c", "b", "c", "a", "a"],
                "weight": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0],
            }),
            "weight",
        ),
    ]
    for edges, weights in edge_cases:
        graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
        actual = graph.compute_networkit(
            "pagerank", directed=False, weights=weights
        )._nodes.set_index("id")["pagerank"]
        oracle_kwargs = (
            {"params": {"weights": weights}} if weights is not None else {}
        )
        expected = graph.compute_igraph(
            "pagerank", directed=False, **oracle_kwargs
        )._nodes.set_index("id")["pagerank"]
        pd.testing.assert_series_equal(
            actual.sort_index(), expected.sort_index(),
            check_names=False, check_dtype=False, atol=1e-5, rtol=1e-5,
        )


def test_networkit_pagerank_matches_igraph_with_isolate_and_dangling_node():
    pytest.importorskip("networkit")
    pytest.importorskip("igraph")
    import graphistry

    nodes = pd.DataFrame({"id": [0, 1, 2, 3]})
    edges = pd.DataFrame({"src": [0, 1, 0], "dst": [1, 0, 2]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    for directed in (True, False):
        actual = graph.compute_networkit(
            "pagerank", directed=directed
        )._nodes.set_index("id")["pagerank"].sort_index()
        expected = graph.compute_igraph(
            "pagerank", directed=directed
        )._nodes.set_index("id")["pagerank"].sort_index()
        assert actual.index.tolist() == nodes["id"].tolist()
        assert np.isfinite(actual.to_numpy()).all()
        assert actual.sum() == pytest.approx(1.0)
        pd.testing.assert_series_equal(
            actual, expected, check_names=False, atol=1e-6
        )


def test_networkit_pagerank_matches_igraph_on_native_polars_frames():
    pytest.importorskip("networkit")
    pytest.importorskip("igraph")
    pl = pytest.importorskip("polars")
    import graphistry

    edges = pl.DataFrame({"src": ["a", "a", "b", "c"], "dst": ["b", "c", "c", "a"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes(engine="polars")
    for directed in (True, False):
        actual = graph.compute_networkit("pagerank", directed=directed)
        expected = graph.compute_igraph("pagerank", directed=directed)
        assert isinstance(actual._nodes, pl.DataFrame)
        assert isinstance(actual._edges, pl.DataFrame)
        actual_scores = actual._nodes.to_pandas().set_index("id")["pagerank"].sort_index()
        expected_scores = expected._nodes.to_pandas().set_index("id")["pagerank"].sort_index()
        pd.testing.assert_series_equal(
            actual_scores, expected_scores, check_names=False, check_dtype=False, atol=1e-5, rtol=1e-5
        )


def test_networkit_pagerank_treats_zero_weight_edges_as_dangling():
    pytest.importorskip("networkit")
    pytest.importorskip("igraph")
    import graphistry

    edges = pd.DataFrame({"src": [0, 1], "dst": [1, 0], "weight": [0.0, 1.0]})
    graph = graphistry.edges(edges, "src", "dst").nodes(pd.DataFrame({"id": [0, 1]}), "id")
    result = graph.compute_networkit("pagerank", directed=True, weights="weight", max_iter=100)
    expected = graph.compute_igraph(
        "pagerank", directed=True, params={"weights": "weight"}
    )
    scores = result._nodes["pagerank"].to_numpy()
    assert np.isfinite(scores).all()
    assert scores.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(scores, expected._nodes["pagerank"].to_numpy(), atol=1e-6)


def test_networkit_gfql_schema_declares_output_column_and_integer_types():
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import (
        schema_effect_for_call,
        schema_effect_for_procedure_output,
    )

    triangle = schema_effect_for_call(
        "compute_networkit", {"alg": "triangles", "directed": False, "out_col": None}
    )
    assert triangle is not None
    assert triangle.adds_node_properties == {"triangles": ScalarType("int64")}

    louvain = schema_effect_for_call("compute_networkit", {"alg": "louvain"})
    assert louvain is not None
    assert louvain.adds_node_properties == {"louvain": ScalarType("int64")}

    written_triangles = schema_effect_for_procedure_output(
        backend="networkit", algorithm="triangles", row_kind="node", value_columns=("triangles",)
    )
    assert written_triangles is not None
    assert written_triangles.adds_node_properties == {"triangles": ScalarType("int64")}


def test_plottable_networkit_signature_exposes_algorithm_options():
    from graphistry.Plottable import Plottable
    from graphistry.plugins.networkit import compute_networkit

    protocol_signature = inspect.signature(Plottable.compute_networkit)
    runtime_signature = inspect.signature(compute_networkit)
    assert list(protocol_signature.parameters) == list(runtime_signature.parameters)
    for name in protocol_signature.parameters:
        assert protocol_signature.parameters[name].default == runtime_signature.parameters[name].default
    params = protocol_signature.parameters
    assert {"damping", "tol", "max_iter", "k", "normalized", "params"}.issubset(params)
    assert params["directed"].default is None
