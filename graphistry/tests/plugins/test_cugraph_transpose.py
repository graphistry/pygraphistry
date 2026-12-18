from types import ModuleType, SimpleNamespace
import sys

import pandas as pd
import pytest

from graphistry.plugins.cugraph import (
    _has_dense_contiguous_cugraph_ids,
    to_cugraph,
)


def test_dense_contiguous_ids_accept_positions_and_reject_sparse():
    edges = pd.DataFrame({"src": [0, 1, 2], "dst": [1, 2, 0]})
    nodes = pd.DataFrame({"id": [0, 1, 2]})
    assert _has_dense_contiguous_cugraph_ids(edges, "src", "dst", nodes, "id")

    sparse = pd.DataFrame({"src": [0, 2], "dst": [2, 0]})
    assert not _has_dense_contiguous_cugraph_ids(sparse, "src", "dst", None, None)


def test_dense_id_boundaries_are_rejected_or_accepted():
    nodes = pd.DataFrame({"id": [0, 1, 2]})
    dense_nodes = pd.DataFrame({"id": [0, 1, 2, 3]})
    empty_edges = pd.DataFrame({"src": [], "dst": []})

    null_edges = pd.DataFrame({"src": [0, None], "dst": [1, 2]})
    float_edges = pd.DataFrame({"src": [0.0, 1.0], "dst": [1.0, 2.0]})
    string_edges = pd.DataFrame({"src": ["a", "b"], "dst": ["b", "c"]})
    negative_edges = pd.DataFrame({"src": [-1, 2], "dst": [1, 2]})
    out_of_range_edges = pd.DataFrame({"src": [0, 4], "dst": [1, 2]})

    assert not _has_dense_contiguous_cugraph_ids(
        empty_edges, "src", "dst", dense_nodes, "id"
    )
    assert not _has_dense_contiguous_cugraph_ids(empty_edges, "src", "dst", None, None)
    assert not _has_dense_contiguous_cugraph_ids(empty_edges, "src", "dst", nodes, "id")
    assert not _has_dense_contiguous_cugraph_ids(null_edges, "src", "dst", dense_nodes, "id")
    assert not _has_dense_contiguous_cugraph_ids(float_edges, "src", "dst", dense_nodes, "id")
    assert not _has_dense_contiguous_cugraph_ids(string_edges, "src", "dst", dense_nodes, "id")
    assert not _has_dense_contiguous_cugraph_ids(negative_edges, "src", "dst", dense_nodes, "id")
    assert not _has_dense_contiguous_cugraph_ids(out_of_range_edges, "src", "dst", dense_nodes, "id")


@pytest.mark.parametrize("ids,expected", [
    pytest.param([3, 0, 2, 1], True, id="shuffled"),
    pytest.param([0, 1, None, 3], False, id="null"),
    pytest.param([0, 1, 1, 3], False, id="duplicate-with-valid-extrema"),
])
def test_dense_node_ids_with_nonempty_edges(ids, expected):
    edges = pd.DataFrame({"src": [0, 3], "dst": [3, 0]})
    nodes = pd.DataFrame({"id": pd.Series(ids, dtype="Int64")})
    assert _has_dense_contiguous_cugraph_ids(edges, "src", "dst", nodes, "id") is expected


def test_dense_id_helper_rejects_empty_or_mismatched_frames():
    empty_nodes = pd.DataFrame({"id": []})
    edges = pd.DataFrame({"src": [], "dst": []})
    assert not _has_dense_contiguous_cugraph_ids(edges, "src", "dst", empty_nodes, "id")

    class OtherFrame:
        pass

    assert not _has_dense_contiguous_cugraph_ids(
        edges, "src", "dst", OtherFrame(), "id"
    )


def test_to_cugraph_missing_bindings_raise(monkeypatch):
    class Graph:
        def __init__(self, directed):
            self.directed = directed

        def from_pandas_edgelist(self, edges, **kwargs):
            pass

    graph = SimpleNamespace(
        _edges=pd.DataFrame({"src": [0], "dst": [1]}),
        _source=None,
        _destination="dst",
        _edge_weight=None,
        _node=None,
        _nodes=None,
    )
    monkeypatch.setitem(sys.modules, "cudf", SimpleNamespace(DataFrame=type("DataFrame", (), {})))
    monkeypatch.setitem(sys.modules, "cugraph", SimpleNamespace(Graph=Graph))
    try:
        to_cugraph(graph)
        pytest.fail("missing source binding was accepted")
    except ValueError as exc:
        assert "must bind source and destination" in str(exc)


def test_pandas_conversion_preserves_renumber_without_transpose(monkeypatch):
    class Graph:
        def __init__(self, directed):
            self.directed = directed

        def from_pandas_edgelist(self, edges, **kwargs):
            self.captured = kwargs

    fake_cugraph = SimpleNamespace(Graph=Graph)
    monkeypatch.setitem(sys.modules, "cudf", SimpleNamespace(DataFrame=type("DataFrame", (), {})))
    monkeypatch.setitem(sys.modules, "cugraph", fake_cugraph)

    graph = SimpleNamespace(
        _edges=pd.DataFrame({"src": [0, 1], "dst": [1, 0]}),
        _source="src",
        _destination="dst",
        _edge_weight=None,
        _node=None,
        _nodes=None,
    )
    graph_object = to_cugraph(graph, renumber=False, store_transposed=True)
    assert graph_object.captured["renumber"] is False
    assert "store_transposed" not in graph_object.captured


def test_cudf_conversion_receives_renumber_and_store_transposed(monkeypatch):
    class FakeDataFrame:
        def __getitem__(self, columns):
            return self

    captured = {}

    class Graph:
        def __init__(self, directed):
            self.directed = directed

        def from_cudf_edgelist(self, edges, **kwargs):
            captured.update(kwargs)

    fake_cudf = ModuleType("cudf")
    fake_cudf.DataFrame = FakeDataFrame
    fake_cugraph = SimpleNamespace(Graph=Graph)
    monkeypatch.setitem(__import__("sys").modules, "cudf", fake_cudf)
    monkeypatch.setitem(__import__("sys").modules, "cugraph", fake_cugraph)

    edges = FakeDataFrame()
    graph = SimpleNamespace(
        _edges=edges,
        _source="src",
        _destination="dst",
        _edge_weight=None,
        _node=None,
        _nodes=None,
    )

    to_cugraph(graph, renumber=False, store_transposed=True)

    assert captured["renumber"] is False
    assert captured["store_transposed"] is True


@pytest.mark.parametrize("algorithm,empty,expected", [
    ("strongly_connected_components", False, None),
    ("strongly_connected_components", True, None),
    ("connected_components", False, False),
    ("connected_components", True, None),
])
def test_dense_renumber_dispatch(monkeypatch, algorithm, empty, expected):
    import graphistry
    import graphistry.plugins.cugraph as plugin

    assert algorithm in plugin.node_compute_algs_to_attr

    class StopAfterBuild(Exception):
        pass

    def capture(graph, **kwargs):
        assert kwargs["renumber"] is expected
        raise StopAfterBuild

    monkeypatch.setattr(plugin, "to_cugraph", capture)
    monkeypatch.setitem(sys.modules, "cugraph", SimpleNamespace())
    edges = pd.DataFrame({"src": [0, 1], "dst": [1, 0]})
    nodes = pd.DataFrame({"id": [0, 1]})
    graph = graphistry.nodes(nodes, "id").edges(edges.iloc[:0] if empty else edges, "src", "dst")
    with pytest.raises(StopAfterBuild):
        plugin.compute_cugraph_core(graph, algorithm, params={})
