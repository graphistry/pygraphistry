from types import ModuleType, SimpleNamespace
import sys

import pandas as pd
import pytest

from graphistry.plugins.cugraph import (
    _dense_positional_node_results,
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

    null_nodes = pd.DataFrame({"id": [0, None, 2]})
    null_edges = pd.DataFrame({"src": [0, None], "dst": [1, 2]})
    float_edges = pd.DataFrame({"src": [0.0, 1.0], "dst": [1.0, 2.0]})
    string_edges = pd.DataFrame({"src": ["a", "b"], "dst": ["b", "c"]})
    negative_edges = pd.DataFrame({"src": [-1, 2], "dst": [1, 2]})
    out_of_range_edges = pd.DataFrame({"src": [0, 4], "dst": [1, 2]})
    duplicate_nodes = pd.DataFrame({"id": [0, 1, 1]})

    assert _has_dense_contiguous_cugraph_ids(
        empty_edges, "src", "dst", dense_nodes, "id"
    )
    assert not _has_dense_contiguous_cugraph_ids(empty_edges, "src", "dst", None, None)
    assert _has_dense_contiguous_cugraph_ids(empty_edges, "src", "dst", nodes, "id")
    assert not _has_dense_contiguous_cugraph_ids(empty_edges, "src", "dst", null_nodes, "id")
    assert not _has_dense_contiguous_cugraph_ids(null_edges, "src", "dst", dense_nodes, "id")
    assert not _has_dense_contiguous_cugraph_ids(float_edges, "src", "dst", dense_nodes, "id")
    assert not _has_dense_contiguous_cugraph_ids(string_edges, "src", "dst", dense_nodes, "id")
    assert not _has_dense_contiguous_cugraph_ids(negative_edges, "src", "dst", dense_nodes, "id")
    assert not _has_dense_contiguous_cugraph_ids(out_of_range_edges, "src", "dst", dense_nodes, "id")
    assert not _has_dense_contiguous_cugraph_ids(empty_edges, "src", "dst", duplicate_nodes, "id")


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


def test_pandas_conversion_receives_renumber_and_store_transposed(monkeypatch):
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
    assert graph_object.captured["store_transposed"] is True


def test_dense_positional_results_preserve_node_order_and_dtype():
    nodes = pd.DataFrame({"id": pd.array([2, 0, 1], dtype="int32")})
    results = pd.DataFrame({"id": [0, 1, 2], "score": [0.1, 0.2, 0.3]})

    aligned = _dense_positional_node_results(nodes, "id", results, "score")

    assert aligned is not None
    assert aligned["id"].dtype == "int32"
    assert aligned["score"].tolist() == [0.3, 0.1, 0.2]

    empty = _dense_positional_node_results(
        pd.DataFrame({"id": []}), "id", results, "score"
    )
    assert empty is not None
    assert empty["score"].tolist() == []


def test_dense_positional_result_guards_fall_back_to_none():
    nodes = pd.DataFrame({"id": [0]})
    results = pd.DataFrame({"id": [0], "score": [1.0]})
    assert _dense_positional_node_results(None, "id", results, "score") is None
    assert _dense_positional_node_results(nodes, None, results, "score") is None
    assert _dense_positional_node_results(nodes, "id", pd.DataFrame(), "score") is None
    assert _dense_positional_node_results(nodes, "id", results.to_dict(), "score") is None


def test_dense_positional_results_reject_missing_or_unsorted_vertices():
    nodes = pd.DataFrame({"id": [0, 1, 2]})
    missing_isolates = pd.DataFrame({"id": [0, 1], "score": [0.1, 0.2]})
    unsorted_results = pd.DataFrame({"id": [2, 0, 1], "score": [0.3, 0.1, 0.2]})

    assert _dense_positional_node_results(nodes, "id", missing_isolates, "score") is None
    assert _dense_positional_node_results(nodes, "id", unsorted_results, "score") is None


def test_dense_positional_result_accepts_matching_cudf_frames(monkeypatch):
    from types import SimpleNamespace

    class DataFrame:
        pass

    class Nodes(DataFrame):
        def __init__(self):
            self.values = pd.DataFrame({"id": [1, 0]})

        def __getitem__(self, column):
            return self.values[column]

        def take(self, values):
            raise AssertionError("take should run on results, not nodes")

    monkeypatch.setitem(sys.modules, "cudf", SimpleNamespace(DataFrame=DataFrame))
    monkeypatch.setitem(sys.modules, "cudf", None)
    results = pd.DataFrame({"id": [0, 1], "score": [0.2, 0.1]})
    assert _dense_positional_node_results(Nodes(), "id", results, "score") is None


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


