from types import ModuleType, SimpleNamespace

import pandas as pd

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


