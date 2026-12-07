"""Held correctness cases for GraphBLAS empty, isolate, ID, and weight edges."""

import pandas as pd
import pytest
from importlib import metadata

try:
    metadata.version("python-graphblas")
except metadata.PackageNotFoundError:
    pytest.skip("GraphBLAS plugin tests require python-graphblas", allow_module_level=True)


def _graph(ids, edges):
    import graphistry

    nodes = pd.DataFrame({"id": ids})
    edge_frame = pd.DataFrame(edges, columns=["src", "dst", "weight"])
    return graphistry.nodes(nodes, "id").edges(edge_frame, "src", "dst")


@pytest.mark.parametrize("shape", ["empty", "single", "isolates"])
@pytest.mark.parametrize("algorithm", ["pagerank", "triangles"])
def test_graphblas_edge_shapes_return_declared_node_rows(shape, algorithm):
    pytest.importorskip("graphblas")
    ids = {"empty": [], "single": [10], "isolates": [10, 30, 90]}[shape]
    graph = _graph(ids, [])
    result = graph.compute_graphblas(algorithm, directed=(algorithm == "pagerank"))
    assert result._nodes["id"].tolist() == ids
    expected_type = "float64" if algorithm == "pagerank" else "int64"
    assert str(result._nodes[algorithm].dtype) == expected_type
    if algorithm == "triangles":
        assert result._nodes[algorithm].tolist() == [0] * len(ids)


@pytest.mark.parametrize("algorithm", ["pagerank", "triangles"])
def test_graphblas_noncontiguous_integer_ids_are_preserved(algorithm):
    pytest.importorskip("graphblas")
    graph = _graph([10, 30, 90], [(10, 10, 1.0), (10, 30, 1.0)])
    result = graph.compute_graphblas(algorithm, directed=(algorithm == "pagerank"))
    assert result._nodes["id"].tolist() == [10, 30, 90]
    if algorithm == "pagerank":
        pytest.importorskip("igraph")
        expected = graph.compute_igraph("pagerank", directed=True)._nodes.set_index("id")["pagerank"]
        actual = result._nodes.set_index("id")["pagerank"]
        pd.testing.assert_series_equal(actual.sort_index(), expected.sort_index(), check_names=False, atol=1e-6, rtol=1e-5)
    if algorithm == "triangles":
        assert result._nodes[algorithm].tolist() == [0, 0, 0]


def test_graphblas_pagerank_rejects_nan_weight_on_algorithm_route():
    pytest.importorskip("graphblas")
    graph = _graph([10, 30], [(10, 30, float("nan"))])
    with pytest.raises(ValueError, match="finite and non-negative"):
        graph.compute_graphblas("pagerank", weights="weight")
