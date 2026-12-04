"""Held correctness cases for NetworKit ID mapping and self-loop parity."""

import pandas as pd
import pytest


@pytest.mark.parametrize("algorithm", ["pagerank", "betweenness", "louvain", "triangles"])
def test_networkit_noncontiguous_integer_ids_are_preserved(algorithm):
    pytest.importorskip("networkit")
    import graphistry

    nodes = pd.DataFrame({"id": [10, 30, 90, 150]})
    edges = pd.DataFrame({"src": [10, 30], "dst": [30, 90]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    result = graph.compute_networkit(algorithm, directed=False)
    assert result._nodes["id"].tolist() == [10, 30, 90, 150]
    assert len(result._nodes[algorithm]) == len(nodes)


@pytest.mark.parametrize("directed", [False, True])
def test_networkit_betweenness_self_loop_matches_igraph(directed):
    pytest.importorskip("networkit")
    pytest.importorskip("igraph")
    import graphistry

    nodes = pd.DataFrame({"id": ["a", "b", "c", "isolated"]})
    edges = pd.DataFrame({"src": ["a", "a", "b"], "dst": ["a", "b", "c"]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    actual = graph.compute_networkit("betweenness", directed=directed)._nodes.set_index("id")["betweenness"]
    expected = graph.compute_igraph("betweenness", directed=directed)._nodes.set_index("id")["betweenness"]
    pd.testing.assert_series_equal(actual.sort_index(), expected.sort_index(), check_names=False, atol=1e-8, rtol=1e-6)


def test_networkit_pagerank_rejects_nan_weight_on_algorithm_route():
    pytest.importorskip("networkit")
    import graphistry

    edges = pd.DataFrame({"src": [10], "dst": [30], "weight": [float("nan")]})
    graph = graphistry.edges(edges, "src", "dst")
    with pytest.raises(ValueError, match="finite and non-negative"):
        graph.compute_networkit("pagerank", weights="weight")


@pytest.mark.parametrize("algorithm", ["pagerank", "betweenness", "louvain"])
@pytest.mark.parametrize("bad_weight", [float("nan"), float("inf")])
def test_networkit_algorithms_reject_nonfinite_weight(algorithm, bad_weight):
    pytest.importorskip("networkit")
    import graphistry

    edges = pd.DataFrame({"src": [10], "dst": [30], "weight": [bad_weight]})
    graph = graphistry.edges(edges, "src", "dst")
    with pytest.raises(ValueError, match="finite and non-negative"):
        graph.compute_networkit(algorithm, weights="weight")


@pytest.mark.parametrize("shape", ["self-loop", "duplicate-edge"])
def test_networkit_louvain_edge_shapes_return_partition(shape):
    pytest.importorskip("networkit")
    import graphistry

    ids = [10, 30, 90]
    if shape == "self-loop":
        pairs = [(10, 10), (10, 30), (30, 90)]
    else:
        pairs = [(10, 30), (10, 30), (30, 90)]
    edges = pd.DataFrame(pairs, columns=["src", "dst"])
    graph = graphistry.nodes(pd.DataFrame({"id": ids}), "id").edges(edges, "src", "dst")
    result = graph.compute_networkit("louvain", directed=False)
    assert result._nodes["id"].tolist() == ids
    assert len(result._nodes["louvain"]) == len(ids)
    assert (result._nodes["louvain"] >= 0).all()
