"""Held route-level edge cases for CPU PageRank dispatch."""

from importlib.metadata import PackageNotFoundError, version
import pandas as pd
import pytest

def require_dispatch_dependency(dependency: str) -> None:
    distributions = {
        "scipy": ("scipy",),
        "graphblas": ("python-graphblas",),
        "networkit": ("networkit",),
    }
    for distribution in distributions[dependency]:
        try:
            version(distribution)
            break
        except PackageNotFoundError:
            continue
    else:
        pytest.skip(f"{dependency} dispatch tests require its installed distribution")

    module = pytest.importorskip(dependency)
    if dependency == "networkit" and not hasattr(module, "Graph"):
        pytest.skip("NetworKit dispatch tests require the native Graph API")



@pytest.mark.parametrize("backend,dependency", [("scipy", "scipy"), ("graphblas", "graphblas"), ("networkit", "networkit")])
def test_dispatch_preserves_noncontiguous_ids_and_isolates(backend, dependency):
    require_dispatch_dependency(dependency)
    pytest.importorskip("igraph")
    import graphistry

    nodes = pd.DataFrame({"id": [10, 30, 90, 150]})
    edges = pd.DataFrame({"src": [10, 10, 10, 30], "dst": [10, 30, 30, 90]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    actual = graph.compute_pagerank(backend=backend, directed=False)._nodes.set_index("id")["pagerank"]
    expected = graph.compute_igraph("pagerank", directed=False)._nodes.set_index("id")["pagerank"]
    assert actual.index.sort_values().tolist() == nodes["id"].tolist()
    pd.testing.assert_series_equal(actual.sort_index(), expected.sort_index(), check_names=False, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("backend,dependency", [("scipy", "scipy"), ("graphblas", "graphblas"), ("networkit", "networkit")])
def test_dispatch_rejects_nan_weight(backend, dependency):
    require_dispatch_dependency(dependency)
    import graphistry

    edges = pd.DataFrame({"src": [10], "dst": [30], "weight": [float("nan")]})
    graph = graphistry.edges(edges, "src", "dst")
    with pytest.raises(ValueError, match="finite(?:, | and )non-negative"):
        graph.compute_pagerank(backend=backend, weights="weight")


@pytest.mark.parametrize("backend,dependency", [("scipy", "scipy"), ("graphblas", "graphblas"), ("networkit", "networkit")])
@pytest.mark.parametrize("shape", ["empty", "single"])
def test_dispatch_empty_and_single_node_graphs(backend, dependency, shape):
    require_dispatch_dependency(dependency)
    import graphistry

    ids = [] if shape == "empty" else [10]
    nodes = pd.DataFrame({"id": pd.Series(ids, dtype="int64")})
    edges = pd.DataFrame({"src": pd.Series([], dtype="int64"), "dst": pd.Series([], dtype="int64")})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    result = graph.compute_pagerank(backend=backend)
    assert result._nodes["id"].tolist() == ids
    expected = [] if shape == "empty" else [1.0]
    assert result._nodes["pagerank"].tolist() == pytest.approx(expected)
