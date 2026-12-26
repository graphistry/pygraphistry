"""A missing required parameter is refused by name, not left to fail inside GraphBLAS-Algorithms."""
import pandas as pd
import pytest

import graphistry

EDGES = pd.DataFrame({"s": ["a", "b", "c"], "d": ["b", "c", "a"]})


@pytest.mark.parametrize("alg,missing", [
    ("ancestors", "source"), ("descendants", "source"), ("descendants_at_distance", "source"), ("efficiency", "u"),
    ("node_connected_component", "n"), ("is_k_regular", "k"), ("is_isolate", "n"), ("has_path", "source"),
    ("bellman_ford_path", "source"), ("bellman_ford_path_length", "source"),
])
def test_missing_param_is_named(alg: str, missing: str) -> None:
    pytest.importorskip("graphblas_algorithms")
    graph = graphistry.edges(EDGES, "s", "d").materialize_nodes()
    params = {"distance": 1} if alg == "descendants_at_distance" else {}

    with pytest.raises(ValueError, match=f"params.{missing}"):
        graph.compute_graphblas(alg, params=params)


@pytest.mark.parametrize("alg", ["reciprocity", "overall_reciprocity"])
def test_reciprocity_refuses_an_undirected_graph(alg: str) -> None:
    pytest.importorskip("graphblas_algorithms")
    graph = graphistry.edges(EDGES, "s", "d").materialize_nodes()

    with pytest.raises(ValueError, match="requires directed=True"):
        graph.compute_graphblas(alg, directed=False)
    assert graph.compute_graphblas(alg)._nodes is not None
