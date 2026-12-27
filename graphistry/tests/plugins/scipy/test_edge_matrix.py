"""Held direct-route validation case for SciPy PageRank weights."""

import pandas as pd
import pytest


@pytest.mark.parametrize("bad_weight", [float("nan"), float("inf"), None])
def test_scipy_pagerank_rejects_nonfinite_weight_on_algorithm_route(bad_weight):
    pytest.importorskip("scipy")
    import graphistry

    edges = pd.DataFrame({"src": [10], "dst": [30], "weight": [bad_weight]})
    graph = graphistry.edges(edges, "src", "dst")
    with pytest.raises(ValueError, match="finite and non-negative"):
        graph.compute_scipy("pagerank", weights="weight")
