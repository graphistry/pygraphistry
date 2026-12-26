"""betweenness_centrality against NetworkX, across search batch sizes, frame types and both weightings."""
from typing import Any

import numpy as np
import pandas as pd
import pytest

import graphistry

pytest.importorskip("graphblas")
pytest.importorskip("graphblas_algorithms")
nx = pytest.importorskip("networkx")

from graphistry.plugins.graphblas import _algorithms  # noqa: E402

SHAPES = {
    "chain": ([(i, i + 1) for i in range(60)], 61),
    "star": ([(0, i) for i in range(1, 40)], 40),
    "grid": ([(r * 6 + c, r * 6 + c + 1) for r in range(6) for c in range(5)]
             + [(r * 6 + c, r * 6 + c + 6) for r in range(5) for c in range(6)], 36),
    "two-parts-and-isolates": ([(0, 1), (1, 2), (2, 0), (2, 3), (5, 6), (6, 7), (4, 4)], 10),
}
for seed in range(4):
    drawn = np.random.default_rng(seed).integers(0, 40, (30 * (seed + 1), 2)).tolist()
    # one entry per node pair, so that NetworkX weights and the adjacency agree
    SHAPES[f"random-{seed}"] = (list({frozenset(pair): tuple(pair) for pair in drawn}.values()), 42)


@pytest.mark.parametrize("slots", [1, 500, 4_000_000], ids=["one-source-per-batch", "small-batches", "default"])
@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "weighted"])
@pytest.mark.parametrize("directed", [True, False], ids=["directed", "undirected"])
@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_matches_networkx(monkeypatch: Any, shape: str, directed: bool, weighted: bool, slots: int) -> None:
    pairs, count = SHAPES[shape]
    monkeypatch.setattr(_algorithms, "_BETWEENNESS_BATCH_SLOTS", slots, raising=False)
    weights = [float(1 + (a + 2 * b) % 3) for a, b in pairs]
    reference = (nx.DiGraph if directed else nx.Graph)()
    reference.add_nodes_from(range(count))
    reference.add_weighted_edges_from((a, b, w) for (a, b), w in zip(pairs, weights))
    expected = nx.betweenness_centrality(reference, weight="weight" if weighted else None)
    edges = pd.DataFrame(pairs, columns=["s", "d"]).assign(w=weights)
    graph = graphistry.nodes(pd.DataFrame({"id": range(count)}), "id").edges(edges, "s", "d")

    frame = graph.compute_graphblas("betweenness_centrality", directed=directed,
                                    weights="w" if weighted else None)._nodes

    np.testing.assert_allclose(frame["betweenness_centrality"].to_numpy(), [expected[i] for i in range(count)],
                               rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("frames", ["polars", "polars-lazy"])
def test_polars_frames_give_the_pandas_scores(frames: str) -> None:
    pl = pytest.importorskip("polars")
    pairs, count = SHAPES["grid"]
    nodes, edges = pd.DataFrame({"id": range(count)}), pd.DataFrame(pairs, columns=["s", "d"])
    expected = graphistry.nodes(nodes, "id").edges(edges, "s", "d").compute_graphblas("betweenness_centrality")._nodes
    nodes_pl, edges_pl = pl.from_pandas(nodes), pl.from_pandas(edges)
    if frames == "polars-lazy":
        nodes_pl, edges_pl = nodes_pl.lazy(), edges_pl.lazy()

    out = graphistry.nodes(nodes_pl, "id").edges(edges_pl, "s", "d").compute_graphblas("betweenness_centrality")._nodes

    assert out["betweenness_centrality"].to_list() == expected["betweenness_centrality"].tolist()


def test_unweighted_search_does_not_test_nodes_one_at_a_time(monkeypatch: Any) -> None:
    scalar_checks = []
    original = np.isfinite

    def isfinite(value: Any, *args: Any, **kwargs: Any) -> Any:
        if np.ndim(value) == 0:
            scalar_checks.append(1)
        return original(value, *args, **kwargs)

    pairs, count = SHAPES["chain"]
    graph = graphistry.nodes(pd.DataFrame({"id": range(count)}), "id").edges(pd.DataFrame(pairs, columns=["s", "d"]), "s", "d")
    monkeypatch.setattr(np, "isfinite", isfinite)

    graph.compute_graphblas("betweenness_centrality")

    assert len(scalar_checks) < count
