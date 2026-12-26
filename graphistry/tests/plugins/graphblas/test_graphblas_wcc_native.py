"""connected_components: the same labels as NetworkX, numbered by first node, without one search per component."""
from typing import Any

import numpy as np
import pandas as pd
import pytest

import graphistry

pytest.importorskip("graphblas")
ga = pytest.importorskip("graphblas_algorithms")
nx = pytest.importorskip("networkx")


def clique(nodes: range) -> list:
    return [(a, b) for a in nodes for b in nodes if a < b]


def shuffled(pairs: list, count: int, seed: int) -> list:
    return list(map(tuple, np.random.default_rng(seed).permutation(count)[np.array(pairs)].tolist()))


SHAPES = {
    "isolates-only-loops": ([(2, 2)], 5),
    "one-node": ([(0, 0)], 1),
    "pairs-and-isolates": ([(5, 4), (1, 0), (8, 9), (9, 8)], 11),
    "chain-high-to-low": ([(i + 1, i) for i in reversed(range(600))], 601),
    "chain-shuffled": (shuffled([(i, i + 1) for i in range(600)], 601, 7), 601),
    "tree-shuffled": (shuffled([(i, (i - 1) // 2) for i in range(1, 500)], 500, 8), 500),
    "star-centred-last": ([(199, i) for i in range(199)], 200),
    "two-cliques": (clique(range(20, 40)) + clique(range(0, 20)), 41),
}
for seed in range(8):
    count = 50 * (seed + 1)
    edges = np.random.default_rng(seed).integers(0, count, (count // 2 + seed * 9, 2)).tolist()
    SHAPES[f"random-{seed}"] = (list(map(tuple, edges)), count)


@pytest.mark.parametrize("frames", ["pandas", "polars", "polars-lazy"])
@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_labels_follow_the_first_node_of_each_component(shape: str, frames: str) -> None:
    pairs, count = SHAPES[shape]
    reference = nx.Graph()
    reference.add_nodes_from(range(count))
    reference.add_edges_from(pairs)
    expected = np.zeros(count, dtype=np.int64)
    for label, members in enumerate(sorted(nx.connected_components(reference), key=min)):
        expected[list(members)] = label
    nodes, edges = pd.DataFrame({"id": range(count)}), pd.DataFrame(pairs, columns=["s", "d"])
    if frames != "pandas":
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
        if frames == "polars-lazy":
            nodes, edges = nodes.lazy(), edges.lazy()

    frame = graphistry.nodes(nodes, "id").edges(edges, "s", "d").compute_graphblas("connected_components", directed=False)._nodes

    values = frame["connected_components"].to_numpy()
    assert values.dtype == np.int64
    assert values.tolist() == expected.tolist()


def test_components_are_not_searched_one_at_a_time(monkeypatch: Any) -> None:
    def searched(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("one graph search per component")

    monkeypatch.setattr(ga, "node_connected_component", searched)
    graph = graphistry.nodes(pd.DataFrame({"id": range(6)}), "id").edges(pd.DataFrame({"s": [0, 2], "d": [1, 3]}), "s", "d")

    out = graph.compute_graphblas("connected_components", directed=False)._nodes

    assert out["connected_components"].tolist() == [0, 0, 1, 1, 2, 3]
