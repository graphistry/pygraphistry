"""core_number against NetworkX, through both the array and the node-by-node peeling."""
from typing import Any

import numpy as np
import pandas as pd
import pytest

import graphistry

pytest.importorskip("graphblas")
pytest.importorskip("graphblas_algorithms")
nx = pytest.importorskip("networkx")

from graphistry.plugins.graphblas import _algorithms  # noqa: E402


def clique(nodes: range) -> list:
    return [(a, b) for a in nodes for b in nodes if a < b]


CHAIN = [(i, i + 1) for i in range(300)]
SHAPES = {
    "chain": (CHAIN, 301),
    "star": ([(0, i) for i in range(1, 200)], 200),
    "clique-with-tail": (clique(range(90)) + [(89 + i, 90 + i) for i in range(40)], 131),
    "nested": (clique(range(8)) + [(i, j) for i in range(8, 150) for j in (i % 8, (i + 3) % 8)], 150),
    "loops-repeats-isolates": ([(0, 0), (1, 2), (2, 1), (1, 2), (3, 3), (4, 5), (5, 6), (6, 4)], 9),
    "no-edges-but-loops": ([(0, 0)], 3),
}
for seed in range(6):
    rng = np.random.default_rng(seed)
    SHAPES[f"random-{seed}"] = (list(map(tuple, rng.integers(0, 120, (60 * (seed + 1), 2)).tolist())), 125)


@pytest.mark.parametrize("bulk", [1, 5, 64, 10 ** 9], ids=["all-array", "mixed", "default", "all-scalar"])
@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_core_number_matches_networkx(monkeypatch: Any, shape: str, bulk: int) -> None:
    pairs, count = SHAPES[shape]
    monkeypatch.setattr(_algorithms, "_CORE_BULK_FRONTIER", bulk, raising=False)
    expected = nx.Graph()
    expected.add_nodes_from(range(count))
    expected.add_edges_from((a, b) for a, b in pairs if a != b)
    graph = graphistry.nodes(pd.DataFrame({"id": range(count)}), "id").edges(pd.DataFrame(pairs, columns=["s", "d"]), "s", "d")

    frame = graph.compute_graphblas("core_number", directed=False)._nodes

    assert frame["core_number"].dtype == np.int64
    assert dict(zip(frame["id"], frame["core_number"])) == nx.core_number(expected)


def test_core_number_does_not_build_python_neighbor_sets(monkeypatch: Any) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("per-node Python sets were built")

    monkeypatch.setattr(_algorithms, "set", forbidden, raising=False)
    graph = graphistry.edges(pd.DataFrame(clique(range(5)), columns=["s", "d"]), "s", "d").materialize_nodes()

    assert graph.compute_graphblas("core_number", directed=False)._nodes["core_number"].tolist() == [4] * 5
