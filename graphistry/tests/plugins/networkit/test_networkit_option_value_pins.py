"""Pinned values for combinations of backend options.

Each PageRank row sets one option or a combination of them, as keywords and inside ``params``. Read a failure against the
single-option rows: if they pass and a combination fails, the options interact. PageRank values come from a plain power
iteration; group and community answers are the unique optimum on a graph built to have one.
"""
import importlib
from typing import Any, Dict, Iterator, List

import numpy as np
import pandas as pd
import pytest

import graphistry

# tests/plugins has folders named graphblas, networkit and scipy, which satisfy `import x` when x is not installed
REAL_MODULE = {"graphblas": "graphblas.semiring", "networkit": "networkit.centrality", "scipy": "scipy.sparse", "igraph": "igraph"}

EDGES = pd.DataFrame({"s": [0, 0, 1, 1, 2, 3, 3, 4, 5], "d": [1, 2, 2, 3, 0, 4, 5, 0, 0],
                      "w": [8.0, 1.0, 1.0, 5.0, 3.0, 1.0, 9.0, 2.0, 4.0]})
# two hubs, 0 and 5: the one best group of one is {0}, of two is {0, 5}
HUBS = pd.DataFrame({"s": [0, 0, 0, 0, 0, 5, 5], "d": [1, 2, 3, 4, 5, 6, 7]})
# two triangles and one very heavy bridge
BRIDGE = pd.DataFrame({"s": [0, 1, 2, 3, 4, 5, 2], "d": [1, 2, 0, 4, 5, 3, 3], "w": [1.0] * 6 + [50.0]})


def graph(edges: pd.DataFrame = EDGES) -> Any:
    ids = sorted(set(edges["s"]) | set(edges["d"]))
    return graphistry.nodes(pd.DataFrame({"id": ids}), "id").edges(edges, "s", "d")


def column(out: Any, name: str) -> np.ndarray:
    return out._nodes.sort_values("id")[name].to_numpy()


# (id, options, expected)
PAGERANK = [
    ("none", {}, [0.348222, 0.172994, 0.246517, 0.098523, 0.066872, 0.066872]),
    ("w", {'weights': 'w'}, [0.277371, 0.234569, 0.084427, 0.191153, 0.041248, 0.171232]),
    ("d", {'damping': 0.5}, [0.295597, 0.157233, 0.196541, 0.122642, 0.113994, 0.113994]),
    ("it", {'max_iter': 2}, [0.329583, 0.21625, 0.256979, 0.065729, 0.065729, 0.065729]),
    ("tol", {'tol': 0.1}, [0.355172, 0.165073, 0.256979, 0.116906, 0.052935, 0.052935]),
    ("w+d", {'weights': 'w', 'damping': 0.5}, [0.265944, 0.201531, 0.114902, 0.167304, 0.091699, 0.15862]),
    ("w+it", {'weights': 'w', 'max_iter': 2}, [0.242616, 0.365, 0.088881, 0.131906, 0.03716, 0.134437]),
    ("w+tol", {'weights': 'w', 'tol': 0.1}, [0.267584, 0.220474, 0.089205, 0.223854, 0.039888, 0.158995]),
    ("d+it", {'damping': 0.5, 'max_iter': 2}, [0.291667, 0.166667, 0.197917, 0.114583, 0.114583, 0.114583]),
    ("d+tol", {'damping': 0.5, 'tol': 0.05}, [0.296875, 0.15625, 0.197917, 0.125, 0.111979, 0.111979]),
    ("w+d+it", {'weights': 'w', 'damping': 0.5, 'max_iter': 2}, [0.261574, 0.231481, 0.114969, 0.14892, 0.090972, 0.152083]),
    ("w+d+tol", {'weights': 'w', 'damping': 0.5, 'tol': 0.05}, [0.262346, 0.199588, 0.117155, 0.179784, 0.090779, 0.150347]),
    ("it+tol", {'max_iter': 2, 'tol': 0.1}, [0.329583, 0.21625, 0.256979, 0.065729, 0.065729, 0.065729]),
    ("w+d+it+tol", {'weights': 'w', 'damping': 0.5, 'max_iter': 2, 'tol': 0.05}, [0.261574, 0.231481, 0.114969, 0.14892, 0.090972, 0.152083]),
    ("tol-before-it", {'max_iter': 5, 'tol': 0.1}, [0.355172, 0.165073, 0.256979, 0.116906, 0.052935, 0.052935]),
]


@pytest.mark.parametrize("options,expected", [row[1:] for row in PAGERANK], ids=[row[0] for row in PAGERANK])
def test_networkit_pagerank_option_combinations(options: Dict[str, Any], expected: List[float]) -> None:
    pytest.importorskip(REAL_MODULE["networkit"])

    for out in (graph().compute_networkit("pagerank", **options), graph().compute_networkit("pagerank", params=dict(options))):
        np.testing.assert_allclose(column(out, "pagerank"), expected, rtol=0, atol=2e-6)


@pytest.mark.parametrize("alg,options,expected", [
    ("betweenness", {}, [14.0, 10.0, 1.0, 8.0, 1.5, 1.5]),
    ("betweenness", {"weights": "w"}, [14.0, 10.0, 1.0, 8.0, 3.0, 0.0]),
    ("dijkstra", {"params": {"source": 0}}, [0.0, 1.0, 1.0, 2.0, 3.0, 3.0]),
    ("dijkstra", {"params": {"source": 0}, "weights": "w"}, [0.0, 8.0, 1.0, 13.0, 14.0, 22.0]),
], ids=["betweenness", "betweenness-w", "dijkstra", "dijkstra-w"])
def test_networkit_path_algorithms_read_weights(alg: str, options: Dict[str, Any], expected: List[float]) -> None:
    pytest.importorskip(REAL_MODULE["networkit"])

    np.testing.assert_allclose(column(graph().compute_networkit(alg, **options), alg), expected, rtol=0, atol=1e-9)


# the 0.5 row is what NetworKit returns when it stops early; it has no closed form
@pytest.mark.parametrize("options,expected", [
    ({}, [0.5925, 0.4201, 0.4900, 0.2934, 0.2705, 0.2705]),
    ({"tol": 0.5}, [0.6429, 0.4003, 0.4488, 0.3275, 0.2426, 0.2426]),
], ids=["converged", "tol"])
def test_networkit_eigenvector_reads_tol(options: Dict[str, Any], expected: List[float]) -> None:
    pytest.importorskip(REAL_MODULE["networkit"])

    for kwargs in (options, {"params": dict(options)} if options else {}):
        out = graph().compute_networkit("eigenvector_centrality", directed=False, **kwargs)
        np.testing.assert_allclose(column(out, "eigenvector_centrality"), expected, rtol=0, atol=2e-4)


@pytest.mark.parametrize("alg", ["group_degree", "group_closeness", "top_closeness"])
@pytest.mark.parametrize("k,members", [(1, [0]), (2, [0, 5])], ids=["k1", "k2"])
def test_networkit_k_picks_the_one_best_group(alg: str, k: int, members: List[int]) -> None:
    pytest.importorskip(REAL_MODULE["networkit"])

    for options in ({"k": k}, {"params": {"k": k}}):
        picked = column(graph(HUBS).compute_networkit(alg, directed=False, **options), alg)
        assert np.flatnonzero(picked).tolist() == members


@pytest.fixture
def one_thread() -> Iterator[None]:
    # multi-threaded PLM can stop in another local optimum (about 1 call in 16 on the weighted rows)
    pytest.importorskip(REAL_MODULE["networkit"])
    networkit = importlib.import_module("networkit")
    threads = networkit.getMaxNumberOfThreads()
    networkit.setNumberOfThreads(1)
    yield
    networkit.setNumberOfThreads(threads)


@pytest.mark.parametrize("alg", ["louvain", "parallel_leiden"])
@pytest.mark.parametrize("options,groups", [
    ({}, [[0, 1, 2], [3, 4, 5]]),
    ({"weights": "w"}, [[0, 1], [2, 3], [4, 5]]),
    ({"params": {"weights": "w"}}, [[0, 1], [2, 3], [4, 5]]),
], ids=["unweighted", "weights", "params-weights"])
def test_networkit_weights_change_the_communities(
        alg: str, options: Dict[str, Any], groups: List[List[int]], one_thread: None) -> None:
    pytest.importorskip(REAL_MODULE["networkit"])

    nodes = graph(BRIDGE).compute_networkit(alg, directed=False, **options)._nodes

    assert sorted(sorted(part["id"].tolist()) for _, part in nodes.groupby(alg)) == groups


@pytest.mark.parametrize("backend", ["graphblas", "scipy", "networkit", "igraph"])
def test_backends_agree_on_array_weights_with_damping_and_tol(backend: str) -> None:
    pytest.importorskip(REAL_MODULE[backend])

    tolerance: Dict[str, Any] = {} if backend == "igraph" else {"tol": 1e-10}  # igraph has no tol and always converges

    out = graph().compute_pagerank(backend=backend, weights=EDGES["w"].to_numpy(), damping=0.5, **tolerance)

    np.testing.assert_allclose(column(out, "pagerank"), [0.265944, 0.201531, 0.114902, 0.167304, 0.091699, 0.15862],
                               rtol=0, atol=1e-5)
