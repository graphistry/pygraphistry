"""An option means the same thing as a keyword, inside params, and on every PageRank backend."""
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest

import graphistry
from graphistry.plugins import backends as backend_module

EDGES = pd.DataFrame({"s": [0, 0, 0, 1, 1, 2, 3, 3, 4, 5, 6, 6], "d": [1, 2, 3, 2, 4, 5, 5, 6, 6, 6, 0, 1],
                      "w": [9.0, 1.0, 1.0, 7.0, 2.0, 8.0, 1.0, 6.0, 5.0, 1.0, 3.0, 2.0]})
NODES = pd.DataFrame({"id": range(7)})
# tests/plugins has folders named graphblas, networkit and scipy, which satisfy `import x` when x is not installed
REAL_MODULE = {"graphblas": "graphblas.semiring", "networkit": "networkit.centrality", "scipy": "scipy.sparse"}


def graph() -> Any:
    return graphistry.nodes(NODES, "id").edges(EDGES, "s", "d")


def values(out: Any, column: str) -> np.ndarray:
    frame = out._nodes
    if hasattr(frame, "collect"):
        frame = frame.collect()
    if hasattr(frame, "to_pandas"):
        frame = frame.to_pandas()
    return frame.set_index("id")[column].sort_index().to_numpy(dtype=float)


@pytest.mark.parametrize("alg,kwargs,option", [
    ("pagerank", {}, {"damping": 0.3}),
    ("pagerank", {}, {"weights": "w"}),
    ("pagerank", {}, {"max_iter": 1}),
    ("pagerank", {}, {"tol": 0.5}),
    ("betweenness", {}, {"weights": "w"}),
    ("dijkstra", {"params": {"source": 0}}, {"weights": "w"}),
    ("eigenvector_centrality", {"directed": False}, {"tol": 0.5}),
])
def test_networkit_honors_options_given_in_params(alg: str, kwargs: Dict[str, Any], option: Dict[str, Any]) -> None:
    pytest.importorskip(REAL_MODULE["networkit"])
    params = dict(kwargs.get("params", {}))
    rest = {key: value for key, value in kwargs.items() if key != "params"}

    by_keyword = values(graph().compute_networkit(alg, params=params or None, **rest, **option), alg)
    by_params = values(graph().compute_networkit(alg, params={**params, **option}, **rest), alg)
    without = values(graph().compute_networkit(alg, params=params or None, **rest), alg)

    np.testing.assert_allclose(by_params, by_keyword)
    assert not np.allclose(by_keyword, without), "the option has no effect on this graph, so the test proves nothing"


@pytest.mark.parametrize("alg", ["louvain", "parallel_leiden"])
def test_networkit_communities_read_weights_from_params(monkeypatch: Any, alg: str) -> None:
    pytest.importorskip(REAL_MODULE["networkit"])
    from graphistry.plugins.networkit import _api

    seen = []
    build = _api._networkit_graph

    def recording(g: Any, directed: bool, weights: Any, **kwargs: Any) -> Any:
        seen.append(weights)
        return build(g, directed, weights, **kwargs)

    monkeypatch.setattr(_api, "_networkit_graph", recording)

    graph().compute_networkit(alg, params={"weights": "w"})

    assert seen == ["w"]


@pytest.mark.parametrize("alg", ["top_closeness", "top_harmonic_closeness", "group_degree", "group_closeness"])
def test_networkit_k_keyword_is_the_group_size(alg: str) -> None:
    pytest.importorskip(REAL_MODULE["networkit"])

    def size(**options: Any) -> int:
        # group size only: NetworKit breaks ties between equally good groups differently from run to run
        return int(values(graph().compute_networkit(alg, directed=False, **options), alg).sum())

    assert size(k=2) == size(params={"k": 2}) == 2
    assert size(k=3) == 3
    # params wins when both are given
    assert size(k=3, params={"k": 2}) == 2


@pytest.mark.parametrize("frames", ["pandas", "polars", "polars-lazy"])
@pytest.mark.parametrize("backend,module", [("graphblas", "graphblas"), ("scipy", "scipy"), ("networkit", "networkit"),
                                            ("igraph", "igraph")])
@pytest.mark.parametrize("kwargs", [{"damping": 0.3}, {"weights": "w"}, {"weights": EDGES["w"].to_numpy()}],
                         ids=["damping", "weight-column", "weight-array"])
def test_every_backend_computes_the_same_pagerank(frames: str, backend: str, module: str, kwargs: Dict[str, Any]) -> None:
    pytest.importorskip(REAL_MODULE.get(module, module))
    nodes, edges = NODES, EDGES
    if frames != "pandas":
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
        if frames == "polars-lazy":
            nodes, edges = nodes.lazy(), edges.lazy()
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    damping = kwargs.get("damping", 0.85)
    matrix = np.zeros((7, 7))
    for s, d, w in EDGES.itertuples(index=False):
        matrix[s, d] += w if "weights" in kwargs else 1.0
    expected = np.full(7, 1 / 7)
    for _ in range(500):
        expected = damping * (matrix / matrix.sum(axis=1, keepdims=True)).T @ expected + (1 - damping) / 7

    got = values(g.compute_pagerank(backend=backend, **kwargs), "pagerank")

    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-4)


def test_graphblas_without_its_c_library_is_reported_unavailable(monkeypatch: Any) -> None:
    def broken(name: str) -> None:
        if name == "suitesparse_graphblas":
            raise OSError("cannot load libgraphblas")

    monkeypatch.setattr(backend_module, "import_module", broken)
    monkeypatch.setattr(backend_module, "version", lambda _distribution: "1")

    status = {record["backend"]: record["status"] for record in backend_module.available_backends()}

    assert status == {"cugraph": "available", "graphblas": "unavailable", "scipy": "available", "networkit": "available",
                      "igraph": "available"}
