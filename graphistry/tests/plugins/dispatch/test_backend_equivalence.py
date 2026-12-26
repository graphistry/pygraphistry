"""Every graph backend must give the same answer on the same small graph.

``GRAPHS`` holds the graphs with hand-written distances and components, so backends that share
a mistake still fail. PageRank is compared with a direct solve of its linear system.

To add a graph, add a ``Case``. To add an algorithm, add its expected values to ``expected_values``
and one entry per backend to ``RUNNERS``.
"""

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple, Union

import numpy as np
import pandas as pd
import pytest

import graphistry
from graphistry.Plottable import Plottable

INF = float("inf")
OUT = "result"
DAMPING = 0.85
PATH_ALGORITHMS = ("hops", "unit-distances", "distances")
NodeId = Union[str, int]
Values = Dict[NodeId, float]


@dataclass(frozen=True)
class Case:
    """A graph, and its distances from the first node in ``nodes``."""

    name: str
    directed: bool
    nodes: Tuple[NodeId, ...]
    edges: Tuple[Tuple[NodeId, NodeId, float], ...]
    hops: Tuple[float, ...]
    distances: Tuple[float, ...]
    components: Tuple[int, ...]

    @property
    def source(self) -> NodeId:
        return self.nodes[0]

    def graph(self) -> Plottable:
        ids = pd.Series(list(self.nodes), dtype=None if self.nodes else "int64")
        edges = pd.DataFrame(
            {
                "src": pd.Series([s for s, _, _ in self.edges], dtype=ids.dtype),
                "dst": pd.Series([d for _, d, _ in self.edges], dtype=ids.dtype),
                "weight": pd.Series([w for _, _, w in self.edges], dtype="float64"),
            }
        )
        return graphistry.nodes(pd.DataFrame({"id": ids}), "id").edges(edges, "src", "dst")


# "c" is two steps from "a", or one step over a heavier edge
TRIANGLE = (("a", "b", 1.0), ("b", "c", 2.0), ("a", "c", 5.0), ("c", "d", 1.0))
# the lightest a-b edge is neither the first nor the last one
PARALLEL = (("a", "b", 4.0), ("a", "b", 1.0), ("a", "b", 3.0), ("b", "c", 1.0), ("a", "c", 3.0))

GRAPHS = (
    Case("directed", True, ("a", "b", "c", "d"), TRIANGLE, (0, 1, 1, 2), (0, 1, 3, 4), (0, 0, 0, 0)),
    Case("undirected", False, ("d", "c", "b", "a"), TRIANGLE, (0, 1, 2, 2), (0, 1, 3, 4), (0, 0, 0, 0)),
    Case("against-the-edges", True, ("d", "a", "b", "c"), TRIANGLE, (0, INF, INF, INF), (0, INF, INF, INF), (0, 0, 0, 0)),
    Case("parallel-directed", True, ("a", "b", "c"), PARALLEL, (0, 1, 1), (0, 1, 2), (0, 0, 0)),
    Case("parallel-undirected", False, ("c", "b", "a"), PARALLEL, (0, 1, 1), (0, 1, 2), (0, 0, 0)),
    Case(
        "reciprocal-undirected", False, ("a", "b", "c"),
        (("a", "b", 5.0), ("b", "a", 2.0), ("b", "c", 1.0)),
        (0, 1, 2), (0, 2, 3), (0, 0, 0),
    ),
    Case(
        "self-loops-directed", True, ("a", "b", "c"),
        (("a", "a", 7.0), ("a", "b", 2.0), ("b", "c", 1.0), ("c", "c", 1.0)),
        (0, 1, 2), (0, 2, 3), (0, 0, 0),
    ),
    Case(
        "self-loops-undirected", False, ("a", "b", "c"),
        (("a", "a", 7.0), ("a", "b", 2.0), ("b", "c", 1.0)),
        (0, 1, 2), (0, 2, 3), (0, 0, 0),
    ),
    Case("isolated-node", True, ("a", "lonely", "b"), (("a", "b", 2.0),), (0, INF, 1), (0, INF, 2), (0, 1, 0)),
    Case(
        "disconnected", False, ("a", "x", "b", "y", "c"),
        (("a", "b", 1.0), ("b", "c", 1.0), ("x", "y", 1.0)),
        (0, INF, 1, INF, 2), (0, INF, 1, INF, 2), (0, 1, 0, 1, 0),
    ),
    Case(
        "zero-weight", True, ("a", "b", "c", "d"),
        (("a", "b", 0.0), ("b", "c", 0.0), ("a", "c", 1.0), ("c", "d", 2.0)),
        (0, 1, 1, 2), (0, 0, 0, 2), (0, 0, 0, 0),
    ),
    Case(
        "non-contiguous-ids", True, (900, 7, -3, 40),
        ((900, 7, 2.0), (7, -3, 2.0), (-3, 40, 2.0)),
        (0, 1, 2, 3), (0, 2, 4, 6), (0, 0, 0, 0),
    ),
    Case("singleton", True, ("a",), (), (0,), (0,), (0,)),
    Case("empty", True, (), (), (), (), ()),
)


def exact_pagerank(case: Case, weighted: bool) -> List[float]:
    """Solve PageRank directly: parallel edges add up and a node without out-edges links to every node."""
    size = len(case.nodes)
    if size == 0:
        return []
    arcs = np.zeros((size, size))
    for source, target, weight in case.edges:
        row, column, strength = case.nodes.index(source), case.nodes.index(target), weight if weighted else 1.0
        arcs[row, column] += strength
        if not case.directed:
            arcs[column, row] += strength
    out_strength = arcs.sum(axis=1, keepdims=True)
    dangling = out_strength == 0
    transitions = np.where(dangling, 1.0 / size, arcs / np.where(dangling, 1.0, out_strength))
    scores = np.linalg.solve(np.eye(size) - DAMPING * transitions.T, np.full(size, (1 - DAMPING) / size))
    return [float(score) for score in scores]


def expected_values(algorithm: str, case: Case) -> Values:
    values = {
        "hops": lambda: case.hops,
        "unit-distances": lambda: case.hops,
        "distances": lambda: case.distances,
        "components": lambda: case.components,
        "pagerank": lambda: exact_pagerank(case, weighted=False),
        "weighted-pagerank": lambda: exact_pagerank(case, weighted=True),
    }[algorithm]()
    return dict(zip(case.nodes, values))


def _cugraph_distances(g: Plottable, case: Case) -> Plottable:
    return g.bind(edge_weight="weight").compute_cugraph(
        "sssp", out_col=OUT, directed=case.directed, params={"source": case.source}
    )


def _cugraph_weighted_pagerank(g: Plottable, case: Case) -> Plottable:
    return g.bind(edge_weight="weight").compute_cugraph(
        "pagerank", out_col=OUT, directed=case.directed, params={"alpha": DAMPING, "tol": 1e-8, "max_iter": 500}
    )


Runner = Callable[[Plottable, Case], Plottable]

# igraph and NetworkX have no single-source distances here, and compute_networkx takes no weights.
RUNNERS: Dict[Tuple[str, str], Runner] = {
    ("hops", "graphblas"): lambda g, c: g.compute_graphblas(
        "single_source_shortest_path_length", out_col=OUT, directed=c.directed, params={"source": c.source}),
    ("hops", "networkit"): lambda g, c: g.compute_networkit(
        "bfs", out_col=OUT, directed=c.directed, params={"source": c.source}),
    ("hops", "scipy"): lambda g, c: g.compute_scipy(
        "shortest_path", out_col=OUT, directed=c.directed, params={"source": c.source}),
    ("hops", "cugraph"): lambda g, c: g.compute_cugraph(
        "bfs", out_col=OUT, directed=c.directed, params={"start": c.source}),
    # the weighted algorithms, called without weights
    ("unit-distances", "graphblas"): lambda g, c: g.compute_graphblas(
        "single_source_bellman_ford_path_length", out_col=OUT, directed=c.directed, params={"source": c.source}),
    ("unit-distances", "networkit"): lambda g, c: g.compute_networkit(
        "dijkstra", out_col=OUT, directed=c.directed, params={"source": c.source}),
    ("unit-distances", "scipy"): lambda g, c: g.compute_scipy(
        "dijkstra", out_col=OUT, directed=c.directed, params={"source": c.source}),
    ("distances", "graphblas"): lambda g, c: g.compute_graphblas(
        "single_source_bellman_ford_path_length", out_col=OUT, directed=c.directed, weights="weight",
        params={"source": c.source}),
    ("distances", "networkit"): lambda g, c: g.compute_networkit(
        "dijkstra", out_col=OUT, directed=c.directed, weights="weight", params={"source": c.source}),
    ("distances", "scipy"): lambda g, c: g.compute_scipy(
        "dijkstra", out_col=OUT, directed=c.directed, weights="weight", params={"source": c.source}),
    ("distances", "cugraph"): _cugraph_distances,
    ("components", "graphblas"): lambda g, c: g.compute_graphblas(
        "connected_components", out_col=OUT, directed=False),
    ("components", "networkit"): lambda g, c: g.compute_networkit(
        "connected_components", out_col=OUT, directed=False),
    ("components", "scipy"): lambda g, c: g.compute_scipy(
        "connected_components", out_col=OUT, directed=c.directed),
    ("components", "igraph"): lambda g, c: g.compute_igraph(
        "clusters", out_col=OUT, directed=c.directed, params={"mode": "weak"}),
    ("components", "networkx"): lambda g, c: g.compute_networkx(
        "connected_components", out_col=OUT, directed=c.directed),
    ("components", "cugraph"): lambda g, c: g.compute_cugraph(
        "connected_components", out_col=OUT, directed=False),
    ("pagerank", "graphblas"): lambda g, c: g.compute_graphblas(
        "pagerank", out_col=OUT, directed=c.directed, params={"damping": DAMPING, "tol": 1e-8, "max_iter": 500}),
    ("pagerank", "networkit"): lambda g, c: g.compute_networkit(
        "pagerank", out_col=OUT, directed=c.directed, params={"damping": DAMPING, "tol": 1e-8, "max_iter": 500}),
    ("pagerank", "scipy"): lambda g, c: g.compute_scipy(
        "pagerank", out_col=OUT, directed=c.directed, damping=DAMPING, tol=1e-8, max_iter=500),
    ("pagerank", "igraph"): lambda g, c: g.compute_igraph(
        "pagerank", out_col=OUT, directed=c.directed, params={"damping": DAMPING}),
    ("pagerank", "networkx"): lambda g, c: g.compute_networkx(
        "pagerank", out_col=OUT, directed=c.directed, params={"alpha": DAMPING, "tol": 1e-8, "max_iter": 500}),
    ("pagerank", "cugraph"): lambda g, c: g.compute_cugraph(
        "pagerank", out_col=OUT, directed=c.directed, params={"alpha": DAMPING, "tol": 1e-8, "max_iter": 500}),
    ("weighted-pagerank", "graphblas"): lambda g, c: g.compute_graphblas(
        "pagerank", out_col=OUT, directed=c.directed, weights="weight",
        params={"damping": DAMPING, "tol": 1e-8, "max_iter": 500}),
    ("weighted-pagerank", "networkit"): lambda g, c: g.compute_networkit(
        "pagerank", out_col=OUT, directed=c.directed, weights="weight",
        params={"damping": DAMPING, "tol": 1e-8, "max_iter": 500}),
    ("weighted-pagerank", "scipy"): lambda g, c: g.compute_scipy(
        "pagerank", out_col=OUT, directed=c.directed, weights="weight", damping=DAMPING, tol=1e-8, max_iter=500),
    ("weighted-pagerank", "igraph"): lambda g, c: g.compute_igraph(
        "pagerank", out_col=OUT, directed=c.directed, params={"damping": DAMPING, "weights": "weight"}),
    ("weighted-pagerank", "cugraph"): _cugraph_weighted_pagerank,
}


# What has to be importable, where the name of the backend is not enough: without the package,
# the test folder of the same name next to this one can be imported instead.
REQUIRED_MODULES: Dict[str, List[str]] = {
    "graphblas": ["graphblas.core", "graphblas_algorithms"],
    "networkit": ["networkit.graph"],
    "scipy": ["scipy.sparse"],
}


def require_backend(backend: str) -> None:
    for module in REQUIRED_MODULES.get(backend, [backend]):
        pytest.importorskip(module)


def run_backend(algorithm: str, backend: str, case: Case) -> Values:
    nodes = RUNNERS[(algorithm, backend)](case.graph(), case)._nodes
    if not isinstance(nodes, pd.DataFrame):
        nodes = nodes.to_pandas()
    assert sorted(nodes["id"], key=str) == sorted(case.nodes, key=str), "one row per node"
    values = {node: float(value) for node, value in zip(nodes["id"], nodes[OUT])}
    if algorithm in PATH_ALGORITHMS:
        return {node: INF if _is_unreachable(algorithm, backend, value) else value for node, value in values.items()}
    return values


def _is_unreachable(algorithm: str, backend: str, value: float) -> bool:
    """Whether ``value`` is the marker that this backend documents for a node it cannot reach."""
    if backend == "graphblas" and algorithm == "hops":
        return value == -1
    if backend == "cugraph":
        # the largest value of the dtype, or a null for a node without edges
        return np.isnan(value) or value >= np.iinfo(np.int32).max
    return value == INF


def assert_equivalent(algorithm: str, actual: Values, expected: Values) -> None:
    assert set(actual) == set(expected)
    if algorithm == "components":
        # labels are arbitrary, only the grouping counts
        def groups(values: Values) -> set:
            return {frozenset(n for n in values if values[n] == label) for label in values.values()}

        assert groups(actual) == groups(expected)
    elif algorithm in PATH_ALGORITHMS:
        assert actual == expected
    else:
        assert actual == pytest.approx(expected, abs=1e-6)


# Differences that exist today. The marks are strict, so a fix has to remove its entry.
KNOWN_DIFFERENCES = {
    ("pagerank", "networkx", name): "compute_networkx merges parallel edges and counts an undirected self-loop once"
    for name in ("parallel-directed", "parallel-undirected", "reciprocal-undirected", "self-loops-undirected")
}


def _params() -> list:
    params = []
    for algorithm, backend in RUNNERS:
        for case in GRAPHS:
            if algorithm in PATH_ALGORITHMS and not case.nodes:
                continue  # an empty graph has no source node
            reason = KNOWN_DIFFERENCES.get((algorithm, backend, case.name))
            marks = () if reason is None else pytest.mark.xfail(strict=True, raises=AssertionError, reason=reason)
            params.append(pytest.param(algorithm, backend, case, id=f"{algorithm}-{backend}-{case.name}", marks=marks))
    return params


def check_backend(algorithm: str, backend: str, case: Case) -> None:
    assert_equivalent(algorithm, run_backend(algorithm, backend, case), expected_values(algorithm, case))


@pytest.mark.parametrize("algorithm,backend,case", _params())
def test_backend_matches_expected_values(algorithm: str, backend: str, case: Case) -> None:
    require_backend(backend)
    check_backend(algorithm, backend, case)


@pytest.mark.parametrize("algorithm,backend", list(RUNNERS))
def test_one_wrong_node_is_reported(monkeypatch: pytest.MonkeyPatch, algorithm: str, backend: str) -> None:
    require_backend(backend)
    case = next(case for case in GRAPHS if case.name == "directed")
    runner = RUNNERS[(algorithm, backend)]
    check_backend(algorithm, backend, case)

    def diverging(g: Plottable, c: Case) -> Plottable:
        result = runner(g, c)
        nodes = result._nodes
        return result.nodes(nodes.assign(**{OUT: nodes[OUT] + 0.001 * (nodes["id"] == "c")}), "id")

    monkeypatch.setitem(RUNNERS, (algorithm, backend), diverging)
    with pytest.raises(AssertionError):
        check_backend(algorithm, backend, case)
