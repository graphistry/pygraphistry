"""PageRank of ``compute_networkx`` and ``CALL graphistry.nx.pagerank`` against a direct solve."""

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pytest

import graphistry
from graphistry.Plottable import Plottable
from graphistry.compute.exceptions import GFQLValidationError

nx = pytest.importorskip("networkx")

ALPHA = 0.85
PARAMS = {"alpha": ALPHA, "tol": 1e-12, "max_iter": 1000}
Edge = Tuple[str, str, float]
Scores = Dict[str, float]

CASES: Dict[str, Tuple[List[Edge], bool]] = {
    "simple-directed": ([("a", "b", 1), ("b", "c", 2), ("c", "a", 3), ("a", "c", 4)], True),
    "simple-undirected": ([("a", "b", 1), ("b", "c", 2), ("c", "d", 3)], False),
    "parallel-directed": ([("a", "b", 5), ("a", "b", 1), ("a", "b", 1), ("a", "c", 2), ("c", "a", 1)], True),
    "parallel-undirected": ([("a", "b", 1), ("a", "b", 2), ("b", "a", 4), ("b", "c", 1), ("a", "c", 9)], False),
    "zero-weight-directed": ([("a", "b", 0), ("a", "c", 2), ("c", "a", 1)], True),
    "zero-weight-undirected": ([("a", "b", 0), ("a", "b", 3), ("b", "c", 0), ("c", "d", 1)], False),
    "zero-out-weight-dangles": ([("a", "b", 0), ("a", "c", 0), ("c", "a", 1)], True),
    "all-zero": ([("a", "b", 0), ("b", "a", 0)], True),
    "self-loops-directed": ([("a", "a", 2), ("a", "a", 1), ("a", "b", 1), ("b", "a", 1)], True),
    "self-loops-undirected": ([("a", "a", 2), ("a", "a", 1), ("a", "b", 4), ("b", "c", 1)], False),
    "no-edges": ([], True),
}
NODES = ["a", "b", "c", "d", "isolated"]


def _exact(edges: List[Edge], directed: bool, weighted: bool) -> Scores:
    """Solve the PageRank equations directly. An undirected self-loop is one arc, not two."""
    size = len(NODES)
    arcs = np.zeros((size, size))
    for source, target, weight in edges:
        i, j = NODES.index(source), NODES.index(target)
        arcs[i, j] += weight if weighted else 1
        if not directed and i != j:
            arcs[j, i] += weight if weighted else 1
    totals = arcs.sum(axis=1)
    steps = np.array([row / total if total else np.full(size, 1 / size) for row, total in zip(arcs, totals)])
    scores = np.linalg.solve(np.eye(size) - ALPHA * steps.T, np.full(size, (1 - ALPHA) / size))
    return dict(zip(NODES, scores.tolist()))


def _graph(edges: List[Edge]) -> Plottable:
    frame = pd.DataFrame(edges, columns=["s", "d", "w"]).astype({"w": "float64"})
    return graphistry.nodes(pd.DataFrame({"id": NODES}), "id").edges(frame, "s", "d")


def _compute(g: Plottable, directed: bool, weight: Optional[Any]) -> Scores:
    params = PARAMS if weight is None else {**PARAMS, "weight": weight}
    nodes = g.compute_networkx("pagerank", out_col="pr", directed=directed, params=params)._nodes
    return dict(zip(nodes["id"], nodes["pr"]))


def _call(directed: bool, weight: Optional[Any]) -> Tuple[str, Dict[str, Any]]:
    options = {**PARAMS, "directed": directed, "out_col": "pr"}
    if weight is not None:
        options["weight"] = weight
    return "{" + ", ".join(f"{key}: ${key}" for key in options) + "}", options


def _call_rows(g: Plottable, directed: bool, weight: Optional[Any]) -> Scores:
    arguments, options = _call(directed, weight)
    query = f"CALL graphistry.nx.pagerank({arguments}) YIELD nodeId, pr RETURN nodeId, pr"
    rows = g.gfql(query, params=options)._nodes
    return dict(zip(rows["nodeId"], rows["pr"]))


def _call_write(g: Plottable, directed: bool, weight: Optional[Any]) -> Scores:
    arguments, options = _call(directed, weight)
    nodes = g.gfql(f"CALL graphistry.nx.pagerank.write({arguments})", params=options)._nodes
    return dict(zip(nodes["id"], nodes["pr"]))


Run = Callable[[Plottable, bool, Optional[Any]], Scores]
ENTRY_POINTS = [_compute, _call_rows, _call_write]


@pytest.mark.parametrize("run", ENTRY_POINTS)
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("name", list(CASES))
def test_pagerank_matches_direct_solve(run: Run, weighted: bool, name: str) -> None:
    edges, directed = CASES[name]

    scores = run(_graph(edges), directed, "w" if weighted else None)

    assert scores == pytest.approx(_exact(edges, directed, weighted), abs=1e-9)
    assert sum(scores.values()) == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("run", ENTRY_POINTS)
def test_weight_column_is_ignored_unless_named(run: Run) -> None:
    edges, directed = CASES["parallel-directed"]
    g = _graph(edges)
    # networkx.pagerank reads an attribute of this name without being asked
    g = g.edges(g._edges.rename(columns={"w": "weight"}), "s", "d")

    assert run(g, directed, None) == pytest.approx(_exact(edges, directed, False), abs=1e-9)
    assert run(g, directed, "weight") == pytest.approx(_exact(edges, directed, True), abs=1e-9)


def _error(g: Plottable, weight: Any, gfql: bool) -> Exception:
    with pytest.raises(GFQLValidationError if gfql else ValueError) as caught:
        (_call_rows if gfql else _compute)(g, True, weight)
    if gfql:
        assert caught.value.context["field"] == "call.args.weight"
    return caught.value


@pytest.mark.parametrize("gfql", [False, True])
@pytest.mark.parametrize(
    "weights",
    [[1.0, -1.0], [1.0, float("inf")], [1.0, None], ["1", "heavy"]],
    ids=["negative", "infinite", "missing", "text"],
)
def test_unusable_weights_are_rejected(weights: List[Any], gfql: bool) -> None:
    g = graphistry.edges(pd.DataFrame({"s": ["a", "b"], "d": ["b", "c"], "w": weights}), "s", "d")

    assert "PageRank weight 'w'" in str(_error(g, "w", gfql))


@pytest.mark.parametrize("gfql", [False, True])
@pytest.mark.parametrize("weight", ["nope", 3])
def test_unknown_weight_column_is_rejected(weight: Any, gfql: bool) -> None:
    assert repr(weight) in str(_error(_graph(CASES["simple-directed"][0]), weight, gfql))


def test_nullable_integer_weights() -> None:
    edges, directed = CASES["parallel-directed"]
    g = _graph(edges)
    g = g.edges(g._edges.astype({"w": "Int64"}), "s", "d")

    assert _compute(g, directed, "w") == pytest.approx(_exact(edges, directed, True), abs=1e-9)


@pytest.mark.parametrize("run", ENTRY_POINTS)
def test_polars_edges(run: Run) -> None:
    pl = pytest.importorskip("polars")
    edges, directed = CASES["parallel-undirected"]
    frame = pl.DataFrame({"s": [e[0] for e in edges], "d": [e[1] for e in edges], "w": [float(e[2]) for e in edges]})
    g = graphistry.nodes(pl.DataFrame({"id": NODES}), "id").edges(frame, "s", "d")

    assert run(g, directed, "w") == pytest.approx(_exact(edges, directed, True), abs=1e-9)


@pytest.mark.parametrize("weight", [None, "w"])
def test_supplied_graph_uses_its_edge_attribute(weight: Optional[str]) -> None:
    edges, _ = CASES["parallel-directed"]
    supplied = nx.MultiDiGraph()
    supplied.add_nodes_from(NODES)
    supplied.add_edges_from((s, d, {"w": w}) for s, d, w in edges)

    params = {**PARAMS, "weight": weight}
    nodes = _graph([]).compute_networkx("pagerank", out_col="pr", params=params, G=supplied)._nodes

    assert dict(zip(nodes["id"], nodes["pr"])) == pytest.approx(_exact(edges, True, weight is not None), abs=1e-9)


@pytest.mark.parametrize("run", ENTRY_POINTS)
def test_finite_weight_rescaling(run: Run) -> None:
    edges = [("a", "b", 1.0), ("a", "c", 1.0), ("b", "a", 0.0)]
    large = [(s, d, w * 1e308) for s, d, w in edges]
    scores = run(_graph(large), True, "w")
    assert scores == pytest.approx(_exact(edges, True, True), abs=1e-9)
    assert sum(scores.values()) == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("weight", ["w", "missing"])
def test_supplied_graph_missing_attribute_defaults_to_one(weight: str) -> None:
    supplied = nx.MultiDiGraph()
    supplied.add_nodes_from(NODES)
    supplied.add_edge("a", "b", w=3.0)
    supplied.add_edge("a", "c")
    params = {**PARAMS, "weight": weight}
    result = _graph([]).compute_networkx("pagerank", out_col="pr", params=params, G=supplied)._nodes
    expected = _exact([("a", "b", 3.0), ("a", "c", 1.0)], True, weight == "w")
    assert dict(zip(result["id"], result["pr"])) == pytest.approx(expected, abs=1e-9)


def test_supplied_out_of_range_weight() -> None:
    supplied = nx.MultiDiGraph()
    supplied.add_nodes_from(NODES)
    supplied.add_edge("a", "b", w=10**400)
    with pytest.raises(ValueError):
        _graph([]).compute_networkx("pagerank", params={"weight": "w"}, G=supplied)
