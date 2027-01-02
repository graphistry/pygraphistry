"""PageRank reads out-degrees and checks weights inside GraphBLAS instead of copying the adjacency out."""
from typing import Any

import numpy as np
import pandas as pd
import pytest

import graphistry

gb = pytest.importorskip("graphblas")
pytest.importorskip("graphblas_algorithms")

from graphistry.plugins.graphblas import _pagerank  # noqa: E402

# a repeated edge, a self-loop, a node with only a zero-weight out edge (4), a sink (3) and an isolate (5)
EDGES = pd.DataFrame({"s": [0, 1, 2, 2, 0, 1, 4], "d": [1, 2, 0, 3, 1, 1, 0], "w": [1.0, 2.0, 3.0, 1.0, 1.0, 0.5, 0.0]})
NODES = pd.DataFrame({"id": [0, 1, 2, 3, 4, 5]})


def reference(weighted: bool, directed: bool) -> np.ndarray:
    weights = np.zeros((6, 6))
    for s, d, w in EDGES.itertuples(index=False):
        weights[s, d] += w if weighted else 1.0
        if not directed:
            weights[d, s] += w if weighted else 1.0
    out = weights.sum(axis=1)
    rank = np.full(6, 1 / 6)
    for _ in range(1000):
        share = np.divide(rank, out, out=np.zeros(6), where=out > 0)
        new = 0.85 * weights.T @ share + (0.15 + 0.85 * rank[out == 0].sum()) / 6
        rank, moved = new, np.abs(new - rank).sum()
        if moved <= 1e-13:
            break
    return rank


@pytest.mark.parametrize("frames", ["pandas", "polars", "polars-lazy"])
@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "weighted"])
@pytest.mark.parametrize("directed", [True, False], ids=["directed", "undirected"])
def test_pagerank_never_copies_the_matrix_out(monkeypatch: Any, frames: str, weighted: bool, directed: bool) -> None:
    nodes, edges = NODES, EDGES
    if frames != "pandas":
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
        if frames == "polars-lazy":
            nodes, edges = nodes.lazy(), edges.lazy()
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")

    def copied(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the adjacency matrix was copied out")

    monkeypatch.setattr(gb.Matrix, "to_coo", copied)

    out = graph.compute_graphblas("pagerank", directed=directed, tol=1e-13, max_iter=1000,
                                  weights="w" if weighted else None)._nodes

    values = out["pagerank"].to_numpy()
    np.testing.assert_allclose(values, reference(weighted, directed), rtol=0, atol=1e-10)


@pytest.mark.parametrize("bad", [-1.0, np.nan, np.inf, -np.inf])
def test_direct_callers_still_get_the_weight_error(bad: float) -> None:
    matrix = gb.Matrix.from_coo([0, 1], [1, 0], [1.0, bad], nrows=2, ncols=2, dtype=gb.dtypes.FP64)

    with pytest.raises(ValueError, match="finite and non-negative"):
        _pagerank(matrix, 0.85, 100, 1e-12)


def test_huge_finite_weights_are_not_mistaken_for_infinite_ones() -> None:
    matrix = gb.Matrix.from_coo([0, 1], [1, 0], [1.5e308, 1.5e308], nrows=2, ncols=2, dtype=gb.dtypes.FP64)

    assert _pagerank(matrix, 0.85, 100, 1e-12).tolist() == pytest.approx([0.5, 0.5])


def test_a_graph_without_edges_ranks_every_node_equally() -> None:
    matrix = gb.Matrix(gb.dtypes.FP64, 4, 4)

    assert _pagerank(matrix, 0.85, 100, 1e-12).tolist() == pytest.approx([0.25] * 4)


def _reference_graph(n, rows, cols, vals, damping=0.85, directed=True, max_iter=1000, tol=1e-13):
    weights = np.zeros((n, n))
    for s, d, w in zip(rows, cols, vals):
        weights[s, d] += w
        if not directed:
            weights[d, s] += w
    out = weights.sum(axis=1)
    rank = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        share = np.divide(rank, out, out=np.zeros(n), where=out > 0)
        new = damping * weights.T @ share + (1.0 - damping + damping * rank[out == 0].sum()) / n
        moved = np.abs(new - rank).sum()
        rank = new
        if moved <= tol:
            break
    return rank


@pytest.mark.parametrize("directed", [True, False], ids=["directed", "undirected"])
@pytest.mark.parametrize(
    "n,rows,cols,vals",
    [
        (4, [], [], []),                                   # empty graph: all dangling
        (1, [], [], []),                                   # singleton
        (3, [0], [0], [1.0]),                              # self-loop only
        (6, [0, 1, 2, 3, 4], [1, 2, 0, 4, 5], [1.0] * 5), # chain + dangling tail
        (4, [0, 0, 1, 2], [1, 1, 2, 3], [0.5, 0.5, 2.0, 3.0]),  # parallel + non-uniform weights
    ],
)
def test_dense_pagerank_matches_numpy_reference_on_edge_cases(directed, n, rows, cols, vals):
    matrix = (
        gb.Matrix(gb.dtypes.FP64, n, n)
        if not rows
        else gb.Matrix.from_coo(rows, cols, vals, nrows=n, ncols=n, dtype=gb.dtypes.FP64,
                                dup_op=gb.binary.plus)
    )
    if not directed:
        matrix = matrix.ewise_add(matrix.T, op=gb.binary.plus).new()
    got = _pagerank(matrix, 0.85, 1000, 1e-13, directed=directed, _skip_weight_check=False)
    want = _reference_graph(n, rows, cols, vals, directed=directed)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-10)


def test_dense_pagerank_empty_matrix():
    assert _pagerank(gb.Matrix(gb.dtypes.FP64, 0, 0), 0.85, 100, 1e-12).tolist() == []


def test_dense_pagerank_zero_damping_and_zero_iter():
    matrix = gb.Matrix.from_coo([0, 1], [1, 0], [1.0, 1.0], nrows=2, ncols=2, dtype=gb.dtypes.FP64)
    assert _pagerank(matrix, 0.0, 100, 1e-12, directed=False).tolist() == pytest.approx([0.5, 0.5])
    assert _pagerank(matrix, 0.85, 0, 1e-12, directed=False).tolist() == pytest.approx([0.5, 0.5])


def test_dense_pagerank_never_calls_to_coo(monkeypatch):
    directed_matrix = gb.Matrix.from_coo([0, 1, 1], [1, 2, 0], [1.0, 2.0, 3.0],
                                         nrows=3, ncols=3, dtype=gb.dtypes.FP64,
                                         dup_op=gb.binary.plus)
    matrix = directed_matrix.ewise_add(directed_matrix.T, op=gb.binary.plus).new()

    def copied(*args, **kwargs):
        raise AssertionError("the adjacency matrix was copied out")

    monkeypatch.setattr(gb.Matrix, "to_coo", copied)
    assert _pagerank(matrix, 0.85, 100, 1e-12, directed=False).tolist() == pytest.approx(
        _reference_graph(3, [0, 1, 1], [1, 2, 0], [1.0, 2.0, 3.0], directed=False).tolist()
    )


def test_unweighted_compute_graphblas_skips_weight_validation_scans(monkeypatch):
    calls = {"reduce_scalar": 0}
    original = gb.Matrix.reduce_scalar

    def counting(self, *args, **kwargs):
        calls["reduce_scalar"] += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(gb.Matrix, "reduce_scalar", counting)
    graph = graphistry.nodes(NODES, "id").edges(EDGES, "s", "d")

    graph.compute_graphblas("pagerank", directed=False, weights=None)
    assert calls["reduce_scalar"] == 0

    graph.compute_graphblas("pagerank", directed=False, weights="w")
    assert calls["reduce_scalar"] >= 1
