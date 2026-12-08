"""Optional GraphBLAS sparse graph conversion and algorithms."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from graphistry.utils._output_column import resolve_output_column
from graphistry.Engine import assign_columns
from graphistry.Plottable import Plottable
from graphistry.plugins._cpu_graph_substrate import (
    DenseGraphInput,
    guard_output_columns,
    prepare_dense_graph_input,
    simple_undirected_pairs,
)
from graphistry.plugins.graphblas._algorithms import (
    run_graphblas_algorithm,
)
from graphistry.plugins.graphblas._conversion import (
    _graphblas,
    _to_graphblas_with_data,
    to_graphblas,
)
from graphistry.plugins.graphblas._registry import (
    ALGORITHM_COLUMNS,
    COMPUTE_ALGS,
    UNDIRECTED_DEFAULT_ALGORITHMS,
)

if TYPE_CHECKING:
    import graphblas as gb  # type: ignore[import-not-found]

compute_algs = COMPUTE_ALGS


def _pagerank(adjacency: gb.Matrix, damping: float, max_iter: int, tol: float, directed: bool = True) -> np.ndarray:
    gb = _graphblas()
    n = adjacency.nrows
    if n == 0:
        return np.asarray([], dtype=np.float64)
    rows, columns, values = adjacency.to_coo(values=True)
    if (rows.size and int(rows.max()) >= n) or (columns.size and int(columns.max()) >= n):
        raise ValueError("GraphBLAS PageRank COO indices exceed the adjacency shape.")
    rows = np.asarray(rows, dtype=np.intp)
    _columns = np.asarray(columns, dtype=np.intp)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(
            "GraphBLAS PageRank weights must be finite and non-negative; correct the values or pass weights=None for unweighted PageRank."
        )
    out_degree = np.bincount(rows, weights=values, minlength=n)
    active = np.flatnonzero(out_degree)
    dangling = np.flatnonzero(out_degree == 0)
    dangling_mask = gb.Vector.from_coo(dangling, np.ones(len(dangling)), size=n, dtype=gb.dtypes.FP64)
    inverse = gb.Vector.from_coo(active, 1.0 / out_degree[active], size=n, dtype=gb.dtypes.FP64)
    ids = np.arange(n)
    rank = gb.Vector.from_coo(ids, np.full(n, 1.0 / n), size=n, dtype=gb.dtypes.FP64)
    uniform = gb.Vector.from_coo(ids, np.full(n, 1.0 / n), size=n, dtype=gb.dtypes.FP64)
    incoming = adjacency.T.new() if directed else adjacency
    weighted = gb.Vector(gb.dtypes.FP64, n)
    candidate = gb.Vector(gb.dtypes.FP64, n)
    delta_vec = gb.Vector(gb.dtypes.FP64, n)
    for _ in range(max_iter):
        dangling_mass = 0.0
        if len(dangling):
            dangling_sum = rank.ewise_mult(dangling_mask, gb.binary.times).reduce(gb.monoid.plus)
            dangling_mass = float(dangling_sum.value or 0.0)
        weighted.clear()
        weighted.update(rank * inverse)
        candidate.clear()
        candidate.update(incoming.mxv(weighted, op=gb.semiring.plus_times))
        candidate.update(damping * candidate)
        candidate.update(candidate + (1.0 - damping + damping * dangling_mass) * uniform)
        delta_vec.clear()
        delta_vec.update((candidate - rank).apply(gb.unary.abs))
        delta = delta_vec.reduce(gb.monoid.plus)
        rank.clear()
        rank.update(candidate)
        if float(delta.value or 0.0) <= tol:
            break
    if hasattr(rank, "to_dense"):  # hygiene-ok: dynamic-attr -- GraphBLAS vectors expose dense conversion.
        return np.asarray(rank.to_dense(fill_value=0.0), dtype=np.float64)
    indices, entries = rank.to_coo()
    result = np.zeros(n, dtype=np.float64)
    result[np.asarray(indices, dtype=np.intp)] = np.asarray(entries, dtype=np.float64)
    return result


def _triangle_counts(adjacency: gb.Matrix) -> np.ndarray:
    gb = _graphblas()
    masked_two_hops = gb.Matrix(gb.dtypes.FP64, adjacency.nrows, adjacency.ncols)
    masked_two_hops(mask=adjacency.S).update(adjacency.mxm(adjacency, op=gb.semiring.plus_times))
    edge_counts = adjacency.ewise_mult(masked_two_hops, op=gb.binary.times)
    per_node = edge_counts.reduce_rowwise(gb.monoid.plus)
    if hasattr(per_node, "to_dense"):  # hygiene-ok: dynamic-attr -- GraphBLAS vectors expose dense conversion.
        values = np.asarray(per_node.to_dense(fill_value=0.0), dtype=np.float64)
    else:
        indices, entries = per_node.to_coo()
        values = np.zeros(adjacency.nrows, dtype=np.float64)
        values[np.asarray(indices, dtype=np.intp)] = np.asarray(entries, dtype=np.float64)
    return np.rint(values / 2.0).astype(np.int64)


def compute_graphblas(
    self: Plottable,
    alg: str,
    out_col: Optional[str] = None,
    directed: Optional[bool] = None,
    damping: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-6,
    weights: Optional[Union[str, Sequence[float], np.ndarray, pd.Series]] = None,
    params: Optional[Mapping[str, object]] = None,
) -> Plottable:
    """Compute a GraphBLAS algorithm and adapt its result to a Graphistry graph.

    ``directed=None`` selects a default for the selected algorithm. Triangle
    counts and k-truss reject ``directed=True``.
    """
    if alg not in compute_algs:
        raise ValueError(f"Unsupported GraphBLAS algorithm {alg!r}.")
    if weights is not None and params is not None and "weights" in params:
        raise ValueError("GraphBLAS weights cannot be specified both at top level and in params.")
    if directed is None:
        directed = alg not in UNDIRECTED_DEFAULT_ALGORITHMS
    if alg in ALGORITHM_COLUMNS and alg not in {"pagerank", "triangles"}:
        if not isinstance(directed, bool):
            raise ValueError("GraphBLAS directed must be a bool; pass True or False.")
        if not isinstance(out_col, (str, type(None))) or out_col == "":
            raise ValueError("GraphBLAS out_col must be a non-empty string or None.")
        algorithm_params = dict(params or {})
        if "weights" in algorithm_params:
            weights = algorithm_params.pop("weights")
        result = run_graphblas_algorithm(
            self,
            alg,
            out_col=out_col,
            directed=directed,
            weights=weights,
            params=algorithm_params,
        )
        from graphistry.compute.engine_coercion import restore_engine

        return restore_engine(result, self._nodes, self._edges)
    if params is not None:
        supported_params = {"damping", "max_iter", "tol", "weights"}
        unsupported = set(params) - supported_params
        if unsupported:
            raise ValueError(
                f"unsupported GraphBLAS parameters: {sorted(unsupported)}; remove them or use damping, max_iter, tol, and weights for PageRank."
            )
        param_damping = params.get("damping", damping)
        if not isinstance(param_damping, (int, float)) or isinstance(param_damping, bool):
            raise ValueError("GraphBLAS PageRank damping must be a non-bool number; pass a value from 0 through 1.")
        damping = float(param_damping)
        param_max_iter = params.get("max_iter", max_iter)
        if not isinstance(param_max_iter, int) or isinstance(param_max_iter, bool):
            raise ValueError("GraphBLAS PageRank max_iter must be an integer; pass a positive iteration count.")
        max_iter = param_max_iter
        param_tol = params.get("tol", tol)
        if not isinstance(param_tol, (int, float)) or isinstance(param_tol, bool):
            raise ValueError("GraphBLAS PageRank tol must be a non-bool number; pass a positive finite tolerance.")
        tol = float(param_tol)
        param_weights = params.get("weights", weights)
        if param_weights is not None and not isinstance(param_weights, (str, list, tuple, np.ndarray, pd.Series)):
            raise ValueError(
                "GraphBLAS PageRank weights must be an edge-column name or one value per edge; pass weights=None for unweighted PageRank."
            )
        weights = param_weights
    if alg == "triangles" and (weights is not None or params):
        raise ValueError(
            "GraphBLAS triangles do not accept PageRank parameters or weights; remove those arguments, or call pagerank for weighted/damped computation."
        )
    if not isinstance(out_col, (str, type(None))) or out_col == "":
        raise ValueError("GraphBLAS out_col must be a non-empty string or None; choose a separate output column name.")
    if not isinstance(directed, bool):
        raise ValueError("GraphBLAS directed must be a bool; pass True or False.")
    if alg == "pagerank":
        if not isinstance(damping, (int, float)) or isinstance(damping, bool) or not 0 <= damping <= 1:
            raise ValueError("GraphBLAS PageRank damping must be between 0 and 1; pass a value in that range.")
        if not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter <= 0:
            raise ValueError("GraphBLAS PageRank max_iter must be a positive integer; increase it or use the default.")
        if not isinstance(tol, (int, float)) or isinstance(tol, bool) or not np.isfinite(tol) or tol <= 0:
            raise ValueError("GraphBLAS PageRank tol must be positive and finite; pass a finite value greater than zero.")
    if alg == "triangles" and directed:
        raise ValueError("GraphBLAS triangles require directed=False; pass directed=False for undirected triangle counts.")

    original_nodes, original_edges = self._nodes, self._edges
    if alg == "triangles":
        gb = _graphblas()
        data = prepare_dense_graph_input(self, False, {}, plugin_name="GraphBLAS")
        pairs = simple_undirected_pairs(data.pairs)
        pairs = pairs[pairs[:, 0] != pairs[:, 1]]
        pairs = np.concatenate((pairs, pairs[:, ::-1]), axis=0)
        adjacency = gb.Matrix.from_coo(
            pairs[:, 0],
            pairs[:, 1],
            np.ones(len(pairs)),
            nrows=len(data.row_vids),
            ncols=len(data.row_vids),
            dtype=gb.dtypes.FP64,
            dup_op=gb.binary.plus,
        )
    else:
        adjacency, data = _to_graphblas_with_data(
            self,
            directed,
            weights,
            validate_nonnegative_finite=alg == "pagerank",
            weight_context="GraphBLAS PageRank",
        )
    output = resolve_output_column(out_col, alg)
    guard_output_columns(data.graph, output, context=f"GraphBLAS {alg}")
    values = (
        _pagerank(adjacency, float(damping), max_iter, float(tol), directed=directed)
        if alg == "pagerank"
        else _triangle_counts(adjacency)
    )
    nodes = data.graph._nodes
    if nodes is None or data.graph._node is None:
        raise ValueError("GraphBLAS algorithms require a bound node table; call materialize_nodes() before computing.")
    result = data.graph.nodes(assign_columns(nodes, {output: values}), data.graph._node)
    from graphistry.compute.engine_coercion import restore_engine

    return restore_engine(result, original_nodes, original_edges)
