"""Optional GraphBLAS sparse graph conversion and algorithms."""

from __future__ import annotations

from functools import wraps
from inspect import signature
from typing import TYPE_CHECKING, Callable, Mapping, Optional, Sequence, Tuple, Type, Union
from typing_extensions import ParamSpec

import numpy as np
import pandas as pd

from graphistry.utils._output_column import resolve_output_column
from graphistry.Engine import assign_columns
from graphistry.Plottable import Plottable
from graphistry.util import setup_logger
from graphistry.plugins._cpu_graph_substrate import (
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
    to_graphblas as to_graphblas,
)
from graphistry.plugins.graphblas._registry import (
    COMPUTE_ALGS,
    GRAPHBLAS_ALGORITHM_SPECS,
)
from graphistry.plugins.graphblas._validation import validate_graphblas_call_spec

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


logger = setup_logger(__name__)
_Arguments = ParamSpec("_Arguments")

def _unchecked_errors() -> Tuple[Type[Exception], ...]:
    """What the library raises for an input the parameter checks did not anticipate."""
    errors = (TypeError, KeyError, IndexError, ZeroDivisionError)
    try:
        from graphblas_algorithms.algorithms.exceptions import GraphBlasAlgorithmException  # type: ignore[import-not-found]
    except ImportError:
        return errors
    return (*errors, GraphBlasAlgorithmException)


def _report_unchecked_errors(run: Callable[_Arguments, Plottable]) -> Callable[_Arguments, Plottable]:
    """Raise ValueError, and log the traceback, when an algorithm fails in a way the parameter checks should have caught."""

    parameters = signature(run)

    @wraps(run)
    def checked(*args: _Arguments.args, **kwargs: _Arguments.kwargs) -> Plottable:
        parameters.bind(*args, **kwargs)  # a call that does not fit the signature is the caller's TypeError
        try:
            return run(*args, **kwargs)
        except _unchecked_errors() as exc:
            alg = kwargs.get("alg", args[1] if len(args) > 1 else None)
            logger.warning("GraphBLAS %s raised an error its parameter checks do not cover", alg, exc_info=True)
            raise ValueError(f"GraphBLAS {alg} cannot run with these parameters on this graph: {type(exc).__name__}: {exc}") from exc

    return checked


@_report_unchecked_errors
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

    PageRank tolerance is backend-dependent. Graphistry's portable
    ``pagerank`` stops on the absolute global-L1 residual ``tol``. The
    ``personalized_pagerank`` delegate uses ``graphblas-algorithms``, which
    stops when its global-L1 residual is below ``N * tol``.
    """
    if alg not in compute_algs:
        raise ValueError(f"Unsupported GraphBLAS algorithm {alg!r}.")
    (
        algorithm_route,
        directed,
        weights,
        algorithm_params,
        damping,
        max_iter,
        tol,
    ) = validate_graphblas_call_spec(
        GRAPHBLAS_ALGORITHM_SPECS[alg],
        params=params,
        directed=directed,
        out_col=out_col,
        weights=weights,
        damping=damping,
        max_iter=max_iter,
        tol=tol,
    )
    if algorithm_route:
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
