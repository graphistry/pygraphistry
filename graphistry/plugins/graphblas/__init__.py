"""Optional GraphBLAS sparse graph conversion and algorithms."""

from __future__ import annotations

from contextlib import nullcontext
import logging
from typing import TYPE_CHECKING, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from graphistry.utils._output_column import resolve_output_column
from graphistry.Engine import assign_columns
from graphistry.otel import otel_enabled, otel_span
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
logger = setup_logger(__name__)


def _pagerank(adjacency: gb.Matrix, damping: float, max_iter: int, tol: float, directed: bool = True) -> np.ndarray:
    gb = _graphblas()
    n = adjacency.nrows
    if n == 0:
        return np.asarray([], dtype=np.float64)
    if adjacency.nvals:
        low = adjacency.reduce_scalar(gb.monoid.min).value
        total = adjacency.reduce_scalar(gb.monoid.plus).value
        # a finite sum proves every weight finite; only a non-finite sum needs the entries themselves
        if low < 0 or (not np.isfinite(total) and not np.isfinite(adjacency.to_coo(values=True)[2]).all()):
            raise ValueError(
                "GraphBLAS PageRank weights must be finite and non-negative; correct the values or pass weights=None for unweighted PageRank."
            )
    out_degree = adjacency.reduce_rowwise(gb.monoid.plus).new()
    active = out_degree.dup(mask=out_degree.V)  # a node whose weights sum to zero is dangling too
    dangling_mask = gb.Vector(gb.dtypes.FP64, n)
    dangling_mask(~active.S).update(1.0)
    inverse = active.apply(gb.unary.minv).new()
    ids = np.arange(n)
    rank = gb.Vector.from_coo(ids, np.full(n, 1.0 / n), size=n, dtype=gb.dtypes.FP64)
    uniform = gb.Vector.from_coo(ids, np.full(n, 1.0 / n), size=n, dtype=gb.dtypes.FP64)
    incoming = adjacency.T.new() if directed else adjacency
    weighted = gb.Vector(gb.dtypes.FP64, n)
    candidate = gb.Vector(gb.dtypes.FP64, n)
    delta_vec = gb.Vector(gb.dtypes.FP64, n)
    for _ in range(max_iter):
        dangling_mass = 0.0
        if dangling_mask.nvals:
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
        with (
            otel_span(
                "graphistry.plugins.graphblas.to_graphblas",
                attrs={
                    "graphistry.plugin": "GraphBLAS",
                    "graphistry.directed": False,
                    "graphistry.weighted": False,
                    "graphistry.matrix_build_path": "coo_2e",
                    "graphistry.pairs_materialized": True,
                },
            )
            if otel_enabled()
            else nullcontext(None)
        ):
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
            if data._trace_step is not None:
                data._trace_step["matrix_build_path"] = "coo_2e"
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug("GraphBLAS to_graphblas (triangles): matrix_build_path=coo_2e pairs_materialized=True")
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
