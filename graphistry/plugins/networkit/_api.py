"""Optional upstream NetworKit graph conversion and algorithms."""

from __future__ import annotations

from typing import TYPE_CHECKING, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from graphistry.utils._output_column import resolve_output_column
from graphistry.Engine import assign_columns
from graphistry.compute.typing import ArrowConvertibleSeries
from graphistry.Plottable import Plottable
from graphistry.plugins._cpu_graph_substrate import (
    guard_output_columns,
    prepare_dense_graph_input,
    _zip_equal,
)

from graphistry.plugins.networkit._algorithms import compute_networkit_values
from graphistry.plugins.networkit._validation import validate_networkit_options
from graphistry.plugins.networkit._spec import validate_spec_context

from graphistry.plugins.networkit._registry import (
    ALGORITHM_WEIGHT_MEANINGS,
    NETWORKIT_DISTANCE_ALGORITHMS,
    NETWORKIT_GROUP_SIZE_ALGORITHMS,
    NETWORKIT_REGISTRY,
    NETWORKIT_SIMPLE_ALGORITHMS,
    NETWORKIT_UNWEIGHTED_ALGORITHMS,
)
from graphistry.plugins.networkit._conversion import (
    _networkit,
    _networkit_graph,
    to_networkit,
)

if TYPE_CHECKING:
    from graphistry.compute.typing import SeriesT
    GraphSeries = Union[SeriesT, ArrowConvertibleSeries]

from graphistry.plugins.networkit._options import (
    _option_float,
)

def compute_networkit(
    self: Plottable,
    alg: str,
    out_col: Optional[str] = None,
    directed: Optional[bool] = None,
    weights: Optional[Union[str, Sequence[float], np.ndarray, "GraphSeries"]] = None,
    damping: float = 0.85,
    tol: float = 1e-9,
    max_iter: Optional[int] = None,
    k: Optional[int] = None,
    normalized: bool = False,
    params: Optional[Mapping[str, Union[str, int, float, bool, Sequence[object], np.ndarray, pd.Series, ArrowConvertibleSeries]]] = None,
) -> Plottable:
    """Compute NetworKit algorithms.

    Weighted betweenness keeps parallel edges as separate paths to match igraph.
    NetworKit's multiedge support is inconsistent; parity is pinned on upstream 11.3.
    """
    directed = validate_networkit_options(
        alg, out_col, directed, weights, damping, tol, max_iter, k, normalized, params
    )
    if params is not None:
        # validate_networkit_options checks these params but returns only `directed`
        param_weights = params.get("weights", weights)
        if param_weights is None or isinstance(param_weights, (str, list, tuple, np.ndarray, pd.Series, ArrowConvertibleSeries)):
            weights = param_weights
        if alg in {"pagerank", "eigenvector_centrality"}:
            tol = _option_float(params, "tol", tol)
        if alg == "pagerank":
            damping = _option_float(params, "damping", damping)
            param_max_iter = params.get("max_iter", max_iter)
            max_iter = param_max_iter if isinstance(param_max_iter, int) else None
        if alg == "betweenness":
            sample_count = params.get("k", params.get("nSamples", k))
            if sample_count is None or (
                isinstance(sample_count, int) and not isinstance(sample_count, bool)
            ):
                k = sample_count
            normalized_option = params.get("normalized", normalized)
            if isinstance(normalized_option, bool):
                normalized = normalized_option
        elif alg in {"degree_centrality", "laplacian_centrality", "closeness", "harmonic_closeness"}:
            normalized_option = params.get("normalized", normalized)
            if isinstance(normalized_option, bool):
                normalized = normalized_option
    if k is not None and alg in NETWORKIT_GROUP_SIZE_ALGORITHMS:
        params = {"k": k, **(params or {})}

    original_nodes, original_edges = self._nodes, self._edges
    prepared = prepare_dense_graph_input(
        self,
        False,
        {} if alg in NETWORKIT_UNWEIGHTED_ALGORITHMS else {"weights": weights},
        plugin_name="NetworKit",
    )
    output = resolve_output_column(out_col, alg)
    guard_output_columns(
        prepared.graph,
        output,
        context="PageRank" if alg == "pagerank" else f"NetworKit {alg}",
    )
    if prepared.row_vids.size == 0:
        if alg in {"spanning_edge_centrality", "approx_spanning_edge_centrality"}:
            edges = prepared.graph._edges
            if edges is None:
                raise ValueError("NetworKit algorithms require a bound edge table.")
            result = prepared.graph.edges(
                assign_columns(edges, {output: np.empty(0, dtype=np.float64)}),
                prepared.graph._source,
                prepared.graph._destination,
                edge=prepared.graph._edge,
            )
            from graphistry.compute.engine_coercion import restore_engine
            return restore_engine(result, original_nodes, original_edges)
        nodes = prepared.graph._nodes
        if nodes is None or prepared.graph._node is None:
            raise ValueError("NetworKit algorithms require a bound node table; call materialize_nodes() before computing.")
        dtype = (
            np.float64
            if NETWORKIT_REGISTRY[alg].value_type == "float64"
            else np.int64
        )
        result = prepared.graph.nodes(
            assign_columns(nodes, {output: np.empty(0, dtype=dtype)}), prepared.graph._node
        )
        from graphistry.compute.engine_coercion import restore_engine
        return restore_engine(result, original_nodes, original_edges)

    nk = _networkit()
    graph, data = _networkit_graph(
        self,
        directed,
        weights,
        simple=alg in NETWORKIT_SIMPLE_ALGORITHMS,
        pagerank=alg == "pagerank",
        unit_distances=weights is None and alg in NETWORKIT_DISTANCE_ALGORITHMS,
        aggregate_parallel_edges=not (
            weights is not None and ALGORITHM_WEIGHT_MEANINGS[alg] == "distance"
        ),
        prepared_data=prepared,
    )
    validate_spec_context(alg, params, graph.numberOfNodes(), top_level_k=k)
    if alg in {"spanning_edge_centrality", "approx_spanning_edge_centrality"}:
        graph.indexEdges()
        tolerance_option = "tol" if alg == "spanning_edge_centrality" else "eps"
        tolerance = _option_float(params or {}, tolerance_option, 0.1)
        if alg == "spanning_edge_centrality":
            algorithm = nk.centrality.SpanningEdgeCentrality(graph, tol=tolerance)
            algorithm.runApproximation()
        else:
            algorithm = nk.centrality.ApproxSpanningEdge(graph, eps=tolerance).run()
        edge_scores = algorithm.scores()
        edge_values = []
        for source, target in data.pairs:
            source_id, target_id = int(source), int(target)
            if source_id == target_id:
                edge_values.append(0.0)
            else:
                edge_values.append(float(edge_scores[graph.edgeId(source_id, target_id)]))
        edges = data.graph._edges
        if edges is None:
            raise ValueError("NetworKit algorithms require a bound edge table.")
        if len(edge_values) != len(edges):
            raise ValueError(f"NetworKit {alg} returned mismatched edge scores.")
        result = data.graph.edges(
            assign_columns(edges, {output: edge_values}),
            data.graph._source,
            data.graph._destination,
            edge=data.graph._edge,
        )
        from graphistry.compute.engine_coercion import restore_engine
        return restore_engine(result, original_nodes, original_edges)
    values = compute_networkit_values(
        alg, graph, data, params, directed, damping, tol, max_iter, k, normalized
    )
    if values is None:
        raise ValueError(f"NetworKit has no execution handler for {alg}.")
    if alg == "degree_centrality":
        values = [float(value) for value in values]  # type: ignore[arg-type]
    values = [score for _vid, score in _zip_equal(data.row_vids, values, context="NetworKit node scores")]

    nodes = data.graph._nodes
    if nodes is None or data.graph._node is None:
        raise ValueError("NetworKit algorithms require a bound node table; call materialize_nodes() before computing.")
    result = data.graph.nodes(assign_columns(nodes, {output: list(values)}), data.graph._node)
    from graphistry.compute.engine_coercion import restore_engine
    return restore_engine(result, original_nodes, original_edges)
