"""Optional upstream NetworKit graph conversion and algorithms."""

from __future__ import annotations

import types
from typing import TYPE_CHECKING, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from graphistry._output_column import resolve_output_column
from graphistry.Engine import assign_columns
from graphistry.Plottable import Plottable
from graphistry.plugins._cpu_graph_substrate import (
    DenseGraphInput,
    edge_multiplicity,
    guard_pagerank_output_column,
    prepare_dense_graph_input,
    simple_undirected_pairs,
)

if TYPE_CHECKING:
    from networkit import Graph  # type: ignore[import-not-found]

compute_algs = ("pagerank", "betweenness", "louvain", "triangles")
ALGORITHM_WEIGHT_MEANINGS = {
    "pagerank": "strength",
    "betweenness": "distance",
    "louvain": "strength",
    "triangles": None,
}


def _networkit() -> types.ModuleType:
    try:
        import networkit as nk
    except ImportError as exc:
        raise ImportError("NetworKit operations require the upstream networkit package") from exc
    return nk


def _networkit_graph(
    self: Plottable,
    directed: bool,
    weights: Optional[Union[str, Sequence[float], np.ndarray, pd.Series]],
    *,
    simple: bool = False,
    pagerank: bool = False,
    unweighted_betweenness: bool = False,
    aggregate_parallel_edges: bool = True,
    prepared_data: Optional[DenseGraphInput] = None,
) -> Tuple["Graph", DenseGraphInput]:
    nk = _networkit()
    params = {} if simple else {"weights": weights}
    data = prepared_data or prepare_dense_graph_input(self, False, params, plugin_name="NetworKit")
    pairs = data.pairs
    edge_weights = data.weight_values
    if simple:
        pairs = simple_undirected_pairs(pairs)
        pairs = pairs[pairs[:, 0] != pairs[:, 1]]
        edge_weights = None
    elif not directed:
        pairs = np.column_stack((np.minimum(pairs[:, 0], pairs[:, 1]), np.maximum(pairs[:, 0], pairs[:, 1])))

    if edge_weights is None:
        if not unweighted_betweenness:
            unique_pairs, multiplicity = edge_multiplicity(pairs)
            pairs = unique_pairs
            if multiplicity.size and bool((multiplicity != 1).any()):
                edge_weights = multiplicity.astype(np.float64)
    else:
        values = np.asarray(edge_weights, dtype=np.float64)
        if values.shape != (len(pairs),) or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("NetworKit edge weights must be finite, non-negative, and match the edge rows")
        if not aggregate_parallel_edges:
            edge_weights = values
        else:
            unique_pairs, inverse = np.unique(pairs, axis=0, return_inverse=True)
            summed = np.zeros(len(unique_pairs), dtype=np.float64)
            np.add.at(summed, inverse, values)
            pairs, edge_weights = unique_pairs, summed

    if pagerank:
        if not directed:
            pairs = np.concatenate((pairs, pairs[:, ::-1]), axis=0)
            if edge_weights is not None:
                edge_weights = np.concatenate((edge_weights, edge_weights))
        if edge_weights is not None:
            positive = edge_weights > 0
            pairs, edge_weights = pairs[positive], edge_weights[positive]
        # NetworKit loses PageRank mass on isolates in undirected mode, so build a symmetric directed graph.
        directed = True

    graph = nk.Graph(len(data.row_vids), weighted=edge_weights is not None, directed=directed)
    sources = np.ascontiguousarray(pairs[:, 0], dtype=np.int64)
    targets = np.ascontiguousarray(pairs[:, 1], dtype=np.int64)
    if edge_weights is None:
        graph.addEdges((sources, targets))
    else:
        graph.addEdges((np.ascontiguousarray(edge_weights, dtype=np.float64), (sources, targets)))
    return graph, data


def to_networkit(
    self: Plottable,
    directed: bool = True,
    weights: Optional[Union[str, Sequence[float], np.ndarray, pd.Series]] = None,
) -> Graph:
    """Build a NetworKit graph with dense IDs; weighted betweenness keeps parallel edges."""
    if not isinstance(directed, bool):
        raise ValueError("directed must be a bool")
    graph, _data = _networkit_graph(self, directed, weights)
    return graph


def compute_networkit(
    self: Plottable,
    alg: str,
    out_col: Optional[str] = None,
    directed: Optional[bool] = None,
    weights: Optional[Union[str, Sequence[float], np.ndarray, pd.Series]] = None,
    damping: float = 0.85,
    tol: float = 1e-9,
    max_iter: Optional[int] = None,
    k: Optional[int] = None,
    normalized: bool = False,
    params: Optional[Mapping[str, Union[str, int, float, bool, Sequence[float], np.ndarray, pd.Series]]] = None,
) -> Plottable:
    """Compute NetworKit algorithms.

    Weighted betweenness keeps parallel edges as separate paths to match igraph.
    NetworKit's multiedge support is inconsistent; parity is pinned on upstream 11.3.
    """
    if alg not in compute_algs:
        raise ValueError("NetworKit supports pagerank, betweenness, louvain, and triangles")
    if directed is None:
        directed = alg not in {"louvain", "triangles"}
    if params is not None:
        supported = {
            "pagerank": {"weights", "damping", "tol", "max_iter"},
            "betweenness": {"weights", "k", "nSamples", "normalized"},
            "louvain": {"weights"},
            "triangles": set(),
        }[alg]
        unsupported = set(params) - supported
        if unsupported:
            raise ValueError(f"unsupported NetworKit parameters: {sorted(unsupported)}")
        param_weights = params.get("weights", weights)
        if param_weights is not None and not isinstance(param_weights, (str, list, tuple, np.ndarray, pd.Series)):
            raise ValueError("weights must be a column name or sequence")
        weights = param_weights
        if alg == "pagerank":
            param_damping = params.get("damping", damping)
            param_tol = params.get("tol", tol)
            param_max_iter = params.get("max_iter", max_iter)
            if not isinstance(param_damping, (int, float)) or isinstance(param_damping, bool):
                raise ValueError("damping must be a real number")
            if not isinstance(param_tol, (int, float)) or isinstance(param_tol, bool):
                raise ValueError("tol must be a real number")
            if param_max_iter is not None and (
                not isinstance(param_max_iter, int) or isinstance(param_max_iter, bool)
            ):
                raise ValueError("max_iter must be an integer")
            damping, tol, max_iter = float(param_damping), float(param_tol), param_max_iter
        if alg == "betweenness":
            if "k" in params and "nSamples" in params:
                raise ValueError("specify only one of k or nSamples")
            param_k = params.get("k", params.get("nSamples", k))
            param_normalized = params.get("normalized", normalized)
            if param_k is not None and (not isinstance(param_k, int) or isinstance(param_k, bool)):
                raise ValueError("k must be an integer")
            if not isinstance(param_normalized, bool):
                raise ValueError("normalized must be a bool")
            k, normalized = param_k, param_normalized
    if not isinstance(out_col, (str, type(None))) or out_col == "":
        raise ValueError("out_col must be a non-empty string or None")
    if not isinstance(directed, bool):
        raise ValueError("directed must be a bool")
    if alg == "pagerank":
        if not isinstance(damping, (int, float)) or isinstance(damping, bool) or not 0 <= damping <= 1:
            raise ValueError("damping must be between 0 and 1")
        if not isinstance(tol, (int, float)) or isinstance(tol, bool) or not np.isfinite(tol) or tol <= 0:
            raise ValueError("tol must be positive and finite")
        if max_iter is not None and (not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter <= 0):
            raise ValueError("max_iter must be a positive integer")
    if alg == "betweenness":
        if k is not None and (not isinstance(k, int) or isinstance(k, bool) or k <= 0):
            raise ValueError("k must be a positive integer")
        if not isinstance(normalized, bool):
            raise ValueError("normalized must be a bool")
    if alg == "triangles" and (directed or weights is not None):
        raise ValueError("NetworKit triangle counts require directed=False and no weights")
    if alg == "louvain" and directed:
        raise ValueError("NetworKit Louvain requires directed=False")

    original_nodes, original_edges = self._nodes, self._edges
    prepared = prepare_dense_graph_input(
        self,
        False,
        {} if alg == "triangles" else {"weights": weights},
        plugin_name="NetworKit",
    )
    output = resolve_output_column(out_col, alg)
    if alg == "pagerank":
        guard_pagerank_output_column(prepared.graph, output)
    if prepared.row_vids.size == 0:
        nodes = prepared.graph._nodes
        if nodes is None or prepared.graph._node is None:
            raise ValueError("NetworKit algorithms require a bound node table")
        dtype = np.float64 if alg in {"pagerank", "betweenness"} else np.int64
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
        simple=alg == "triangles",
        pagerank=alg == "pagerank",
        unweighted_betweenness=alg == "betweenness" and weights is None,
        aggregate_parallel_edges=not (
            weights is not None and ALGORITHM_WEIGHT_MEANINGS[alg] == "distance"
        ),
        prepared_data=prepared,
    )
    if alg == "pagerank":
        pagerank = nk.centrality.PageRank(graph, damp=float(damping), tol=float(tol))
        if max_iter is not None:
            pagerank.maxIterations = max_iter
        values = pagerank.run().scores()
    elif alg == "betweenness":
        if k is None:
            algorithm = nk.centrality.Betweenness(graph, normalized=normalized)
        else:
            algorithm = nk.centrality.EstimateBetweenness(graph, nSamples=k, normalized=normalized)
        values = algorithm.run().scores()
        if not directed and not normalized:
            values = [value * 0.5 for value in values]
    elif alg == "louvain":
        values = nk.community.PLM(graph).run().getPartition().getVector()
    else:
        clustering = nk.centrality.LocalClusteringCoefficient(graph).run().scores()
        values = [
            int(round(float(clustering[vid]) * graph.degree(vid) * (graph.degree(vid) - 1) / 2.0))
            for vid in range(graph.numberOfNodes())
        ]

    nodes = data.graph._nodes
    if nodes is None or data.graph._node is None:
        raise ValueError("NetworKit algorithms require a bound node table")
    result = data.graph.nodes(assign_columns(nodes, {output: list(values)}), data.graph._node)
    from graphistry.compute.engine_coercion import restore_engine
    return restore_engine(result, original_nodes, original_edges)
