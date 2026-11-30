"""Optional upstream NetworKit graph conversion and algorithms."""

from __future__ import annotations

import types
from typing import TYPE_CHECKING, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from graphistry.Engine import assign_columns
from graphistry.Plottable import Plottable
from graphistry.plugins._cpu_graph_substrate import (
    DenseGraphInput,
    edge_multiplicity,
    prepare_dense_graph_input,
    simple_undirected_pairs,
)

if TYPE_CHECKING:
    from networkit import Graph  # type: ignore[import-not-found]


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
) -> Tuple["Graph", DenseGraphInput]:
    nk = _networkit()
    params = {} if simple else {"weights": weights}
    data = prepare_dense_graph_input(self, False, params, plugin_name="NetworKit")
    pairs = data.pairs
    edge_weights = data.weight_values
    if simple:
        pairs = simple_undirected_pairs(pairs)
        pairs = pairs[pairs[:, 0] != pairs[:, 1]]
        edge_weights = None
    elif not directed:
        pairs = np.column_stack((np.minimum(pairs[:, 0], pairs[:, 1]), np.maximum(pairs[:, 0], pairs[:, 1])))

    if edge_weights is None:
        unique_pairs, multiplicity = edge_multiplicity(pairs)
        pairs = unique_pairs
        if multiplicity.size and bool((multiplicity != 1).any()):
            edge_weights = multiplicity.astype(np.float64)
    else:
        values = np.asarray(edge_weights, dtype=np.float64)
        if values.shape != (len(pairs),) or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("NetworKit edge weights must be finite, non-negative, and match the edge rows")
        unique_pairs, inverse = np.unique(pairs, axis=0, return_inverse=True)
        summed = np.zeros(len(unique_pairs), dtype=np.float64)
        np.add.at(summed, inverse, values)
        pairs, edge_weights = unique_pairs, summed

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
    """Build a NetworKit graph with dense node IDs and aggregated parallel edges."""
    if not isinstance(directed, bool):
        raise ValueError("directed must be a bool")
    graph, _data = _networkit_graph(self, directed, weights)
    return graph


def compute_networkit(
    self: Plottable,
    alg: str,
    out_col: Optional[str] = None,
    directed: bool = True,
    weights: Optional[Union[str, Sequence[float], np.ndarray, pd.Series]] = None,
    params: Optional[Mapping[str, Union[str, Sequence[float], np.ndarray, pd.Series]]] = None,
) -> Plottable:
    """Compute NetworKit PageRank, betweenness, Louvain, or per-node triangles."""
    if alg not in {"pagerank", "betweenness", "louvain", "triangles"}:
        raise ValueError("NetworKit supports pagerank, betweenness, louvain, and triangles")
    if params is not None:
        unsupported = set(params) - {"weights"}
        if unsupported:
            raise ValueError(f"unsupported NetworKit parameters: {sorted(unsupported)}")
        param_weights = params.get("weights", weights)
        if param_weights is not None and not isinstance(param_weights, (str, list, np.ndarray, pd.Series)):
            raise ValueError("weights must be a column name or sequence")
        weights = param_weights
    if not isinstance(out_col, (str, type(None))) or out_col == "":
        raise ValueError("out_col must be a non-empty string or None")
    if not isinstance(directed, bool):
        raise ValueError("directed must be a bool")
    if alg == "triangles" and (directed or weights is not None):
        raise ValueError("NetworKit triangle counts require directed=False and no weights")

    nk = _networkit()
    original_nodes, original_edges = self._nodes, self._edges
    graph, data = _networkit_graph(self, directed, weights, simple=alg == "triangles")
    if alg == "pagerank":
        values = nk.centrality.PageRank(graph).run().scores()
    elif alg == "betweenness":
        values = nk.centrality.Betweenness(graph).run().scores()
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
    output = out_col or alg
    result = data.graph.nodes(assign_columns(nodes, {output: list(values)}), data.graph._node)
    from graphistry.compute.engine_coercion import restore_engine
    return restore_engine(result, original_nodes, original_edges)
