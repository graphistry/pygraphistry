"""Dense graph conversion for the optional NetworKit adapter."""

from __future__ import annotations

import types
from collections.abc import Hashable
from typing import TYPE_CHECKING, Optional, Sequence, Tuple, Union

import numpy as np

from graphistry.Plottable import Plottable
from graphistry.compute.typing import ArrowConvertibleSeries
from graphistry.plugins._cpu_graph_substrate import (
    DenseGraphInput,
    edge_multiplicity,
    prepare_dense_graph_input,
    simple_undirected_pairs,
    validate_nonnegative_finite_weights,
)

if TYPE_CHECKING:
    from networkit import Graph  # type: ignore[import-not-found]
    from graphistry.compute.typing import SeriesT
    GraphSeries = Union[SeriesT, ArrowConvertibleSeries]


def _networkit() -> types.ModuleType:
    try:
        import networkit as nk
    except ImportError as exc:
        raise ImportError("NetworKit operations require the upstream networkit package; install networkit or choose SciPy, GraphBLAS, or igraph for PageRank.") from exc
    return nk


def _networkit_graph(
    self: Plottable,
    directed: bool,
    weights: Optional[Union[str, Sequence[float], np.ndarray, "GraphSeries"]],
    *,
    simple: bool = False,
    pagerank: bool = False,
    unit_distances: bool = False,
    aggregate_parallel_edges: bool = True,
    prepared_data: Optional[DenseGraphInput] = None,
) -> Tuple["Graph", DenseGraphInput]:
    nk = _networkit()
    params = {} if simple else {"weights": weights}
    data = prepared_data or prepare_dense_graph_input(self, False, params, plugin_name="NetworKit")
    pairs = data.pairs
    edge_weights = data.weight_values
    if simple:
        pairs = np.unique(pairs, axis=0) if directed else simple_undirected_pairs(pairs)
        pairs = pairs[pairs[:, 0] != pairs[:, 1]]
        edge_weights = None
    elif not directed:
        pairs = np.column_stack((np.minimum(pairs[:, 0], pairs[:, 1]), np.maximum(pairs[:, 0], pairs[:, 1])))

    if edge_weights is None:
        # A multiplicity weight would be read as a longer edge by distance algorithms.
        if not unit_distances:
            unique_pairs, multiplicity = edge_multiplicity(pairs)
            pairs = unique_pairs
            if multiplicity.size and bool((multiplicity != 1).any()):
                edge_weights = multiplicity.astype(np.float64)
    else:
        values = np.asarray(edge_weights, dtype=np.float64)
        if values.shape != (len(pairs),):
            raise ValueError("NetworKit edge weights must be finite, non-negative, and match the edge rows; correct them or pass weights=None for unweighted computation.")
        validate_nonnegative_finite_weights(values, context="NetworKit edge")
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


def _networkit_node_lookup_key(value: Hashable) -> Optional[tuple[Hashable, ...]]:
    if isinstance(value, (bool, np.bool_)):
        return ("bool", bool(value))
    if isinstance(value, (int, np.integer)):
        return ("int", int(value))
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return ("float", "nan" if np.isnan(number) else number)
    if isinstance(value, str):
        return ("str", str(value))
    return (type(value), value)


def resolve_networkit_node_ids(
    data: DenseGraphInput,
    public_node_ids: Union[Sequence[object], np.ndarray],
    *,
    context: str,
) -> list[int]:
    """Map public Graphistry IDs to dense NetworKit IDs for node parameters."""
    node_lookup: dict[tuple[object, ...], Optional[int]] = {}
    for dense_id, public_id in enumerate(data.node_ids.tolist()):
        key = _networkit_node_lookup_key(public_id) if isinstance(public_id, Hashable) else None
        if key is None:
            continue
        node_lookup[key] = dense_id if key not in node_lookup else None

    dense_ids: list[int] = []
    for public_id in public_node_ids:
        key = _networkit_node_lookup_key(public_id) if isinstance(public_id, Hashable) else None
        matched_dense_id = None if key is None else node_lookup.get(key)
        if matched_dense_id is None:
            parameter = "source" if context in {"bfs", "reverse_bfs", "dijkstra"} else "node ID"
            raise ValueError(
                f"NetworKit {context} {parameter} {public_id!r} is not in the graph; "
                "pass a bound public node ID."
            )
        dense_ids.append(matched_dense_id)
    if len(set(dense_ids)) != len(dense_ids):
        raise ValueError(f"NetworKit {context} node IDs must not contain duplicates.")
    return dense_ids


def to_networkit(
    self: Plottable,
    directed: bool = True,
    weights: Optional[Union[str, Sequence[float], np.ndarray, "GraphSeries"]] = None,
) -> Graph:
    """Build a NetworKit graph with dense IDs; weighted betweenness keeps parallel edges."""
    if not isinstance(directed, bool):
        raise ValueError("NetworKit directed must be a bool; pass True or False.")
    graph, _data = _networkit_graph(self, directed, weights)
    return graph
