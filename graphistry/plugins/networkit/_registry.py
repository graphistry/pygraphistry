"""NetworKit procedure metadata shared by the adapter and generic GFQL calls."""

from __future__ import annotations

from typing import Dict, Literal, NamedTuple, Optional


class NetworkitAlgorithm(NamedTuple):
    """GFQL result and edge-weight contract for one NetworKit algorithm."""

    row_kind: Literal["node", "edge", "graph_only", "node_or_graph"]
    value_type: Literal["int64", "float64"]
    weight_meaning: Optional[str]


NETWORKIT_REGISTRY: Dict[str, NetworkitAlgorithm] = {
    "pagerank": NetworkitAlgorithm("node", "float64", "strength"),
    "betweenness": NetworkitAlgorithm("node", "float64", "distance"),
    "estimate_betweenness": NetworkitAlgorithm("node", "float64", None),
    "louvain": NetworkitAlgorithm("node", "int64", "strength"),
    "triangles": NetworkitAlgorithm("node", "int64", None),
    "connected_components": NetworkitAlgorithm("node", "int64", None),
    "degree_centrality": NetworkitAlgorithm("node", "float64", None),
    "core_number": NetworkitAlgorithm("node", "int64", None),
    "closeness": NetworkitAlgorithm("node", "float64", None),
    "harmonic_closeness": NetworkitAlgorithm("node", "float64", None),
    "bfs": NetworkitAlgorithm("node", "float64", None),
    "weakly_connected_components": NetworkitAlgorithm("node", "int64", None),
    "strongly_connected_components": NetworkitAlgorithm("node", "int64", None),
    "eigenvector_centrality": NetworkitAlgorithm("node", "float64", None),
    "katz_centrality": NetworkitAlgorithm("node", "float64", None),
    "parallel_leiden": NetworkitAlgorithm("node", "int64", "strength"),
    "label_propagation": NetworkitAlgorithm("node", "int64", None),
    "parallel_connected_components": NetworkitAlgorithm("node", "int64", None),
    "local_clustering_coefficient": NetworkitAlgorithm("node", "float64", None),
    "dijkstra": NetworkitAlgorithm("node", "float64", "distance"),
    "topological_sort": NetworkitAlgorithm("node", "int64", None),
    "sfigality": NetworkitAlgorithm("node", "float64", None),
    "laplacian_centrality": NetworkitAlgorithm("node", "float64", None),
    "local_square_clustering_coefficient": NetworkitAlgorithm("node", "float64", None),
    "approx_closeness": NetworkitAlgorithm("node", "float64", None),
    "approx_electrical_closeness": NetworkitAlgorithm("node", "float64", None),
    "approx_betweenness": NetworkitAlgorithm("node", "float64", None),
    "kadabra_betweenness": NetworkitAlgorithm("node", "float64", None),
    "local_partition_coverage": NetworkitAlgorithm("node", "float64", None),
    "permanence_centrality": NetworkitAlgorithm("node", "float64", None),
    "approx_group_betweenness": NetworkitAlgorithm("node", "int64", None),
    "group_degree": NetworkitAlgorithm("node", "int64", None),
    "group_harmonic_closeness": NetworkitAlgorithm("node", "int64", None),
    "group_closeness": NetworkitAlgorithm("node", "int64", None),
    "group_closeness_grow_shrink": NetworkitAlgorithm("node", "int64", None),
    "group_closeness_local_swaps": NetworkitAlgorithm("node", "int64", None),
    "group_closeness_local_search": NetworkitAlgorithm("node", "int64", None),
    "top_closeness": NetworkitAlgorithm("node", "int64", None),
    "top_harmonic_closeness": NetworkitAlgorithm("node", "int64", None),
    "reverse_bfs": NetworkitAlgorithm("node", "float64", None),
    "reachable_nodes": NetworkitAlgorithm("node", "int64", None),
    "reachable_nodes_lower_bound": NetworkitAlgorithm("node", "int64", None),
    "reachable_nodes_upper_bound": NetworkitAlgorithm("node", "int64", None),
    "independent_set": NetworkitAlgorithm("node", "int64", None),
    "k_path_centrality": NetworkitAlgorithm("node", "float64", None),
    "spectral_partitioner": NetworkitAlgorithm("node", "int64", None),
}
compute_algs = tuple(NETWORKIT_REGISTRY)
ALGORITHM_WEIGHT_MEANINGS = {
    algorithm: definition.weight_meaning
    for algorithm, definition in NETWORKIT_REGISTRY.items()
}
