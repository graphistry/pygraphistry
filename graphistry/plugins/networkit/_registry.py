"""NetworKit procedure metadata shared by the adapter and generic GFQL calls."""

from __future__ import annotations

from typing import Literal, NamedTuple, Optional

from graphistry.plugins.networkit._spec import NETWORKIT_ALGORITHM_SPECS


class NetworkitAlgorithm(NamedTuple):
    """GFQL result and edge-weight contract for one NetworKit algorithm."""

    row_kind: Literal["node", "edge", "graph_only", "node_or_graph"]
    value_type: Literal["int64", "float64"]
    weight_meaning: Optional[str]


def _row_kind(value: str) -> Literal["node", "edge", "graph_only", "node_or_graph"]:
    if value in ("node", "edge", "graph_only", "node_or_graph"):
        return value  # type: ignore[return-value]
    raise ValueError(f"Unsupported NetworKit row kind: {value}")


def _value_type(value: str) -> Literal["int64", "float64"]:
    if value in ("int64", "float64"):
        return value  # type: ignore[return-value]
    raise ValueError(f"Unsupported NetworKit output type: {value}")


NETWORKIT_REGISTRY = {
    name: NetworkitAlgorithm(
        _row_kind(spec.row_kind),
        _value_type(spec.output_types[0]),
        spec.weight_meaning,
    )
    for name, spec in NETWORKIT_ALGORITHM_SPECS.items()
}
NETWORKIT_DEFAULT_UNDIRECTED_ALGORITHMS = frozenset(
    name for name, spec in NETWORKIT_ALGORITHM_SPECS.items()
    if (
        not spec.default_directed
        if spec.default_directed is not None
        else spec.directedness == "undirected"
    )
)
NETWORKIT_UNWEIGHTED_ALGORITHMS = frozenset(
    name for name, spec in NETWORKIT_ALGORITHM_SPECS.items()
    if (
        spec.unweighted_input
        if spec.unweighted_input is not None
        else spec.weight_meaning is None or spec.allow_ignored_weights
    )
)

NETWORKIT_SIMPLE_ALGORITHMS = frozenset({
    "triangles",
    "connected_components",
    "degree_centrality",
    "core_number",
    "normalized_core_number",
    "forest_centrality",
    "cut_clustering",
    "spanning_edge_centrality",
    "approx_spanning_edge_centrality",
    "gedwalk",
    "approximate_pagerank",
    "clique_detect",
    "gce",
    "lfm_local",
    "local_t",
    "local_tightness_expansion",
    "page_rank_nibble",
    "tce",
    "two_phase_l",
    "articulation_points",
    "spectral_coloring",
    "weakly_connected_components",
    "strongly_connected_components",
    "label_propagation",
    "parallel_connected_components",
    "local_clustering_coefficient",
    "sfigality",
    "laplacian_centrality",
    "local_square_clustering_coefficient",
    "approx_closeness",
    "approx_electrical_closeness",
    "approx_betweenness",
    "estimate_betweenness",
    "kadabra_betweenness",
    "local_partition_coverage",
    "permanence_centrality",
    "approx_group_betweenness",
    "group_degree",
    "group_harmonic_closeness",
    "group_closeness",
    "group_closeness_local_swaps",
    "top_closeness",
    "top_harmonic_closeness",
    "reverse_bfs",
    "reachable_nodes",
    "reachable_nodes_lower_bound",
    "reachable_nodes_upper_bound",
    "independent_set",
    "k_path_centrality",
    "spectral_partitioner",
})

# algorithms whose `k` keyword is the same option as params["k"]
NETWORKIT_GROUP_SIZE_ALGORITHMS = frozenset({
    "gedwalk", "group_degree", "group_harmonic_closeness", "group_closeness", "top_closeness", "top_harmonic_closeness",
})

# Without weights, these measure path lengths in edges, so repeating an edge must not change them.
NETWORKIT_DISTANCE_ALGORITHMS = frozenset({
    "betweenness",
    "closeness",
    "dijkstra",
    "harmonic_closeness",
})

NETWORKIT_PARAM_ALLOWLISTS = {
    name: set(spec.params)
    for name, spec in NETWORKIT_ALGORITHM_SPECS.items()
}


compute_algs = tuple(NETWORKIT_REGISTRY)
ALGORITHM_WEIGHT_MEANINGS = {
    algorithm: definition.weight_meaning
    for algorithm, definition in NETWORKIT_REGISTRY.items()
}
