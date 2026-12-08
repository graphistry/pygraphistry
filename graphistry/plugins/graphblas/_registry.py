"""Static GraphBLAS algorithm catalog and result-column contract."""

from typing import Dict, Literal, Optional, Tuple

NODE_FLOAT_OUTPUTS = {
    "personalized_pagerank": "personalized_pagerank",
    "degree_centrality": "degree_centrality",
    "in_degree_centrality": "in_degree_centrality",
    "out_degree_centrality": "out_degree_centrality",
    "eigenvector_centrality": "eigenvector_centrality",
    "katz_centrality": "katz_centrality",
    "betweenness_centrality": "betweenness_centrality",
    "clustering": "clustering",
    "square_clustering": "square_clustering",
    "reciprocity": "reciprocity",
    "single_source_bellman_ford_path_length": "single_source_bellman_ford_path_length",
}
NODE_BOOL_OUTPUTS = {
    "ancestors": "ancestors",
    "descendants": "descendants",
    "descendants_at_distance": "descendants_at_distance",
    "node_connected_component": "node_connected_component",
    "isolates": "isolates",
    "lowest_common_ancestor": "lowest_common_ancestor",
    "node_boundary": "node_boundary",
    "common_neighbors": "common_neighbors",
}
NODE_INT_OUTPUTS = {
    "connected_components": "connected_components",
    "bfs_layers": "bfs_layers",
    "single_source_shortest_path_length": "single_source_shortest_path_length",
    "single_target_shortest_path_length": "single_target_shortest_path_length",
    "bellman_ford_path": "bellman_ford_path",
    "core_number": "core_number",
}
NODE_MULTI_OUTPUTS = {"hits": ("hubs", "authorities")}
PAIR_INT_OUTPUTS = {"all_pairs_shortest_path_length": "all_pairs_shortest_path_length"}
PAIR_FLOAT_OUTPUTS = {
    "jaccard": "jaccard",
    "floyd_warshall": "floyd_warshall",
    "all_pairs_bellman_ford_path_length": "all_pairs_bellman_ford_path_length",
    "google_matrix": "google_matrix",
    "tournament_matrix": "tournament_matrix",
    "adjacency_matrix": "adjacency_matrix",
    "laplacian_matrix": "laplacian_matrix",
    "normalized_laplacian_matrix": "normalized_laplacian_matrix",
    "modularity_matrix": "modularity_matrix",
    "directed_modularity_matrix": "directed_modularity_matrix",
    "bethe_hessian_matrix": "bethe_hessian_matrix",
}
PAIR_MULTI_OUTPUTS = {"floyd_warshall_predecessor_and_distance": ("predecessor_index", "distance")}
SCALAR_FLOAT_OUTPUTS = {
    "average_clustering": "average_clustering",
    "transitivity": "transitivity",
    "s_metric": "s_metric",
    "efficiency": "efficiency",
    "overall_reciprocity": "overall_reciprocity",
    "mutual_weight": "mutual_weight",
    "bellman_ford_path_length": "bellman_ford_path_length",
    "cut_size": "cut_size",
    "volume": "volume",
    "normalized_cut_size": "normalized_cut_size",
    "conductance": "conductance",
    "edge_expansion": "edge_expansion",
    "mixing_expansion": "mixing_expansion",
    "node_expansion": "node_expansion",
    "boundary_expansion": "boundary_expansion",
}
SCALAR_INT_OUTPUTS = {
    "total_triangles": "total_triangles",
    "number_of_isolates": "number_of_isolates",
    "inter_community_edges": "inter_community_edges",
    "intra_community_edges": "intra_community_edges",
}
SCALAR_BOOL_OUTPUTS = {
    "is_simple_path": "is_simple_path",
    "has_path": "has_path",
    "is_isolate": "is_isolate",
    "is_dominating_set": "is_dominating_set",
    "is_connected": "is_connected",
    "is_weakly_connected": "is_weakly_connected",
    "is_regular": "is_regular",
    "is_k_regular": "is_k_regular",
    "is_tournament": "is_tournament",
    "is_triad": "is_triad",
    "negative_edge_cycle": "negative_edge_cycle",
}
GRAPH_ALGORITHMS = {"k_truss", "complement", "reverse", "edge_boundary", "ego_graph"}
UNDIRECTED_DEFAULT_ALGORITHMS = {
    "triangles",
    "total_triangles",
    "node_connected_component",
    "connected_components",
    "common_neighbors",
    "jaccard",
    "core_number",
    "clustering",
    "square_clustering",
    "average_clustering",
    "transitivity",
    "cut_size",
    "volume",
    "normalized_cut_size",
    "conductance",
    "edge_expansion",
    "mixing_expansion",
    "node_expansion",
    "boundary_expansion",
    "adjacency_matrix",
    "laplacian_matrix",
    "normalized_laplacian_matrix",
    "modularity_matrix",
    "bethe_hessian_matrix",
    "is_connected",
    "is_dominating_set",
    "k_truss",
}

ALGORITHM_COLUMNS = {
    "pagerank": "pagerank",
    "triangles": "triangles",
    **NODE_FLOAT_OUTPUTS,
    **NODE_BOOL_OUTPUTS,
    **NODE_INT_OUTPUTS,
    **{algorithm: "" for algorithm in NODE_MULTI_OUTPUTS},
    **PAIR_INT_OUTPUTS,
    **PAIR_FLOAT_OUTPUTS,
    **{algorithm: "" for algorithm in PAIR_MULTI_OUTPUTS},
    **SCALAR_FLOAT_OUTPUTS,
    **SCALAR_INT_OUTPUTS,
    **SCALAR_BOOL_OUTPUTS,
    "ego_graph": "",
    "k_truss": "",
    "edge_boundary": "",
    "complement": "",
    "reverse": "",
}
COMPUTE_ALGS = tuple(ALGORITHM_COLUMNS)

EDGE_ALGORITHMS = set(PAIR_INT_OUTPUTS) | set(PAIR_FLOAT_OUTPUTS) | set(PAIR_MULTI_OUTPUTS)
NODE_ALGORITHMS = set(ALGORITHM_COLUMNS) - GRAPH_ALGORITHMS - EDGE_ALGORITHMS

ALGORITHM_OUTPUT_TYPES = {
    **{algorithm: "float64" for algorithm in NODE_FLOAT_OUTPUTS},
    **{algorithm: "bool" for algorithm in NODE_BOOL_OUTPUTS},
    **{algorithm: "int64" for algorithm in NODE_INT_OUTPUTS},
    **{algorithm: "float64" for algorithm in NODE_MULTI_OUTPUTS},
    **{algorithm: "int64" for algorithm in PAIR_INT_OUTPUTS},
    **{algorithm: "float64" for algorithm in PAIR_FLOAT_OUTPUTS},
    "floyd_warshall_predecessor_and_distance": "multi",
    **{algorithm: "float64" for algorithm in SCALAR_FLOAT_OUTPUTS},
    **{algorithm: "int64" for algorithm in SCALAR_INT_OUTPUTS},
    **{algorithm: "bool" for algorithm in SCALAR_BOOL_OUTPUTS},
    "pagerank": "float64",
    "triangles": "int64",
}


def algorithm_result_kind(algorithm: str) -> Literal["edge", "graph_only", "node"]:
    if algorithm not in ALGORITHM_COLUMNS:
        raise KeyError(f"Unknown GraphBLAS algorithm: {algorithm}")
    if algorithm == "edge_boundary":
        return "edge"
    if algorithm in GRAPH_ALGORITHMS:
        return "graph_only"
    if algorithm in EDGE_ALGORITHMS:
        return "edge"
    return "node"


def algorithm_output_columns(algorithm: str, out_col: Optional[str] = None) -> Tuple[str, ...]:
    """Return result value columns, honoring the single-column output override."""
    if algorithm_result_kind(algorithm) == "graph_only" or algorithm == "edge_boundary":
        return ()
    if algorithm in NODE_MULTI_OUTPUTS:
        if out_col is not None:
            raise ValueError(f"{algorithm} produces multiple columns and rejects out_col")
        return NODE_MULTI_OUTPUTS[algorithm]
    if algorithm in PAIR_MULTI_OUTPUTS:
        if out_col is not None:
            raise ValueError(f"{algorithm} produces multiple columns and rejects out_col")
        return PAIR_MULTI_OUTPUTS[algorithm]
    default = ALGORITHM_COLUMNS[algorithm]
    return (out_col or default or algorithm,)


def algorithm_schema_columns(
    algorithm: str, out_col: Optional[str] = None
) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """Return node and edge property columns introduced by a GraphBLAS call."""
    kind = algorithm_result_kind(algorithm)
    if kind == "graph_only":
        return (), ()
    columns = algorithm_output_columns(algorithm, out_col)
    if kind == "edge":
        return (), columns
    if algorithm in SCALAR_FLOAT_OUTPUTS or algorithm in SCALAR_INT_OUTPUTS or algorithm in SCALAR_BOOL_OUTPUTS:
        return ("__graph_metric__", *columns), ()
    return columns, ()


def algorithm_column_types(algorithm: str, out_col: Optional[str] = None) -> Dict[str, str]:
    """Return result property types keyed by the concrete output column names."""
    columns = algorithm_output_columns(algorithm, out_col)
    if not columns:
        return {}
    if algorithm in NODE_MULTI_OUTPUTS:
        return {column: "float64" for column in columns}
    if algorithm in PAIR_MULTI_OUTPUTS:
        return {columns[0]: "int64", columns[1]: "float64"}
    output_type = ALGORITHM_OUTPUT_TYPES[algorithm]
    types = {column: output_type for column in columns}
    if algorithm in SCALAR_FLOAT_OUTPUTS or algorithm in SCALAR_INT_OUTPUTS or algorithm in SCALAR_BOOL_OUTPUTS:
        types["__graph_metric__"] = "string"
    return types
