"""Static SciPy algorithm metadata shared with generic GFQL integration."""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence

from graphistry.utils._output_column import resolve_output_column


SCIPY_RESERVED_KEYS = frozenset({"out_col", "directed", "params", "weights"})

SCIPY_NODE_DEFAULT_COLUMNS: Mapping[str, str] = {
    "pagerank": "pagerank",
    "personalized_pagerank": "personalized_pagerank",
    "shortest_path": "distance",
    "dijkstra": "distance",
    "bellman_ford": "distance",
    "johnson": "distance",
    "floyd_warshall": "distance",
    "structural_rank": "structural_rank",
    "connected_components": "labels",
    "strongly_connected_components": "labels",
    "breadth_first_order": "order",
    "depth_first_order": "order",
    "reverse_cuthill_mckee": "order",
    "degree_centrality": "degree_centrality",
    "in_degree_centrality": "in_degree_centrality",
    "out_degree_centrality": "out_degree_centrality",
    "eigenvector_centrality": "eigenvector_centrality",
    "katz_centrality": "katz_centrality",
}

SCIPY_NODE_OUTPUT_TYPES: Mapping[str, str] = {
    "pagerank": "float64",
    "personalized_pagerank": "float64",
    "shortest_path": "float64",
    "dijkstra": "float64",
    "bellman_ford": "float64",
    "johnson": "float64",
    "floyd_warshall": "float64",
    "structural_rank": "int64",
    "connected_components": "int64",
    "strongly_connected_components": "int64",
    "breadth_first_order": "int64",
    "depth_first_order": "int64",
    "reverse_cuthill_mckee": "int64",
    "degree_centrality": "float64",
    "in_degree_centrality": "float64",
    "out_degree_centrality": "float64",
    "eigenvector_centrality": "float64",
    "katz_centrality": "float64",
}

SCIPY_EDGE_OUTPUT_TYPES: Mapping[str, Mapping[str, str]] = {
    "yen": {"path_index": "int64", "step": "int64", "distance": "float64"},
    "construct_dist_matrix": {"distance": "float64"},
    "maximum_flow": {"flow": "int64", "flow_value": "int64"},
    "laplacian": {"laplacian": "float64"},
    "min_weight_full_bipartite_matching": {"weight": "float64"},
}

SCIPY_GRAPH_OUTPUT_ALGORITHMS = frozenset(
    {
        "minimum_spanning_tree",
        "breadth_first_tree",
        "depth_first_tree",
        "reconstruct_path",
        "maximum_bipartite_matching",
    }
)


def scipy_result_kind(algorithm: str) -> str:
    if algorithm in SCIPY_GRAPH_OUTPUT_ALGORITHMS:
        return "graph_only"
    if algorithm in SCIPY_EDGE_OUTPUT_TYPES:
        return "edge"
    if algorithm in SCIPY_NODE_DEFAULT_COLUMNS:
        return "node"
    return "unknown"


def scipy_node_schema_columns(params: Mapping[str, object]) -> Sequence[str]:
    algorithm = params.get("alg", "pagerank")
    if not isinstance(algorithm, str) or scipy_result_kind(algorithm) != "node":
        return ()
    out_col = params.get("out_col")
    if out_col is not None and not isinstance(out_col, str):
        return ()
    return (resolve_output_column(out_col, SCIPY_NODE_DEFAULT_COLUMNS[algorithm]),)


def scipy_output_column_types(algorithm: str, out_col: Optional[str] = None) -> Dict[str, str]:
    kind = scipy_result_kind(algorithm)
    if kind == "node":
        return {
            resolve_output_column(out_col, SCIPY_NODE_DEFAULT_COLUMNS[algorithm]): SCIPY_NODE_OUTPUT_TYPES[algorithm]
        }
    if kind == "edge":
        return dict(SCIPY_EDGE_OUTPUT_TYPES[algorithm])
    return {}
