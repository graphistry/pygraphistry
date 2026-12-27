"""GraphBLAS algorithms and their output and parameter contracts."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Dict, Literal, Optional, Tuple, Type, TypedDict, Union

import numpy as np
import pandas as pd

from graphistry.plugins._algorithm_spec import AlgorithmSpec, ParamSpec


ParamDefault = Optional[Union[bool, int, float, str]]


class ParameterAllowlist(TypedDict):
    allowed: Tuple[str, ...]
    message: str
    phase: str
    before_validation: bool


def _param(
    name: str,
    types: Tuple[Type[object], ...],
    default: ParamDefault = None,
    constraint: Optional[str] = None,
    *,
    required: bool = False,
    description: str = "",
    type_error_message: Optional[str] = None,
    constraint_error_message: Optional[str] = None,
    required_error_message: Optional[str] = None,
    validation_phase: Optional[str] = None,
) -> ParamSpec:
    return ParamSpec(
        name=name,
        types=types,
        default=default,
        required=required,
        constraint=constraint,
        description=description,
        type_error_message=type_error_message,
        constraint_error_message=constraint_error_message,
        required_error_message=required_error_message,
        validation_phase=validation_phase,
    )


PARAMETERS = {
    "pagerank": {
        "damping": _param(
            "damping", (int, float), 0.85, "range-[0,1]",
            type_error_message="GraphBLAS PageRank damping must be a non-bool number; pass a value from 0 through 1.",
            constraint_error_message="GraphBLAS PageRank damping must be between 0 and 1; pass a value in that range.",
            validation_phase="call",
        ),
        "max_iter": _param(
            "max_iter", (int,), 100, "positive-int",
            type_error_message="GraphBLAS PageRank max_iter must be an integer; pass a positive iteration count.",
            constraint_error_message="GraphBLAS PageRank max_iter must be a positive integer; increase it or use the default.",
            validation_phase="call",
        ),
        "tol": _param(
            "tol", (int, float), 1e-6, "positive-finite",
            type_error_message="GraphBLAS PageRank tol must be a non-bool number; pass a positive finite tolerance.",
            constraint_error_message="GraphBLAS PageRank tol must be positive and finite; pass a finite value greater than zero.",
            validation_phase="call",
        ),
        "weights": _param(
            "weights", (str, list, tuple, np.ndarray, pd.Series, type(None)), None,
            type_error_message="GraphBLAS PageRank weights must be an edge-column name or one value per edge; pass weights=None for unweighted PageRank.",
            validation_phase="call",
        ),
    },
    "personalized_pagerank": {
        "personalization": _param("personalization", (Mapping,), required=True, constraint="known-node-positive-finite-mapping"),
    },
    "betweenness_centrality": {
        "endpoints": _param(
            "endpoints", (object,), False, "must-be-falsey",
            constraint_error_message="GraphBLAS betweenness_centrality does not support params.endpoints=True.",
            validation_phase="betweenness",
        ),
        "normalized": _param(
            "normalized", (bool,), True,
            type_error_message="GraphBLAS betweenness_centrality params.normalized must be a bool.",
            validation_phase="betweenness",
        ),
    },
    "adjacency_matrix": {
        "is_weighted": _param("is_weighted", (bool,), constraint="derived-from-weights"),
    },
    "reciprocity": {
        "mask": _param("mask", (object,), constraint="unsupported"),
    },
    "node_connected_component": {"n": _param("n", (object,), required=True)},
    "efficiency": {"u": _param("u", (object,), required=True), "v": _param("v", (object,), required=True)},
    "ancestors": {"source": _param("source", (object,), required=True)},
    "descendants": {"source": _param("source", (object,), required=True)},
    "descendants_at_distance": {
        "distance": _param(
            "distance", (int,), required=True, constraint="non-negative-int",
            validation_phase="post-node-ids",
        ),
        "source": _param("source", (object,), required=True),
    },
    "single_source_shortest_path_length": {
        "source": _param("source", (object,), required=True, required_error_message="GraphBLAS single_source_shortest_path_length requires params.source.", validation_phase="post-node-ids"),
        "cutoff": _param("cutoff", (int, type(None)), None, "non-negative-int-or-none", validation_phase="post-node-ids"),
    },
    "single_target_shortest_path_length": {
        "target": _param("target", (object,), required=True, required_error_message="GraphBLAS single_target_shortest_path_length requires params.target.", validation_phase="post-node-ids"),
        "cutoff": _param("cutoff", (int, type(None)), None, "non-negative-int-or-none", validation_phase="post-node-ids"),
    },
    "single_source_bellman_ford_path_length": {
        "source": _param("source", (object,), required=True, required_error_message="GraphBLAS single_source_bellman_ford_path_length requires params.source.", validation_phase="post-node-ids"),
        "cutoff": _param("cutoff", (int, float, np.integer, np.floating, type(None)), None, "finite-number-or-none", validation_phase="post-node-ids"),
    },
    "bfs_layers": {
        "sources": _param("sources", (object,), required=True, constraint="known-node-id-or-node-collection"),
    },
    "bellman_ford_path": {
        "source": _param("source", (object,), required=True),
        "target": _param("target", (object,), required=True),
    },
    "lowest_common_ancestor": {
        "node1": _param(
            "node1",
            (object,),
            required=True,
            required_error_message="GraphBLAS lowest_common_ancestor requires params.node1 and params.node2.",
            validation_phase="post-node-ids",
        ),
        "node2": _param(
            "node2",
            (object,),
            required=True,
            required_error_message="GraphBLAS lowest_common_ancestor requires params.node1 and params.node2.",
            validation_phase="post-node-ids",
        ),
    },
    "all_pairs_shortest_path_length": {
        "cutoff": _param(
            "cutoff",
            (int, type(None)),
            None,
            "non-negative-int-or-none; output-limited-to-1000000-pairs",
            validation_phase="post-node-ids",
        ),
    },
    "all_pairs_bellman_ford_path_length": {
        "weight": _param(
            "weight",
            (object,),
            constraint="unsupported-use-weights-argument",
            constraint_error_message="GraphBLAS all_pairs_bellman_ford_path_length uses the Graphistry weights argument; params.weight is unsupported.",
            validation_phase="post-node-ids",
        ),
    },
    "floyd_warshall": {
        "permutation": _param(
            "permutation",
            (object,),
            constraint="unsupported",
            constraint_error_message="GraphBLAS floyd_warshall does not expose params.permutation.",
            validation_phase="post-node-ids",
        ),
    },
    "floyd_warshall_predecessor_and_distance": {
        "permutation": _param(
            "permutation",
            (object,),
            constraint="unsupported",
            constraint_error_message="GraphBLAS floyd_warshall_predecessor_and_distance accepts no params.",
            validation_phase="floyd-predecessor",
        ),
    },
    "google_matrix": {
        "nodelist": _param(
            "nodelist", (object,), constraint="unsupported",
            constraint_error_message="GraphBLAS google_matrix does not accept params.nodelist or params.name.",
            validation_phase="google",
        ),
        "name": _param(
            "name", (object,), constraint="unsupported",
            constraint_error_message="GraphBLAS google_matrix does not accept params.nodelist or params.name.",
            validation_phase="google",
        ),
        "alpha": _param(
            "alpha", (int, float, np.integer, np.floating), 0.85, "finite-range-[0,1]",
            constraint_error_message="GraphBLAS google_matrix alpha must be finite and between 0 and 1.",
            validation_phase="google",
        ),
        "personalization": _param("personalization", (Mapping, type(None)), None, "known-node-positive-finite-mapping"),
        "dangling": _param("dangling", (Mapping, type(None)), None, "known-node-positive-finite-mapping"),
    },
    "tournament_matrix": {},
    "common_neighbors": {
        "u": _param("u", (object,), required=True),
        "v": _param("v", (object,), required=True),
    },
    "jaccard": {
        "ebunch": _param("ebunch", (list, tuple), required=True, constraint="distinct-known-node-pairs-max-1000000"),
    },
    "is_simple_path": {
        "nodes": _param(
            "nodes",
            (list, tuple),
            required=True,
            type_error_message="GraphBLAS is_simple_path requires params.nodes as a list or tuple.",
            required_error_message="GraphBLAS is_simple_path requires params.nodes as a list or tuple.",
            validation_phase="post-node-ids",
        ),
    },
    "is_dominating_set": {
        "nbunch": _param("nbunch", (list, tuple, set), required=True, constraint="known-node-ids"),
    },
    "inter_community_edges": {
        "partition": _param("partition", (list, tuple), required=True, constraint="disjoint-known-node-partition"),
    },
    "intra_community_edges": {
        "partition": _param("partition", (list, tuple), required=True, constraint="disjoint-known-node-partition"),
    },
    "cut_size": {
        "S": _param("S", (list, tuple, set), required=True, constraint="known-node-ids"),
        "T": _param("T", (list, tuple, set, type(None)), None, "known-node-ids"),
        "is_weighted": _param("is_weighted", (bool, type(None)), None, "must-match-weights-argument"),
    },
    "volume": {
        "S": _param("S", (list, tuple, set), required=True, constraint="known-node-ids"),
        "weighted": _param("weighted", (bool, type(None)), None, "must-match-weights-argument"),
    },
    "normalized_cut_size": {
        "S": _param("S", (list, tuple, set), required=True, constraint="known-node-ids"),
        "T": _param("T", (list, tuple, set, type(None)), None, "known-node-ids"),
    },
    "conductance": {
        "S": _param("S", (list, tuple, set), required=True, constraint="known-node-ids"),
        "T": _param("T", (list, tuple, set, type(None)), None, "known-node-ids"),
    },
    "edge_expansion": {
        "S": _param("S", (list, tuple, set), required=True, constraint="known-node-ids"),
        "T": _param("T", (list, tuple, set, type(None)), None, "known-node-ids"),
    },
    "mixing_expansion": {
        "S": _param("S", (list, tuple, set), required=True, constraint="known-node-ids"),
        "T": _param("T", (list, tuple, set, type(None)), None, "known-node-ids"),
    },
    "node_expansion": {
        "S": _param("S", (list, tuple, set), required=True, constraint="known-node-ids"),
    },
    "boundary_expansion": {
        "S": _param("S", (list, tuple, set), required=True, constraint="known-node-ids"),
    },
    "edge_boundary": {
        "nbunch1": _param("nbunch1", (list, tuple, set), required=True, constraint="known-node-ids"),
        "nbunch2": _param("nbunch2", (list, tuple, set, type(None)), None, "known-node-ids"),
        "is_weighted": _param("is_weighted", (object,), False, "must-be-falsey"),
    },
    "node_boundary": {
        "nbunch1": _param("nbunch1", (list, tuple, set), required=True, constraint="known-node-ids"),
        "nbunch2": _param("nbunch2", (list, tuple, set, type(None)), None, "known-node-ids"),
        "mask": _param("mask", (list, tuple, set, type(None)), None, "known-node-ids"),
    },
    "ego_graph": {
        "center": _param("center", (object,), required=True, constraint="known-node-id"),
        "radius": _param("radius", (int, float), 1, "non-negative-number"),
        "distance": _param("distance", (str, type(None)), None, "use-weights-argument"),
    },
    "bellman_ford_path_length": {
        "source": _param("source", (object,), required=True, constraint="known-node-id"),
        "target": _param("target", (object,), required=True, constraint="known-node-id"),
    },
    "has_path": {
        "source": _param("source", (object,), required=True, constraint="known-node-id"),
        "target": _param("target", (object,), required=True, constraint="known-node-id"),
    },
    "is_isolate": {
        "n": _param("n", (object,), required=True, constraint="known-node-id"),
    },
    "is_k_regular": {
        "k": _param("k", (int,), required=True, constraint="non-negative-int"),
    },
    "mutual_weight": {
        "u": _param(
            "u", (object,), required=True,
            constraint="known-node-id-or-zero-if-unknown",
            required_error_message="GraphBLAS mutual_weight requires params.u and params.v.",
            validation_phase="post-node-ids",
        ),
        "v": _param(
            "v", (object,), required=True,
            constraint="known-node-id-or-zero-if-unknown",
            required_error_message="GraphBLAS mutual_weight requires params.u and params.v.",
            validation_phase="post-node-ids",
        ),
    },
    "bethe_hessian_matrix": {
        "r": _param("r", (object,), constraint="forwarded-to-GraphBLAS-Algorithms"),
    },
    "k_truss": {
        "k": _param("k", (int,), required=True, constraint="int-at-least-2"),
    },
}

GRAPH_CONSTRAINTS = {
    "pagerank": ("weights-finite-nonnegative",),
    "eigenvector_centrality": ("weights-finite-nonnegative",),
    "katz_centrality": ("weights-finite-nonnegative",),
    "betweenness_centrality": ("weights-positive-finite", "endpoints-falsey"),
    "floyd_warshall": ("weights-finite-nonnegative", "output-pairs-at-most-1000000"),
    "google_matrix": ("weights-finite-nonnegative", "output-pairs-at-most-1000000"),
    "personalized_pagerank": ("personalization-known-nodes-finite-nonnegative-positive-sum",),
    "triangles": ("directed-false", "weights-none"),
    "bfs_layers": ("weights-none",),
    "node_connected_component": ("directed-false", "weights-none"),
    "connected_components": ("directed-false", "weights-none"),
    "common_neighbors": ("directed-false", "weights-none"),
    "jaccard": ("directed-false", "weights-none", "candidate-pairs-valid-and-at-most-1000000"),
    "core_number": ("directed-false", "weights-none"),
    "is_dominating_set": ("directed-false",),
    "square_clustering": ("directed-false", "weights-none"),
    "total_triangles": ("directed-false", "weights-none"),
    "lowest_common_ancestor": ("weights-none", "directed-true", "dag"),
    "reciprocity": ("directed-true",),
    "clustering": ("directed-false",),
    "average_clustering": ("directed-false",),
    "is_k_regular": ("directed-false",),
    "laplacian_matrix": ("directed-needs-weights",),
    "normalized_laplacian_matrix": ("directed-needs-weights",),
    "overall_reciprocity": ("directed-true",),
    "single_source_shortest_path_length": ("weights-none",),
    "single_target_shortest_path_length": ("weights-none",),
    "descendants_at_distance": ("weights-none",),
    "all_pairs_shortest_path_length": ("weights-none", "output-pairs-at-most-1000000"),
    "all_pairs_bellman_ford_path_length": ("params-weight-unsupported-use-weights-argument", "output-pairs-at-most-1000000"),
    "floyd_warshall_predecessor_and_distance": ("params-unsupported", "output-pairs-at-most-1000000", "out-col-unsupported"),
    "modularity_matrix": ("directed-false",),
    "directed_modularity_matrix": ("directed-true",),
    "bethe_hessian_matrix": ("directed-false", "weights-none"),
    "tournament_matrix": ("directed-true", "weights-none", "tournament-graph", "output-pairs-at-most-1000000"),
    "hits": ("weights-none", "out-col-unsupported"),
    "edge_boundary": ("weights-none", "is-weighted-falsey", "node-collections-known"),
    "node_boundary": ("weights-none", "node-collections-known"),
    "cut_size": ("node-sets-known", "weighted-flag-matches-weights-argument"),
    "volume": ("node-set-known", "weighted-flag-matches-weights-argument"),
    "normalized_cut_size": ("node-sets-known", "weights-none"),
    "conductance": ("node-sets-known", "weights-none"),
    "edge_expansion": ("node-sets-known", "weights-none"),
    "mixing_expansion": ("node-sets-known", "weights-none"),
    "node_expansion": ("node-set-known", "weights-none"),
    "boundary_expansion": ("node-set-known", "weights-none"),
    "inter_community_edges": ("partition-disjoint-known-nodes-covers-graph",),
    "intra_community_edges": ("partition-disjoint-known-nodes-covers-graph",),
    "k_truss": ("directed-false", "weights-none", "k-integer-at-least-2", "out-col-unsupported"),
    "complement": ("weights-none", "output-pairs-at-most-1000000"),
    "reverse": ("weights-none",),
    "ego_graph": ("weighted-mode-selected-by-weights-argument",),
}

GRAPH_CONSTRAINT_MESSAGES = {
    "pagerank": {"weights-finite-nonnegative": "GraphBLAS PageRank weights must be finite and non-negative; correct the values or pass weights=None for unweighted PageRank."},
    "personalized_pagerank": {
        "personalization-known-nodes-finite-nonnegative-positive-sum": "GraphBLAS personalized_pagerank requires a non-empty params.personalization mapping.",
        "personalization-empty": "GraphBLAS personalized_pagerank requires a non-empty params.personalization mapping.",
        "personalization-unknown": "GraphBLAS personalized_pagerank personalization contains unknown node IDs: {nodes}.",
        "personalization-invalid-values": "GraphBLAS personalized_pagerank preference weights must be finite and non-negative.",
        "personalization-nonpositive-sum": "GraphBLAS personalized_pagerank preference weights must sum to a positive value.",
    },
    "eigenvector_centrality": {"weights-finite-nonnegative": "GraphBLAS eigenvector_centrality requires finite non-negative edge weights."},
    "katz_centrality": {"weights-finite-nonnegative": "GraphBLAS katz_centrality requires finite non-negative edge weights."},
    "betweenness_centrality": {"weights-positive-finite": "GraphBLAS betweenness_centrality requires positive finite weights."},
    "triangles": {"directed-false": "GraphBLAS triangles require directed=False; pass directed=False for undirected triangle counts.", "weights-none": "GraphBLAS triangles do not accept PageRank parameters or weights; remove those arguments, or call pagerank for weighted/damped computation."},
    "bfs_layers": {"weights-none": "GraphBLAS bfs_layers is unweighted and does not accept weights."},
    "connected_components": {"directed-false": "GraphBLAS connected_components requires directed=False.", "weights-none": "GraphBLAS connected_components is unweighted and does not accept weights."},
    "node_connected_component": {"directed-false": "GraphBLAS node_connected_component requires directed=False.", "weights-none": "GraphBLAS node_connected_component is unweighted and does not accept weights."},
    "common_neighbors": {"directed-false": "GraphBLAS common_neighbors requires directed=False.", "weights-none": "GraphBLAS common_neighbors is unweighted and does not accept weights."},
    "jaccard": {"directed-false": "GraphBLAS jaccard requires directed=False.", "weights-none": "GraphBLAS jaccard is unweighted and does not accept weights."},
    "core_number": {"directed-false": "GraphBLAS core_number requires directed=False.", "weights-none": "GraphBLAS core_number is unweighted and does not accept weights."},
    "square_clustering": {"directed-false": "GraphBLAS square_clustering requires directed=False.", "weights-none": "GraphBLAS square_clustering is unweighted and does not accept weights."},
    "total_triangles": {"directed-false": "GraphBLAS total_triangles requires directed=False.", "weights-none": "GraphBLAS total_triangles is unweighted and does not accept weights."},
    "lowest_common_ancestor": {"directed-true": "GraphBLAS lowest_common_ancestor requires directed=True on a DAG.", "weights-none": "GraphBLAS lowest_common_ancestor is unweighted and does not accept weights."},
    "edge_boundary": {"weights-none": "GraphBLAS edge_boundary does not accept edge weights."},
    "node_boundary": {"weights-none": "GraphBLAS node_boundary does not accept edge weights."},
    "normalized_cut_size": {"weights-none": "GraphBLAS normalized_cut_size does not accept edge weights."},
    "conductance": {"weights-none": "GraphBLAS conductance does not accept edge weights."},
    "edge_expansion": {"weights-none": "GraphBLAS edge_expansion does not accept edge weights."},
    "mixing_expansion": {"weights-none": "GraphBLAS mixing_expansion does not accept edge weights."},
    "node_expansion": {"weights-none": "GraphBLAS node_expansion does not accept edge weights."},
    "boundary_expansion": {"weights-none": "GraphBLAS boundary_expansion does not accept edge weights."},
    "modularity_matrix": {"directed-false": "GraphBLAS modularity_matrix requires directed=False."},
    "directed_modularity_matrix": {"directed-true": "GraphBLAS directed_modularity_matrix requires directed=True."},
    "bethe_hessian_matrix": {"directed-false": "GraphBLAS bethe_hessian_matrix requires directed=False.", "weights-none": "GraphBLAS bethe_hessian_matrix does not accept edge weights."},
    "tournament_matrix": {"directed-true": "GraphBLAS tournament_matrix requires directed=True.", "weights-none": "GraphBLAS tournament_matrix does not accept edge weights.", "output-pairs-at-most-1000000": "GraphBLAS tournament_matrix is limited to at most 1,000,000 output pairs."},
    "all_pairs_shortest_path_length": {"weights-none": "GraphBLAS all_pairs_shortest_path_length is unweighted and does not accept weights.", "output-pairs-at-most-1000000": "GraphBLAS all_pairs_shortest_path_length is limited to at most 1,000,000 node pairs."},
    "all_pairs_bellman_ford_path_length": {"output-pairs-at-most-1000000": "GraphBLAS all_pairs_bellman_ford_path_length is limited to 1,000,000 output pairs."},
    "floyd_warshall": {"output-pairs-at-most-1000000": "GraphBLAS floyd_warshall is limited to at most 1,000,000 output pairs."},
    "floyd_warshall_predecessor_and_distance": {"output-pairs-at-most-1000000": "GraphBLAS floyd_warshall_predecessor_and_distance is limited to 1,000,000 output pairs."},
    "google_matrix": {
        "output-pairs-at-most-1000000": "GraphBLAS google_matrix is limited to at most 1,000,000 output pairs.",
        "personalization-empty": "GraphBLAS google_matrix params.personalization must be a non-empty node-to-weight mapping.",
        "personalization-unknown": "GraphBLAS google_matrix params.personalization contains unknown node IDs: {nodes}.",
        "personalization-invalid-values": "GraphBLAS google_matrix params.personalization values must be finite, non-negative, and sum to a positive value.",
        "personalization-nonpositive-sum": "GraphBLAS google_matrix params.personalization values must be finite, non-negative, and sum to a positive value.",
        "dangling-empty": "GraphBLAS google_matrix params.dangling must be a non-empty node-to-weight mapping.",
        "dangling-unknown": "GraphBLAS google_matrix params.dangling contains unknown node IDs: {nodes}.",
        "dangling-invalid-values": "GraphBLAS google_matrix params.dangling values must be finite, non-negative, and sum to a positive value.",
        "dangling-nonpositive-sum": "GraphBLAS google_matrix params.dangling values must be finite, non-negative, and sum to a positive value.",
    },
    "complement": {"weights-none": "GraphBLAS complement does not accept weights.", "output-pairs-at-most-1000000": "GraphBLAS complement is limited to at most 1,000,000 output pairs."},
    "reverse": {"weights-none": "GraphBLAS reverse does not accept weights."},
    "k_truss": {"directed-false": "GraphBLAS k_truss requires directed=False.", "weights-none": "GraphBLAS k_truss is unweighted and does not accept weights."},
    "is_dominating_set": {"directed-false": "GraphBLAS is_dominating_set requires directed=False."},
}

GRAPH_CONSTRAINT_PHASES = {
    "pagerank": {"weights-finite-nonnegative": "call"},
    "triangles": {"directed-false": "call", "weights-none": "call"},
    "modularity_matrix": {"directed-false": "matrix"},
    "directed_modularity_matrix": {"directed-true": "matrix"},
    "bethe_hessian_matrix": {"directed-false": "matrix", "weights-none": "matrix"},
    "edge_boundary": {"weights-none": "boundary"},
    "node_boundary": {"weights-none": "boundary"},
    "connected_components": {"directed-false": "execute", "weights-none": "execute"},
    "k_truss": {"directed-false": "execute", "weights-none": "execute"},
    "complement": {"weights-none": "execute"},
    "reverse": {"weights-none": "execute"},
}

PARAMETER_ALLOWLISTS: Dict[str, ParameterAllowlist] = {
    "all_pairs_shortest_path_length": {
        "allowed": ("cutoff",),
        "message": "unsupported GraphBLAS all_pairs_shortest_path_length parameters: {params}.",
        "phase": "post-node-ids",
        "before_validation": False,
    },
    "all_pairs_bellman_ford_path_length": {
        "allowed": ("weight",),
        "message": "GraphBLAS all_pairs_bellman_ford_path_length accepts only the weight parameter; got {params}.",
        "phase": "post-node-ids",
        "before_validation": True,
    },
    "floyd_warshall": {
        "allowed": ("permutation",),
        "message": "unsupported GraphBLAS floyd_warshall parameters: {params}.",
        "phase": "post-node-ids",
        "before_validation": True,
    },
    "floyd_warshall_predecessor_and_distance": {
        "allowed": (),
        "message": "GraphBLAS floyd_warshall_predecessor_and_distance accepts no params.",
        "phase": "floyd-predecessor",
        "before_validation": True,
    },
    "betweenness_centrality": {
        "allowed": ("normalized", "endpoints"),
        "message": "unsupported GraphBLAS betweenness_centrality parameters: {params}.",
        "phase": "betweenness",
        "before_validation": True,
    },
}

MATRIX_PARAM_ALLOWLISTS = {
    "adjacency_matrix": (),
    "laplacian_matrix": (),
    "normalized_laplacian_matrix": (),
    "modularity_matrix": (),
    "directed_modularity_matrix": (),
    "bethe_hessian_matrix": ("r",),
}
for _matrix_name, _matrix_allowed in MATRIX_PARAM_ALLOWLISTS.items():
    PARAMETER_ALLOWLISTS[_matrix_name] = {
        "allowed": _matrix_allowed,
        "message": f"GraphBLAS {_matrix_name} does not accept params in this adapter.",
        "phase": "matrix",
        "before_validation": True,
    }

RUNTIME_NAMES = {"personalized_pagerank": "pagerank"}
CUSTOM_ADAPTERS = frozenset({
    "connected_components",
    "common_neighbors",
    "jaccard",
    "core_number",
    "betweenness_centrality",
    "all_pairs_bellman_ford_path_length",
})
# These read weights as distances, so only the lightest of parallel edges counts. Others sum them.
DISTANCE_WEIGHT_ALGORITHMS = frozenset({
    "all_pairs_bellman_ford_path_length",
    "bellman_ford_path",
    "bellman_ford_path_length",
    "betweenness_centrality",
    "ego_graph",
    "floyd_warshall",
    "floyd_warshall_predecessor_and_distance",
    "negative_edge_cycle",
    "single_source_bellman_ford_path_length",
})

_ROWS = (
    ('pagerank', 'node', 'algorithm', ('pagerank',), ('float64',), 'edge-weight', 'directed-default'),
    ('triangles', 'node', 'algorithm', ('triangles',), ('int64',), None, 'undirected-default'),
    ('personalized_pagerank', 'node', 'algorithm', ('personalized_pagerank',), ('float64',), 'edge-weight', 'directed-default'),
    ('degree_centrality', 'node', 'algorithm', ('degree_centrality',), ('float64',), None, 'directed-default'),
    ('in_degree_centrality', 'node', 'algorithm', ('in_degree_centrality',), ('float64',), None, 'directed-default'),
    ('out_degree_centrality', 'node', 'algorithm', ('out_degree_centrality',), ('float64',), None, 'directed-default'),
    ('eigenvector_centrality', 'node', 'algorithm', ('eigenvector_centrality',), ('float64',), 'edge-weight', 'directed-default'),
    ('katz_centrality', 'node', 'algorithm', ('katz_centrality',), ('float64',), 'edge-weight', 'directed-default'),
    ('betweenness_centrality', 'node', 'algorithm', ('betweenness_centrality',), ('float64',), 'edge-weight', 'directed-default'),
    ('clustering', 'node', 'algorithm', ('clustering',), ('float64',), None, 'undirected-default'),
    ('square_clustering', 'node', 'algorithm', ('square_clustering',), ('float64',), None, 'undirected-default'),
    ('reciprocity', 'node', 'algorithm', ('reciprocity',), ('float64',), None, 'directed-default'),
    ('single_source_bellman_ford_path_length', 'node', 'algorithm', ('single_source_bellman_ford_path_length',), ('float64',), 'edge-weight', 'directed-default'),
    ('ancestors', 'node', 'algorithm', ('ancestors',), ('bool',), None, 'directed-default'),
    ('descendants', 'node', 'algorithm', ('descendants',), ('bool',), None, 'directed-default'),
    ('descendants_at_distance', 'node', 'algorithm', ('descendants_at_distance',), ('bool',), None, 'directed-default'),
    ('node_connected_component', 'node', 'algorithm', ('node_connected_component',), ('bool',), None, 'undirected-default'),
    ('isolates', 'node', 'algorithm', ('isolates',), ('bool',), None, 'directed-default'),
    ('lowest_common_ancestor', 'node', 'algorithm', ('lowest_common_ancestor',), ('bool',), None, 'directed-default'),
    ('node_boundary', 'node', 'algorithm', ('node_boundary',), ('bool',), None, 'directed-default'),
    ('common_neighbors', 'node', 'algorithm', ('common_neighbors',), ('bool',), None, 'undirected-default'),
    ('connected_components', 'node', 'algorithm', ('connected_components',), ('int64',), None, 'undirected-default'),
    ('bfs_layers', 'node', 'algorithm', ('bfs_layers',), ('int64',), None, 'directed-default'),
    ('single_source_shortest_path_length', 'node', 'algorithm', ('single_source_shortest_path_length',), ('int64',), None, 'directed-default'),
    ('single_target_shortest_path_length', 'node', 'algorithm', ('single_target_shortest_path_length',), ('int64',), None, 'directed-default'),
    ('bellman_ford_path', 'node', 'algorithm', ('bellman_ford_path',), ('int64',), None, 'directed-default'),
    ('core_number', 'node', 'algorithm', ('core_number',), ('int64',), None, 'undirected-default'),
    ('hits', 'node', 'node_multi', ('hubs', 'authorities'), ('float64', 'float64'), None, 'directed-default'),
    ('all_pairs_shortest_path_length', 'edge', 'algorithm', ('all_pairs_shortest_path_length',), ('int64',), None, 'directed-default'),
    ('jaccard', 'edge', 'algorithm', ('jaccard',), ('float64',), None, 'undirected-default'),
    ('floyd_warshall', 'edge', 'algorithm', ('floyd_warshall',), ('float64',), 'edge-weight', 'directed-default'),
    ('all_pairs_bellman_ford_path_length', 'edge', 'algorithm', ('all_pairs_bellman_ford_path_length',), ('float64',), 'edge-weight', 'directed-default'),
    ('google_matrix', 'edge', 'algorithm', ('google_matrix',), ('float64',), None, 'directed-default'),
    ('tournament_matrix', 'edge', 'algorithm', ('tournament_matrix',), ('float64',), None, 'directed-default'),
    ('adjacency_matrix', 'edge', 'algorithm', ('adjacency_matrix',), ('float64',), 'edge-weight', 'undirected-default'),
    ('laplacian_matrix', 'edge', 'algorithm', ('laplacian_matrix',), ('float64',), 'edge-weight', 'undirected-default'),
    ('normalized_laplacian_matrix', 'edge', 'algorithm', ('normalized_laplacian_matrix',), ('float64',), 'edge-weight', 'undirected-default'),
    ('modularity_matrix', 'edge', 'algorithm', ('modularity_matrix',), ('float64',), None, 'undirected-default'),
    ('directed_modularity_matrix', 'edge', 'algorithm', ('directed_modularity_matrix',), ('float64',), None, 'directed-default'),
    ('bethe_hessian_matrix', 'edge', 'algorithm', ('bethe_hessian_matrix',), ('float64',), None, 'undirected-default'),
    ('floyd_warshall_predecessor_and_distance', 'edge', 'edge_multi', ('predecessor_index', 'distance'), ('int64', 'float64'), None, 'directed-default'),
    ('average_clustering', 'node', 'scalar_float', ('average_clustering',), ('float64',), None, 'undirected-default'),
    ('transitivity', 'node', 'scalar_float', ('transitivity',), ('float64',), None, 'undirected-default'),
    ('s_metric', 'node', 'scalar_float', ('s_metric',), ('float64',), None, 'directed-default'),
    ('efficiency', 'node', 'scalar_float', ('efficiency',), ('float64',), None, 'directed-default'),
    ('overall_reciprocity', 'node', 'scalar_float', ('overall_reciprocity',), ('float64',), None, 'directed-default'),
    ('mutual_weight', 'node', 'scalar_float', ('mutual_weight',), ('float64',), 'edge-weight', 'directed-default'),
    ('bellman_ford_path_length', 'node', 'scalar_float', ('bellman_ford_path_length',), ('float64',), 'edge-weight', 'directed-default'),
    ('cut_size', 'node', 'scalar_float', ('cut_size',), ('float64',), None, 'undirected-default'),
    ('volume', 'node', 'scalar_float', ('volume',), ('float64',), None, 'undirected-default'),
    ('normalized_cut_size', 'node', 'scalar_float', ('normalized_cut_size',), ('float64',), None, 'undirected-default'),
    ('conductance', 'node', 'scalar_float', ('conductance',), ('float64',), None, 'undirected-default'),
    ('edge_expansion', 'node', 'scalar_float', ('edge_expansion',), ('float64',), None, 'undirected-default'),
    ('mixing_expansion', 'node', 'scalar_float', ('mixing_expansion',), ('float64',), None, 'undirected-default'),
    ('node_expansion', 'node', 'scalar_float', ('node_expansion',), ('float64',), None, 'undirected-default'),
    ('boundary_expansion', 'node', 'scalar_float', ('boundary_expansion',), ('float64',), None, 'undirected-default'),
    ('total_triangles', 'node', 'scalar_int', ('total_triangles',), ('int64',), None, 'undirected-default'),
    ('number_of_isolates', 'node', 'scalar_int', ('number_of_isolates',), ('int64',), None, 'directed-default'),
    ('inter_community_edges', 'node', 'scalar_int', ('inter_community_edges',), ('int64',), None, 'directed-default'),
    ('intra_community_edges', 'node', 'scalar_int', ('intra_community_edges',), ('int64',), None, 'directed-default'),
    ('is_simple_path', 'node', 'scalar_bool', ('is_simple_path',), ('bool',), None, 'directed-default'),
    ('has_path', 'node', 'scalar_bool', ('has_path',), ('bool',), None, 'directed-default'),
    ('is_isolate', 'node', 'scalar_bool', ('is_isolate',), ('bool',), None, 'directed-default'),
    ('is_dominating_set', 'node', 'scalar_bool', ('is_dominating_set',), ('bool',), None, 'undirected-default'),
    ('is_connected', 'node', 'scalar_bool', ('is_connected',), ('bool',), None, 'undirected-default'),
    ('is_weakly_connected', 'node', 'scalar_bool', ('is_weakly_connected',), ('bool',), None, 'directed-default'),
    ('is_regular', 'node', 'scalar_bool', ('is_regular',), ('bool',), None, 'directed-default'),
    ('is_k_regular', 'node', 'scalar_bool', ('is_k_regular',), ('bool',), None, 'undirected-default'),
    ('is_tournament', 'node', 'scalar_bool', ('is_tournament',), ('bool',), None, 'directed-default'),
    ('is_triad', 'node', 'scalar_bool', ('is_triad',), ('bool',), None, 'directed-default'),
    ('negative_edge_cycle', 'node', 'scalar_bool', ('negative_edge_cycle',), ('bool',), 'edge-weight', 'directed-default'),
    ('ego_graph', 'graph_only', 'algorithm', (), (), 'edge-weight', 'directed-default'),
    ('k_truss', 'graph_only', 'algorithm', (), (), None, 'undirected-default'),
    ('edge_boundary', 'edge', 'algorithm', (), (), None, 'directed-default'),
    ('complement', 'graph_only', 'algorithm', (), (), None, 'directed-default'),
    ('reverse', 'graph_only', 'algorithm', (), (), None, 'directed-default'),
)

GRAPHBLAS_ALGORITHM_SPECS = {
    name: AlgorithmSpec(
        name=name,
        handler_family=handler,
        row_kind="graph_only" if kind == "graph_only" else ("scalar" if handler.startswith("scalar_") else kind),
        output_columns=columns,
        output_types=types,
        weight_meaning=weight,
        directedness=directedness,
        params=PARAMETERS.get(name, {}),
        runtime_name=RUNTIME_NAMES.get(name),
        custom_adapter=name in CUSTOM_ADAPTERS,
        graph_constraints=tuple(dict.fromkeys((
            *GRAPH_CONSTRAINTS.get(name, ()),
            *(
                ("output-pairs-at-most-1000000",)
                if kind == "edge" and types == ("float64",) and name != "jaccard"
                else ()
            ),
        ))),
        graph_constraint_messages=GRAPH_CONSTRAINT_MESSAGES.get(name, {}),
        graph_constraint_phases={
            constraint: GRAPH_CONSTRAINT_PHASES.get(name, {}).get(constraint, "post-node-ids")
            for constraint in GRAPH_CONSTRAINTS.get(name, ())
        },
        allowed_params=(PARAMETER_ALLOWLISTS[name]["allowed"] if name in PARAMETER_ALLOWLISTS else None),
        unsupported_params_error_message=(
            PARAMETER_ALLOWLISTS[name]["message"] if name in PARAMETER_ALLOWLISTS else None
        ),
        unsupported_params_phase=(
            PARAMETER_ALLOWLISTS[name]["phase"] if name in PARAMETER_ALLOWLISTS else None
        ),
        unsupported_params_before_validation=(
            PARAMETER_ALLOWLISTS[name].get("before_validation", False) if name in PARAMETER_ALLOWLISTS else False
        ),
    )
    for name, kind, handler, columns, types, weight, directedness in _ROWS
}

GRAPH_ALGORITHMS = {name for name, spec in GRAPHBLAS_ALGORITHM_SPECS.items() if spec.row_kind == "graph_only"}
EDGE_ALGORITHMS = {name for name, spec in GRAPHBLAS_ALGORITHM_SPECS.items() if spec.row_kind == "edge"}
NODE_ALGORITHMS = set(GRAPHBLAS_ALGORITHM_SPECS) - GRAPH_ALGORITHMS - EDGE_ALGORITHMS
NODE_OUTPUTS = {
    name: (spec.output_types[0], spec.output_columns[0])
    for name, spec in GRAPHBLAS_ALGORITHM_SPECS.items()
    if spec.row_kind == "node" and spec.handler_family == "algorithm" and len(spec.output_types) == 1
}
PAIR_INT_OUTPUTS = {
    name: spec.output_columns[0] for name, spec in GRAPHBLAS_ALGORITHM_SPECS.items()
    if spec.row_kind == "edge" and spec.handler_family == "algorithm" and spec.output_types == ("int64",)
}
PAIR_FLOAT_OUTPUTS = {
    name: spec.output_columns[0] for name, spec in GRAPHBLAS_ALGORITHM_SPECS.items()
    if spec.row_kind == "edge" and spec.handler_family == "algorithm" and spec.output_types == ("float64",)
}
NODE_MULTI_OUTPUTS = {
    name: spec.output_columns for name, spec in GRAPHBLAS_ALGORITHM_SPECS.items()
    if spec.handler_family == "node_multi"
}
PAIR_MULTI_OUTPUTS = {
    name: spec.output_columns for name, spec in GRAPHBLAS_ALGORITHM_SPECS.items()
    if spec.handler_family == "edge_multi"
}
SCALAR_FLOAT_OUTPUTS = {
    name: spec.output_columns[0] for name, spec in GRAPHBLAS_ALGORITHM_SPECS.items()
    if spec.handler_family == "scalar_float"
}
SCALAR_INT_OUTPUTS = {
    name: spec.output_columns[0] for name, spec in GRAPHBLAS_ALGORITHM_SPECS.items()
    if spec.handler_family == "scalar_int"
}
SCALAR_BOOL_OUTPUTS = {
    name: spec.output_columns[0] for name, spec in GRAPHBLAS_ALGORITHM_SPECS.items()
    if spec.handler_family == "scalar_bool"
}
ALGORITHM_COLUMNS = {
    name: (spec.output_columns[0] if len(spec.output_columns) == 1 else "")
    for name, spec in GRAPHBLAS_ALGORITHM_SPECS.items()
}
COMPUTE_ALGS = tuple(GRAPHBLAS_ALGORITHM_SPECS)
UNDIRECTED_DEFAULT_ALGORITHMS = {
    name for name, spec in GRAPHBLAS_ALGORITHM_SPECS.items()
    if spec.directedness == "undirected-default"
}
ALGORITHM_OUTPUT_TYPES = {
    name: (spec.output_types[0] if len(spec.output_types) == 1 else "multi")
    for name, spec in GRAPHBLAS_ALGORITHM_SPECS.items()
    if spec.output_types
}
for _name, _spec in GRAPHBLAS_ALGORITHM_SPECS.items():
    if _spec.handler_family == "node_multi":
        ALGORITHM_OUTPUT_TYPES[_name] = "float64"


def algorithm_result_kind(algorithm: str) -> Literal["edge", "graph_only", "node"]:
    spec = GRAPHBLAS_ALGORITHM_SPECS.get(algorithm)
    if spec is None:
        raise KeyError(f"Unknown GraphBLAS algorithm: {algorithm}")
    if spec.row_kind in {"graph_only", "edge"}:
        return spec.row_kind  # type: ignore[return-value]
    return "node"


def algorithm_output_columns(algorithm: str, out_col: Optional[str] = None) -> Tuple[str, ...]:
    """Return result value columns, honoring the single-column output override."""
    algorithm_result_kind(algorithm)
    spec = GRAPHBLAS_ALGORITHM_SPECS[algorithm]
    if spec.row_kind == "graph_only" or algorithm == "edge_boundary":
        return ()
    if len(spec.output_columns) > 1:
        if out_col is not None:
            raise ValueError(f"{algorithm} produces multiple columns and rejects out_col")
        return spec.output_columns
    default = spec.output_columns[0] if spec.output_columns else algorithm
    return (out_col or default,)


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
    spec = GRAPHBLAS_ALGORITHM_SPECS[algorithm]
    types = {column: kind for column, kind in zip(columns, spec.output_types)}
    if algorithm in NODE_MULTI_OUTPUTS:
        types = {column: "float64" for column in columns}
    if algorithm in SCALAR_FLOAT_OUTPUTS or algorithm in SCALAR_INT_OUTPUTS or algorithm in SCALAR_BOOL_OUTPUTS:
        types["__graph_metric__"] = "string"
    return types
