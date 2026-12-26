"""Optional SciPy sparse graph algorithms and graph conversion."""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from graphistry.Plottable import Plottable

from ._centrality import (
    run_degree_centrality,
    run_iterative_centrality,
    run_pagerank,
)
from ._conversion import WeightInput, _to_scipy_with_data, to_coo, to_csr, to_scipy
from ._paths import run_path_graph_algorithm, run_shortest_path_algorithm
from ._structure import (
    run_connected_components,
    run_minimum_spanning_tree,
    run_structure_algorithm,
)
from ._traversal import run_traversal


compute_algs = (
    "pagerank",
    "personalized_pagerank",
    "shortest_path",
    "dijkstra",
    "bellman_ford",
    "johnson",
    "floyd_warshall",
    "yen",
    "reconstruct_path",
    "construct_dist_matrix",
    "maximum_flow",
    "laplacian",
    "maximum_bipartite_matching",
    "min_weight_full_bipartite_matching",
    "structural_rank",
    "connected_components",
    "strongly_connected_components",
    "breadth_first_order",
    "breadth_first_tree",
    "depth_first_order",
    "depth_first_tree",
    "reverse_cuthill_mckee",
    "degree_centrality",
    "in_degree_centrality",
    "out_degree_centrality",
    "eigenvector_centrality",
    "katz_centrality",
    "minimum_spanning_tree",
)

_OUTPUT_COLUMNS = {
    "pagerank": "pagerank",
    "personalized_pagerank": "personalized_pagerank",
    "shortest_path": "distance",
    "dijkstra": "distance",
    "bellman_ford": "distance",
    "johnson": "distance",
    "floyd_warshall": "distance",
    "yen": "",
    "reconstruct_path": "",
    "construct_dist_matrix": "",
    "maximum_flow": "",
    "laplacian": "",
    "maximum_bipartite_matching": "",
    "min_weight_full_bipartite_matching": "",
    "structural_rank": "structural_rank",
    "connected_components": "labels",
    "strongly_connected_components": "labels",
    "breadth_first_order": "order",
    "depth_first_order": "order",
    "breadth_first_tree": "",
    "depth_first_tree": "",
    "reverse_cuthill_mckee": "order",
    "degree_centrality": "degree_centrality",
    "in_degree_centrality": "in_degree_centrality",
    "out_degree_centrality": "out_degree_centrality",
    "eigenvector_centrality": "eigenvector_centrality",
    "katz_centrality": "katz_centrality",
    "minimum_spanning_tree": "",
}


def compute_scipy(
    self: Plottable,
    alg: str = "pagerank",
    out_col: Optional[str] = None,
    directed: bool = True,
    damping: float = 0.85,
    max_iter: Optional[int] = None,
    tol: Optional[float] = None,
    weights: WeightInput = None,
    params: Optional[Mapping[str, object]] = None,
) -> Plottable:
    """Compute a SciPy sparse graph algorithm and return its graph result."""
    if alg not in compute_algs:
        raise ValueError(f"unsupported SciPy algorithm {alg!r}; choose one of {compute_algs!r}.")
    # None means omitted, so that a given keyword also reaches algorithms that read the option from params
    if alg in {"eigenvector_centrality", "katz_centrality"}:
        given: Dict[str, object] = {name: value for name, value in (("max_iter", max_iter), ("tol", tol)) if value is not None}
        if given:
            params = {**given, **(params or {})}
    max_iter = 100 if max_iter is None else max_iter
    tol = 1e-6 if tol is None else tol
    if alg in {"breadth_first_order", "breadth_first_tree", "depth_first_order", "depth_first_tree", "reverse_cuthill_mckee"}:
        return run_traversal(self, alg, out_col, directed, weights, params, _OUTPUT_COLUMNS)
    if alg == "minimum_spanning_tree":
        return run_minimum_spanning_tree(self, alg, out_col, directed, weights, params)
    if alg in {"yen", "reconstruct_path", "construct_dist_matrix"}:
        return run_path_graph_algorithm(self, alg, out_col, directed, weights, params)
    if alg in {"shortest_path", "dijkstra", "bellman_ford", "johnson", "floyd_warshall"}:
        return run_shortest_path_algorithm(self, alg, out_col, directed, weights, params, _OUTPUT_COLUMNS)
    if alg in {
        "maximum_flow",
        "laplacian",
        "maximum_bipartite_matching",
        "min_weight_full_bipartite_matching",
        "structural_rank",
    }:
        return run_structure_algorithm(self, alg, out_col, directed, weights, params)
    if alg in {"degree_centrality", "in_degree_centrality", "out_degree_centrality"}:
        return run_degree_centrality(self, alg, out_col, directed, weights, params, _OUTPUT_COLUMNS)
    if alg in {"eigenvector_centrality", "katz_centrality"}:
        return run_iterative_centrality(self, alg, out_col, directed, weights, params, _OUTPUT_COLUMNS)
    if alg in {"connected_components", "strongly_connected_components"}:
        return run_connected_components(self, alg, out_col, directed, weights, params, _OUTPUT_COLUMNS)
    return run_pagerank(self, alg, out_col, directed, damping, max_iter, tol, weights, params, _OUTPUT_COLUMNS)
