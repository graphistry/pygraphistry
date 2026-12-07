"""Algorithm-family validation for NetworKit procedures."""

from __future__ import annotations

from typing import Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from graphistry.compute.typing import ArrowConvertibleSeries
from graphistry.plugins.networkit._options import OptionValue, _option_bool, _option_float, _option_int


def validate_networkit_algorithm_options(
    alg: str,
    out_col: Optional[str],
    directed: bool,
    weights: Optional[Union[str, Sequence[float], np.ndarray, pd.Series, ArrowConvertibleSeries]],
    damping: float,
    tol: float,
    max_iter: Optional[int],
    k: Optional[int],
    normalized: bool,
    params: Optional[Mapping[str, OptionValue]],
) -> None:
    if alg == "estimate_betweenness":
        options = params or {}
        default_samples = 100 if params is None else 0
        if _option_int(options, "nSamples", default_samples) <= 0:
            raise ValueError("NetworKit estimate_betweenness nSamples must be a positive integer.")
        if not isinstance(options.get("normalized", False), bool):
            raise ValueError("NetworKit estimate_betweenness normalized must be a bool.")
        if not isinstance(options.get("parallel", False), bool):
            raise ValueError("NetworKit estimate_betweenness parallel must be a bool.")
    if alg == "approx_closeness":
        options = params or {}
        n_samples = options.get("nSamples", 64)
        epsilon = options.get("epsilon", 0.1)
        param_normalized = options.get("normalized", normalized)
        if not isinstance(n_samples, int) or isinstance(n_samples, bool) or n_samples <= 0:
            raise ValueError("NetworKit approx_closeness nSamples must be a positive integer.")
        if not isinstance(epsilon, (int, float)) or isinstance(epsilon, bool) or not np.isfinite(epsilon) or not 0 <= epsilon < 1:
            raise ValueError("NetworKit approx_closeness epsilon must be finite and in [0, 1).")
        if not isinstance(param_normalized, bool):
            raise ValueError("NetworKit approx_closeness normalized must be a bool.")
        if weights is not None:
            raise ValueError("NetworKit approx_closeness is unweighted; pass weights=None.")
    if alg == "estimate_betweenness" and weights is not None:
        raise ValueError("NetworKit estimate_betweenness is unweighted; pass weights=None.")
    if alg == "approx_electrical_closeness":
        options = params or {}
        epsilon = options.get("epsilon", 0.1)
        kappa = options.get("kappa", 0.3)
        for name, value in (("epsilon", epsilon), ("kappa", kappa)):
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"NetworKit approx_electrical_closeness {name} must be positive and finite.")
        if directed:
            raise ValueError("NetworKit approx_electrical_closeness requires directed=False.")
        if weights is not None:
            raise ValueError("NetworKit approx_electrical_closeness is unweighted; pass weights=None.")
    if alg == "forest_centrality":
        options = params or {}
        eps = options.get("eps", 0.1)
        kappa = options.get("kappa", 0.3)
        for name, value in (("eps", eps), ("kappa", kappa)):
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"NetworKit forest_centrality {name} must be positive and finite.")
        if directed:
            raise ValueError("NetworKit forest_centrality requires directed=False.")
        if weights is not None:
            raise ValueError("NetworKit forest_centrality is unweighted; pass weights=None.")
    if alg == "cut_clustering":
        alpha = (params or {}).get("alpha")
        if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("NetworKit cut_clustering alpha must be positive and finite.")
        if directed:
            raise ValueError("NetworKit cut_clustering requires directed=False.")
        if weights is not None:
            raise ValueError("NetworKit cut_clustering is unweighted; pass weights=None.")
    if alg in {"scipy_pagerank", "scipy_eigenvector_centrality"} and weights is not None:
        raise ValueError(f"NetworKit {alg} is unweighted; pass weights=None.")
    if alg == "scipy_pagerank":
        options = params or {}
        damp = options.get("damp", 0.95)
        if not isinstance(damp, (int, float)) or isinstance(damp, bool) or not np.isfinite(damp) or not 0 <= damp < 1:
            raise ValueError("NetworKit scipy_pagerank damp must be finite and in [0, 1).")
        _option_bool(options, "normalized", False)
    if alg == "scipy_eigenvector_centrality":
        _option_bool(params or {}, "normalized", False)
        if directed:
            raise ValueError("NetworKit scipy_eigenvector_centrality requires directed=False.")
    if alg in {"spanning_edge_centrality", "approx_spanning_edge_centrality"}:
        if directed:
            raise ValueError(f"NetworKit {alg} requires directed=False.")
        if weights is not None:
            raise ValueError(f"NetworKit {alg} is unweighted; pass weights=None.")
        tolerance_option = "tol" if alg == "spanning_edge_centrality" else "eps"
        tolerance = _option_float(params or {}, tolerance_option, 0.1)
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError(f"NetworKit {alg} {tolerance_option} must be positive and finite.")
    if alg == "articulation_points":
        if directed:
            raise ValueError("NetworKit articulation_points requires directed=False.")
        if weights is not None:
            raise ValueError("NetworKit articulation_points is unweighted; pass weights=None.")
    if alg == "louvain_map_equation":
        options = params or {}
        if not isinstance(options.get("hierarchical", False), bool):
            raise ValueError("NetworKit louvain_map_equation hierarchical must be a bool.")
        if _option_int(options, "maxIterations", 32) <= 0:
            raise ValueError("NetworKit louvain_map_equation maxIterations must be positive.")
        strategy = options.get("parallelizationStrategy", "relaxmap")
        if not isinstance(strategy, str) or strategy not in {"relaxmap", "synchronous", "none"}:
            raise ValueError(
                "NetworKit louvain_map_equation parallelizationStrategy must be 'relaxmap', 'synchronous', or 'none'."
            )
    if alg == "spectral_coloring":
        if directed:
            raise ValueError("NetworKit spectral_coloring requires directed=False.")
        if weights is not None:
            raise ValueError("NetworKit spectral_coloring is unweighted; pass weights=None.")
    if alg == "approx_betweenness":
        options = params or {}
        epsilon = options.get("epsilon", 0.01)
        delta = options.get("delta", 0.1)
        universal_constant = options.get("universalConstant", 1.0)
        for name, value in (("epsilon", epsilon), ("delta", delta)):
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not np.isfinite(value) or not 0 < value < 1:
                raise ValueError(f"NetworKit approx_betweenness {name} must be finite and in (0, 1).")
        if not isinstance(universal_constant, (int, float)) or isinstance(universal_constant, bool) or not np.isfinite(universal_constant) or universal_constant <= 0:
            raise ValueError("NetworKit approx_betweenness universalConstant must be positive and finite.")
        if directed:
            raise ValueError("NetworKit approx_betweenness requires directed=False.")
        if weights is not None:
            raise ValueError("NetworKit approx_betweenness is unweighted; pass weights=None.")
    if alg == "kadabra_betweenness":
        options = params or {}
        err = options.get("err", 0.01)
        delta = options.get("delta", 0.1)
        deterministic = options.get("deterministic", False)
        path_count = options.get("k", 0)
        union_sample = options.get("unionSample", 0)
        start_factor = options.get("startFactor", 100)
        for name, value in (("err", err), ("delta", delta)):
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not np.isfinite(value) or not 0 < value < 1:
                raise ValueError(f"NetworKit kadabra_betweenness {name} must be finite and in (0, 1).")
        if not isinstance(deterministic, bool):
            raise ValueError("NetworKit kadabra_betweenness deterministic must be a bool.")
        if not isinstance(path_count, int) or isinstance(path_count, bool) or path_count != 0:
            raise ValueError("NetworKit kadabra_betweenness currently supports k=0 to return node scores.")
        if not isinstance(union_sample, int) or isinstance(union_sample, bool) or union_sample < 0:
            raise ValueError("NetworKit kadabra_betweenness unionSample must be a non-negative integer.")
        if not isinstance(start_factor, int) or isinstance(start_factor, bool) or start_factor <= 0:
            raise ValueError("NetworKit kadabra_betweenness startFactor must be a positive integer.")
        if weights is not None:
            raise ValueError("NetworKit kadabra_betweenness is unweighted; pass weights=None.")
    if alg == "local_partition_coverage":
        options = params or {}
        partition_values = options.get("partition")
        partition_labels: Sequence[float]
        if isinstance(partition_values, list):
            partition_labels = partition_values
        elif isinstance(partition_values, tuple):
            partition_labels = partition_values
        else:
            raise ValueError("NetworKit local_partition_coverage requires params.partition as integer labels in dense node order.")
        if any(not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)) or value < 0 for value in partition_labels):
            raise ValueError("NetworKit local_partition_coverage partition labels must be non-negative integers.")
        if weights is not None:
            raise ValueError("NetworKit local_partition_coverage is unweighted; pass weights=None.")
    if alg == "stable_partition_nodes":
        labels = (params or {}).get("partition")
        if not isinstance(labels, (list, tuple)) or any(
            not isinstance(value, (int, np.integer))
            or isinstance(value, (bool, np.bool_))
            or value < 0
            for value in labels
        ):
            raise ValueError("NetworKit stable_partition_nodes requires params.partition as non-negative integer labels in dense node order.")
        if directed:
            raise ValueError("NetworKit stable_partition_nodes requires directed=False.")
        if weights is not None:
            raise ValueError("NetworKit stable_partition_nodes is unweighted; pass weights=None.")
    if alg == "permanence_centrality":
        options = params or {}
        partition_values = options.get("partition")
        if not isinstance(partition_values, (list, tuple)):
            raise ValueError("NetworKit permanence_centrality requires params.partition as integer labels in dense node order.")
        if any(not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)) or value < 0 for value in partition_values):
            raise ValueError("NetworKit permanence_centrality partition labels must be non-negative integers.")
        if directed:
            raise ValueError("NetworKit permanence_centrality requires directed=False.")
        if weights is not None:
            raise ValueError("NetworKit permanence_centrality is unweighted; pass weights=None.")
    if alg == "approx_group_betweenness":
        options = params or {}
        group_size = options.get("groupSize", 1)
        epsilon = options.get("epsilon", 0.1)
        if not isinstance(group_size, int) or isinstance(group_size, bool) or group_size <= 0:
            raise ValueError("NetworKit approx_group_betweenness groupSize must be a positive integer.")
        if not isinstance(epsilon, (int, float)) or isinstance(epsilon, bool) or not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("NetworKit approx_group_betweenness epsilon must be positive and finite.")
        if directed:
            raise ValueError("NetworKit approx_group_betweenness requires directed=False.")
        if weights is not None:
            raise ValueError("NetworKit approx_group_betweenness is unweighted; pass weights=None.")
    if alg == "gedwalk":
        options = params or {}
        group_size = _option_int(options, "k", 1)
        epsilon = _option_float(options, "epsilon", 0.1)
        alpha = _option_float(options, "alpha", -1.0)
        spectral_delta = _option_float(options, "spectralDelta", 0.5)
        if group_size <= 0:
            raise ValueError("NetworKit gedwalk k must be a positive integer.")
        if not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("NetworKit gedwalk epsilon must be positive and finite.")
        if not np.isfinite(alpha):
            raise ValueError("NetworKit gedwalk alpha must be finite.")
        if not np.isfinite(spectral_delta) or not 0 < spectral_delta < 1:
            raise ValueError("NetworKit gedwalk spectralDelta must be finite and between 0 and 1.")
        bound_strategy = options.get("bs", "geometric")
        greedy_strategy = options.get("gs", "lazy")
        if not isinstance(bound_strategy, str) or bound_strategy not in {"no", "spectral", "geometric", "adaptive_geometric"}:
            raise ValueError("NetworKit gedwalk bs must be no, spectral, geometric, or adaptive_geometric.")
        if not isinstance(greedy_strategy, str) or greedy_strategy not in {"lazy", "stochastic"}:
            raise ValueError("NetworKit gedwalk gs must be lazy or stochastic.")
        if directed:
            raise ValueError("NetworKit gedwalk requires directed=False.")
        if weights is not None:
            raise ValueError("NetworKit gedwalk is unweighted; pass weights=None.")
    if alg == "approximate_pagerank":
        options = params or {}
        seed_value = options.get("seed")
        seed_values: list[object]
        if isinstance(seed_value, (int, np.integer)) and not isinstance(seed_value, (bool, np.bool_)):
            seed_values = [seed_value]
        elif isinstance(seed_value, (list, tuple, np.ndarray)):
            seed_values = list(seed_value)
        else:
            raise ValueError("NetworKit approximate_pagerank requires params.seed as a public node ID or non-empty sequence of public node IDs.")
        if not seed_values:
            raise ValueError("NetworKit approximate_pagerank requires at least one public seed node ID.")
        alpha = _option_float(options, "alpha", 0.98)
        epsilon = _option_float(options, "epsilon", 1e-4)
        if not np.isfinite(alpha) or not 0 < alpha < 1:
            raise ValueError("NetworKit approximate_pagerank alpha must be finite and between 0 and 1.")
        if not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("NetworKit approximate_pagerank epsilon must be positive and finite.")
        if weights is not None:
            raise ValueError("NetworKit approximate_pagerank is unweighted; pass weights=None.")
    selective_community_algorithms = {
        "clique_detect", "gce", "lfm_local", "local_t",
        "local_tightness_expansion", "page_rank_nibble", "tce", "two_phase_l",
    }
    if alg in selective_community_algorithms:
        options = params or {}
        seed = options.get("seed")
        if not (
            (isinstance(seed, (int, np.integer)) and not isinstance(seed, (bool, np.bool_)))
            or (isinstance(seed, (list, tuple, np.ndarray)) and len(seed) > 0)
        ):
            raise ValueError(f"NetworKit {alg} requires params.seed as a public node ID or non-empty sequence of public node IDs.")
        if directed:
            raise ValueError(f"NetworKit {alg} requires directed=False.")
        if alg in {"gce", "lfm_local", "local_t", "page_rank_nibble", "tce", "two_phase_l"} and weights is not None:
            raise ValueError(f"NetworKit {alg} is unweighted; pass weights=None.")
        if alg == "gce":
            quality = options.get("Q", "M")
            if not isinstance(quality, str) or quality not in {"M", "L"}:
                raise ValueError("NetworKit gce Q must be 'M' or 'L'.")
        if alg in {"lfm_local", "local_tightness_expansion"}:
            alpha = _option_float(options, "alpha", 1.0)
            if not np.isfinite(alpha) or alpha <= 0:
                raise ValueError(f"NetworKit {alg} alpha must be positive and finite.")
        if alg == "page_rank_nibble":
            alpha = _option_float(options, "alpha", 0.15)
            epsilon = _option_float(options, "epsilon", 1e-4)
            if not np.isfinite(alpha) or not 0 < alpha < 1:
                raise ValueError("NetworKit page_rank_nibble alpha must be finite and between 0 and 1.")
            if not np.isfinite(epsilon) or epsilon <= 0:
                raise ValueError("NetworKit page_rank_nibble epsilon must be positive and finite.")
        if alg == "tce":
            _option_bool(options, "refine", True)
            _option_bool(options, "useJaccard", False)
    if alg == "group_degree":
        options = params or {}
        group_size = options.get("k", 1)
        count_group_nodes = options.get("countGroupNodes", True)
        if not isinstance(group_size, int) or isinstance(group_size, bool) or group_size <= 0:
            raise ValueError("NetworKit group_degree k must be a positive integer.")
        if not isinstance(count_group_nodes, bool):
            raise ValueError("NetworKit group_degree countGroupNodes must be a bool.")
        if directed:
            raise ValueError("NetworKit group_degree requires directed=False.")
        if weights is not None:
            raise ValueError("NetworKit group_degree is unweighted; pass weights=None.")
    if alg == "group_harmonic_closeness":
        group_size = (params or {}).get("k", 1)
        if not isinstance(group_size, int) or isinstance(group_size, bool) or group_size <= 0:
            raise ValueError("NetworKit group_harmonic_closeness k must be a positive integer.")
        if weights is not None:
            raise ValueError("NetworKit group_harmonic_closeness is unweighted; pass weights=None.")
    if alg == "group_closeness":
        options = params or {}
        group_size = _option_int(options, "k", 1)
        horizon = _option_int(options, "H", 0)
        if group_size <= 0:
            raise ValueError("NetworKit group_closeness k must be a positive integer.")
        if horizon < 0:
            raise ValueError("NetworKit group_closeness H must be a non-negative integer.")
        if weights is not None:
            raise ValueError("NetworKit group_closeness is unweighted; pass weights=None.")
    if alg == "group_closeness_grow_shrink":
        options = params or {}
        initial_group = options.get("group")
        if not isinstance(initial_group, (list, tuple, np.ndarray)) or len(initial_group) == 0:
            raise ValueError("NetworKit group_closeness_grow_shrink requires a non-empty params.group of public node IDs.")
        if not isinstance(options.get("extended", False), bool):
            raise ValueError("NetworKit group_closeness_grow_shrink extended must be a bool.")
        insertions = _option_int(options, "insertions", 0)
        if insertions < 0:
            raise ValueError("NetworKit group_closeness_grow_shrink insertions must be non-negative.")
        if directed:
            raise ValueError("NetworKit group_closeness_grow_shrink requires directed=False.")
        if weights is not None:
            raise ValueError("NetworKit group_closeness_grow_shrink is unweighted; pass weights=None.")
    if alg == "group_closeness_local_swaps":
        options = params or {}
        initial_group = options.get("group")
        if not isinstance(initial_group, (list, tuple, np.ndarray)) or len(initial_group) == 0:
            raise ValueError("NetworKit group_closeness_local_swaps requires a non-empty params.group of public node IDs.")
        if _option_int(options, "maxSwaps", 0) < 0:
            raise ValueError("NetworKit group_closeness_local_swaps maxSwaps must be non-negative.")
        if directed:
            raise ValueError("NetworKit group_closeness_local_swaps requires directed=False.")
        if weights is not None:
            raise ValueError("NetworKit group_closeness_local_swaps is unweighted; pass weights=None.")
    if alg == "group_closeness_local_search":
        options = params or {}
        initial_group = options.get("group")
        if not isinstance(initial_group, (list, tuple, np.ndarray)) or len(initial_group) == 0:
            raise ValueError("NetworKit group_closeness_local_search requires a non-empty params.group of public node IDs.")
        if _option_int(options, "maxIterations", 0) <= 0:
            raise ValueError("NetworKit group_closeness_local_search maxIterations must be positive.")
        if not isinstance(options.get("runGrowShrink", False), bool):
            raise ValueError("NetworKit group_closeness_local_search runGrowShrink must be a bool.")
        if directed:
            raise ValueError("NetworKit group_closeness_local_search requires directed=False.")
        if weights is not None:
            raise ValueError("NetworKit group_closeness_local_search is unweighted; pass weights=None.")
    if alg == "top_closeness":
        options = params or {}
        group_size = options.get("k", 1)
        for name in ("first_heu", "sec_heu"):
            if not isinstance(options.get(name, True), bool):
                raise ValueError(f"NetworKit top_closeness {name} must be a bool.")
        if not isinstance(group_size, int) or isinstance(group_size, bool) or group_size <= 0:
            raise ValueError("NetworKit top_closeness k must be a positive integer.")
        if weights is not None:
            raise ValueError("NetworKit top_closeness is unweighted; pass weights=None.")
    if alg == "top_harmonic_closeness":
        options = params or {}
        group_size = options.get("k", 1)
        if not isinstance(options.get("useNBbound", False), bool):
            raise ValueError("NetworKit top_harmonic_closeness useNBbound must be a bool.")
        if not isinstance(group_size, int) or isinstance(group_size, bool) or group_size <= 0:
            raise ValueError("NetworKit top_harmonic_closeness k must be a positive integer.")
        if weights is not None:
            raise ValueError("NetworKit top_harmonic_closeness is unweighted; pass weights=None.")
    if alg in {"reachable_nodes", "reachable_nodes_lower_bound", "reachable_nodes_upper_bound"} and weights is not None:
        raise ValueError(f"NetworKit {alg} is unweighted; pass weights=None.")
    if alg == "independent_set":
        if directed:
            raise ValueError("NetworKit independent_set requires directed=False.")
        if weights is not None:
            raise ValueError("NetworKit independent_set is unweighted; pass weights=None.")
    if alg == "k_path_centrality":
        options = params or {}
        alpha = options.get("alpha", 0.2)
        path_length = options.get("k", 0)
        if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not np.isfinite(alpha) or not -0.5 <= alpha <= 0.5:
            raise ValueError("NetworKit k_path_centrality alpha must be finite and in [-0.5, 0.5].")
        if not isinstance(path_length, int) or isinstance(path_length, bool) or path_length < 0:
            raise ValueError("NetworKit k_path_centrality k must be a non-negative integer.")
        if weights is not None:
            raise ValueError("NetworKit k_path_centrality is unweighted; pass weights=None.")
    if alg == "spectral_partitioner":
        options = params or {}
        count = options.get("count", 2)
        balances = options.get("balances", True)
        if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
            raise ValueError("NetworKit spectral_partitioner count must be a positive integer.")
        if not isinstance(balances, bool):
            raise ValueError("NetworKit spectral_partitioner balances must be a bool.")
        if directed:
            raise ValueError("NetworKit spectral_partitioner requires directed=False.")
        if weights is not None:
            raise ValueError("NetworKit spectral_partitioner is unweighted; pass weights=None.")
    if alg in {"bfs", "reverse_bfs", "dijkstra"} and (
        params is None or "source" not in params
    ):
        raise ValueError(f"NetworKit {alg} requires params.source with a public node ID.")
    if alg == "eigenvector_centrality" and (
        not isinstance(tol, (int, float))
        or isinstance(tol, bool)
        or not np.isfinite(tol)
        or tol <= 0
    ):
        raise ValueError("NetworKit eigenvector centrality tol must be positive and finite.")
    if alg == "katz_centrality" and params is not None:
        alpha = params.get("alpha", 0.0)
        beta = params.get("beta", 0.1)
        katz_tol = params.get("tol", 1e-8)
        if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not np.isfinite(alpha) or alpha < 0:
            raise ValueError("NetworKit Katz alpha must be finite and non-negative.")
        if not isinstance(beta, (int, float)) or isinstance(beta, bool) or not np.isfinite(beta):
            raise ValueError("NetworKit Katz beta must be finite.")
        if not isinstance(katz_tol, (int, float)) or isinstance(katz_tol, bool) or not np.isfinite(katz_tol) or katz_tol <= 0:
            raise ValueError("NetworKit Katz tol must be positive and finite.")
    if alg == "parallel_leiden":
        options = params or {}
        randomize = options.get("randomize", False)
        iterations = options.get("iterations", 3)
        gamma = options.get("gamma", 1.0)
        if not isinstance(randomize, bool):
            raise ValueError("NetworKit parallel_leiden randomize must be a bool.")
        if not isinstance(iterations, int) or isinstance(iterations, bool) or iterations <= 0:
            raise ValueError("NetworKit parallel_leiden iterations must be a positive integer.")
        if not isinstance(gamma, (int, float)) or isinstance(gamma, bool) or not np.isfinite(gamma) or gamma < 0:
            raise ValueError("NetworKit parallel_leiden gamma must be finite and non-negative.")
    if alg == "label_propagation":
        options = params or {}
        max_iterations = options.get("maxIterations")
        update_threshold = options.get("updateThreshold")
        if max_iterations is not None and (
            not isinstance(max_iterations, int) or isinstance(max_iterations, bool) or max_iterations <= 0
        ):
            raise ValueError("NetworKit label_propagation maxIterations must be a positive integer or None.")
        if update_threshold is not None and (
            not isinstance(update_threshold, int) or isinstance(update_threshold, bool) or update_threshold < 0
        ):
            raise ValueError("NetworKit label_propagation updateThreshold must be a non-negative integer or None.")
    if not isinstance(out_col, (str, type(None))) or out_col == "":
        raise ValueError(f"NetworKit {alg} out_col must be a non-empty string or None; choose a separate output column name.")
    if not isinstance(directed, bool):
        raise ValueError("NetworKit directed must be a bool; pass True or False.")
    if alg == "pagerank":
        if not isinstance(damping, (int, float)) or isinstance(damping, bool) or not 0 <= damping <= 1:
            raise ValueError("NetworKit PageRank damping must be between 0 and 1; pass a value in that range.")
        if not isinstance(tol, (int, float)) or isinstance(tol, bool) or not np.isfinite(tol) or tol <= 0:
            raise ValueError("NetworKit PageRank tol must be positive and finite; pass a finite value greater than zero.")
        if max_iter is not None and (not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter <= 0):
            raise ValueError("NetworKit PageRank max_iter must be a positive integer or None; pass a positive count or None.")
    if alg == "betweenness":
        if k is not None and (not isinstance(k, int) or isinstance(k, bool) or k <= 0):
            raise ValueError("NetworKit betweenness k must be a positive integer; increase it or omit it for exact betweenness.")
        if not isinstance(normalized, bool):
            raise ValueError("NetworKit betweenness normalized must be a bool; pass True or False.")
    if alg == "degree_centrality" and not isinstance(normalized, bool):
        raise ValueError("NetworKit degree_centrality normalized must be a bool; pass True or False.")
    if alg == "triangles" and (directed or weights is not None):
        raise ValueError("NetworKit triangles require directed=False and weights=None; use undirected unweighted input or choose a different algorithm.")
    if alg == "louvain" and directed:
        raise ValueError("NetworKit Louvain requires directed=False; pass directed=False for community detection.")
    if alg == "parallel_leiden" and directed:
        raise ValueError("NetworKit parallel_leiden requires directed=False; pass an undirected graph.")
    if alg == "label_propagation" and directed:
        raise ValueError("NetworKit label_propagation requires directed=False; pass an undirected graph.")
    if alg in {"parallel_connected_components", "local_clustering_coefficient"} and directed:
        raise ValueError(f"NetworKit {alg} requires directed=False; pass an undirected graph.")
    if alg == "connected_components" and directed:
        raise ValueError("NetworKit connected_components requires directed=False; use an undirected graph.")
    if alg in {"connected_components", "degree_centrality", "core_number", "normalized_core_number", "closeness", "harmonic_closeness", "weakly_connected_components", "strongly_connected_components", "eigenvector_centrality", "katz_centrality", "label_propagation", "parallel_connected_components", "local_clustering_coefficient", "sfigality", "laplacian_centrality", "local_square_clustering_coefficient", "scipy_pagerank", "scipy_eigenvector_centrality"} and weights is not None:
        raise ValueError(f"NetworKit {alg} does not support edge weights; pass weights=None.")
    if alg in {"core_number", "normalized_core_number"} and directed:
        raise ValueError(f"NetworKit {alg} requires directed=False; pass an undirected graph.")
    if alg == "bfs" and (params is None or "source" not in params):
        raise ValueError("NetworKit bfs requires params.source to name a node in the graph.")
    if alg == "bfs" and weights is not None:
        raise ValueError("NetworKit bfs is unweighted; pass weights=None.")
    if alg == "dijkstra" and (params is None or "source" not in params):
        raise ValueError("NetworKit dijkstra requires params.source to name a node in the graph.")
    if alg == "topological_sort" and weights is not None:
        raise ValueError("NetworKit topological_sort does not use edge weights; pass weights=None.")
    if alg == "sfigality" and directed:
        raise ValueError("NetworKit sfigality requires directed=False; pass an undirected graph.")
    if alg == "laplacian_centrality" and directed:
        raise ValueError("NetworKit laplacian_centrality requires directed=False; pass an undirected graph.")
    if alg == "laplacian_centrality" and not isinstance(normalized, bool):
        raise ValueError("NetworKit laplacian_centrality normalized must be a bool; pass True or False.")
    if alg == "local_square_clustering_coefficient" and directed:
        raise ValueError("NetworKit local_square_clustering_coefficient requires directed=False; pass an undirected graph.")

