"""Optional upstream NetworKit graph conversion and algorithms."""

from __future__ import annotations

import types
from typing import TYPE_CHECKING, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from graphistry.utils._output_column import resolve_output_column
from graphistry.Engine import assign_columns
from graphistry.compute.typing import ArrowConvertibleSeries
from graphistry.Plottable import Plottable
from graphistry.plugins._cpu_graph_substrate import (
    DenseGraphInput,
    edge_multiplicity,
    guard_output_columns,
    prepare_dense_graph_input,
    simple_undirected_pairs,
    validate_nonnegative_finite_weights,
    _zip_equal,
)

if TYPE_CHECKING:
    from networkit import Graph  # type: ignore[import-not-found]

from graphistry.plugins.networkit._registry import (
    ALGORITHM_WEIGHT_MEANINGS,
    compute_algs,
)

if TYPE_CHECKING:
    from graphistry.compute.typing import SeriesT
    GraphSeries = Union[SeriesT, ArrowConvertibleSeries]

OptionValue = Union[str, int, float, bool, Sequence[float], np.ndarray, pd.Series, ArrowConvertibleSeries]


def _option_bool(options: Mapping[str, OptionValue], name: str, default: bool) -> bool:
    value = options.get(name, default)
    if not isinstance(value, bool):
        raise ValueError(f"NetworKit {name} must be a bool; pass True or False.")
    return value


def _option_int(options: Mapping[str, OptionValue], name: str, default: int) -> int:
    value = options.get(name, default)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"NetworKit {name} must be an integer.")
    return value


def _option_float(options: Mapping[str, OptionValue], name: str, default: float) -> float:
    value = options.get(name, default)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"NetworKit {name} must be a non-bool number.")
    return float(value)


def _option_optional_int(options: Mapping[str, OptionValue], name: str) -> Optional[int]:
    value = options.get(name)
    if value is not None and (not isinstance(value, int) or isinstance(value, bool)):
        raise ValueError(f"NetworKit {name} must be an integer or None.")
    return value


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
        pairs = np.unique(pairs, axis=0) if directed else simple_undirected_pairs(pairs)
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


def compute_networkit(
    self: Plottable,
    alg: str,
    out_col: Optional[str] = None,
    directed: Optional[bool] = None,
    weights: Optional[Union[str, Sequence[float], np.ndarray, "GraphSeries"]] = None,
    damping: float = 0.85,
    tol: float = 1e-9,
    max_iter: Optional[int] = None,
    k: Optional[int] = None,
    normalized: bool = False,
    params: Optional[Mapping[str, Union[str, int, float, bool, Sequence[float], np.ndarray, pd.Series, ArrowConvertibleSeries]]] = None,
) -> Plottable:
    """Compute NetworKit algorithms.

    Weighted betweenness keeps parallel edges as separate paths to match igraph.
    NetworKit's multiedge support is inconsistent; parity is pinned on upstream 11.3.
    """
    if alg not in compute_algs:
        raise ValueError(
            f"NetworKit supports {', '.join(compute_algs)}; choose one of those algorithms or another backend."
        )
    if directed is None:
        directed = alg not in {"louvain", "triangles", "connected_components", "core_number", "parallel_leiden", "label_propagation", "parallel_connected_components", "local_clustering_coefficient", "sfigality", "laplacian_centrality", "local_square_clustering_coefficient", "approx_closeness", "approx_electrical_closeness", "approx_betweenness", "independent_set", "spectral_partitioner", "permanence_centrality", "approx_group_betweenness", "group_degree", "group_closeness_grow_shrink", "group_closeness_local_swaps", "group_closeness_local_search"}
    if params is not None:
        supported = {
            "pagerank": {"weights", "damping", "tol", "max_iter"},
            "betweenness": {"weights", "k", "nSamples", "normalized"},
            "louvain": {"weights"},
            "triangles": set(),
            "connected_components": set(),
            "degree_centrality": {"normalized", "outDeg"},
            "core_number": set(),
            "closeness": {"normalized", "variant"},
            "harmonic_closeness": {"normalized"},
            "bfs": {"source"},
            "reverse_bfs": {"source"},
            "reachable_nodes": set(),
            "reachable_nodes_lower_bound": set(),
            "reachable_nodes_upper_bound": set(),
            "independent_set": set(),
            "k_path_centrality": {"alpha", "k"},
            "spectral_partitioner": {"count", "balances"},
            "weakly_connected_components": set(),
            "strongly_connected_components": set(),
            "eigenvector_centrality": {"tol"},
            "katz_centrality": {"alpha", "beta", "tol"},
            "parallel_leiden": {"randomize", "iterations", "gamma", "weights"},
            "label_propagation": {"maxIterations", "updateThreshold"},
            "parallel_connected_components": set(),
            "local_clustering_coefficient": set(),
            "dijkstra": {"source"},
            "topological_sort": set(),
            "sfigality": set(),
            "laplacian_centrality": {"normalized"},
            "local_square_clustering_coefficient": set(),
            "approx_closeness": {"nSamples", "epsilon", "normalized"},
            "approx_electrical_closeness": {"epsilon", "kappa"},
            "approx_betweenness": {"epsilon", "delta", "universalConstant"},
            "kadabra_betweenness": {"err", "delta", "deterministic", "k", "unionSample", "startFactor"},
            "local_partition_coverage": {"partition"},
            "permanence_centrality": {"partition"},
            "approx_group_betweenness": {"groupSize", "epsilon"},
            "group_degree": {"k", "countGroupNodes"},
            "group_harmonic_closeness": {"k"},
            "group_closeness": {"k", "H"},
            "group_closeness_grow_shrink": {"group", "extended", "insertions"},
            "group_closeness_local_swaps": {"group", "maxSwaps"},
            "group_closeness_local_search": {"group", "runGrowShrink", "maxIterations"},
            "top_closeness": {"k", "first_heu", "sec_heu"},
            "top_harmonic_closeness": {"k", "useNBbound"},
        }[alg]
        unsupported = set(params) - supported
        if unsupported:
            raise ValueError(f"unsupported NetworKit parameters for {alg}: {sorted(unsupported)}; use only the parameters documented for that algorithm.")
        param_weights = params.get("weights", weights)
        if param_weights is not None and not isinstance(
            param_weights,
            (str, list, tuple, np.ndarray, pd.Series, ArrowConvertibleSeries),
        ):
            raise ValueError("NetworKit weights must be an edge-column name or one value per edge; pass weights=None for unweighted computation.")
        weights = param_weights
        if alg == "pagerank":
            param_damping = params.get("damping", damping)
            param_tol = params.get("tol", tol)
            param_max_iter = params.get("max_iter", max_iter)
            if not isinstance(param_damping, (int, float)) or isinstance(param_damping, bool):
                raise ValueError("NetworKit PageRank damping must be a non-bool number; pass a value from 0 through 1.")
            if not isinstance(param_tol, (int, float)) or isinstance(param_tol, bool):
                raise ValueError("NetworKit PageRank tol must be a non-bool number; pass a positive finite tolerance.")
            if param_max_iter is not None and (
                not isinstance(param_max_iter, int) or isinstance(param_max_iter, bool)
            ):
                raise ValueError("NetworKit PageRank max_iter must be an integer or None; pass a positive count or None for the backend default.")
            damping, tol, max_iter = float(param_damping), float(param_tol), param_max_iter
        if alg == "betweenness":
            if "k" in params and "nSamples" in params:
                raise ValueError("NetworKit betweenness accepts one sampling argument; set k or nSamples, not both.")
            param_k = params.get("k", params.get("nSamples", k))
            param_normalized = params.get("normalized", normalized)
            if param_k is not None and (not isinstance(param_k, int) or isinstance(param_k, bool)):
                raise ValueError("NetworKit betweenness k must be an integer; pass a positive source count or omit it for exact betweenness.")
            if not isinstance(param_normalized, bool):
                raise ValueError("NetworKit betweenness normalized must be a bool; pass True or False.")
            k, normalized = param_k, param_normalized
        if alg == "degree_centrality":
            param_normalized = params.get("normalized", normalized)
            out_degree = params.get("outDeg", True)
            if not isinstance(param_normalized, bool) or not isinstance(out_degree, bool):
                raise ValueError("NetworKit degree centrality normalized and outDeg options must be bool values.")
            normalized = param_normalized
        if alg == "laplacian_centrality":
            param_normalized = params.get("normalized", normalized)
            if not isinstance(param_normalized, bool):
                raise ValueError("NetworKit laplacian_centrality normalized must be a bool; pass True or False.")
            normalized = param_normalized
        if alg in {"closeness", "harmonic_closeness"}:
            param_normalized = params.get("normalized", normalized)
            if not isinstance(param_normalized, bool):
                raise ValueError(f"NetworKit {alg} normalized must be a bool; pass True or False.")
            normalized = param_normalized
            if alg == "closeness" and params.get("variant", "generalized") not in {"generalized", "standard"}:
                raise ValueError("NetworKit closeness variant must be 'generalized' or 'standard'.")
        if alg == "eigenvector_centrality":
            param_tol = params.get("tol", tol)
            if (
                not isinstance(param_tol, (int, float))
                or isinstance(param_tol, bool)
                or not np.isfinite(param_tol)
                or param_tol <= 0
            ):
                raise ValueError("NetworKit eigenvector centrality tol must be positive and finite.")
            tol = float(param_tol)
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
            raise ValueError("NetworKit group_closeness_grow_shrink requires a non-empty params.group of dense node IDs.")
        if any(not isinstance(node, (int, np.integer)) or isinstance(node, (bool, np.bool_)) for node in initial_group):
            raise ValueError("NetworKit group_closeness_grow_shrink group must contain integer dense node IDs.")
        if len(set(int(node) for node in initial_group)) != len(initial_group):
            raise ValueError("NetworKit group_closeness_grow_shrink group must not contain duplicates.")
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
            raise ValueError("NetworKit group_closeness_local_swaps requires a non-empty params.group of dense node IDs.")
        if any(not isinstance(node, (int, np.integer)) or isinstance(node, (bool, np.bool_)) for node in initial_group):
            raise ValueError("NetworKit group_closeness_local_swaps group must contain integer dense node IDs.")
        if len(set(int(node) for node in initial_group)) != len(initial_group):
            raise ValueError("NetworKit group_closeness_local_swaps group must not contain duplicates.")
        if min(int(node) for node in initial_group) < 0:
            raise ValueError("NetworKit group_closeness_local_swaps group IDs must be non-negative.")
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
            raise ValueError("NetworKit group_closeness_local_search requires a non-empty params.group of dense node IDs.")
        if any(not isinstance(node, (int, np.integer)) or isinstance(node, (bool, np.bool_)) for node in initial_group):
            raise ValueError("NetworKit group_closeness_local_search group must contain integer dense node IDs.")
        if len(set(int(node) for node in initial_group)) != len(initial_group):
            raise ValueError("NetworKit group_closeness_local_search group must not contain duplicates.")
        if min(int(node) for node in initial_group) < 0:
            raise ValueError("NetworKit group_closeness_local_search group IDs must be non-negative.")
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
        raise ValueError(f"NetworKit {alg} requires params={{'source': node_id}}.")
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
    if alg in {"connected_components", "degree_centrality", "core_number", "closeness", "harmonic_closeness", "weakly_connected_components", "strongly_connected_components", "eigenvector_centrality", "katz_centrality", "label_propagation", "parallel_connected_components", "local_clustering_coefficient", "sfigality", "laplacian_centrality", "local_square_clustering_coefficient"} and weights is not None:
        raise ValueError(f"NetworKit {alg} does not support edge weights; pass weights=None.")
    if alg == "core_number" and directed:
        raise ValueError("NetworKit core_number requires directed=False; pass an undirected graph.")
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

    original_nodes, original_edges = self._nodes, self._edges
    prepared = prepare_dense_graph_input(
        self,
        False,
        {} if alg in {"triangles", "connected_components", "degree_centrality", "core_number", "closeness", "harmonic_closeness", "bfs", "reverse_bfs", "reachable_nodes", "reachable_nodes_lower_bound", "reachable_nodes_upper_bound", "independent_set", "k_path_centrality", "spectral_partitioner", "weakly_connected_components", "strongly_connected_components", "eigenvector_centrality", "katz_centrality", "label_propagation", "parallel_connected_components", "local_clustering_coefficient", "sfigality", "laplacian_centrality", "local_square_clustering_coefficient", "approx_closeness", "approx_electrical_closeness", "approx_betweenness", "kadabra_betweenness", "local_partition_coverage", "permanence_centrality", "approx_group_betweenness", "group_degree", "group_harmonic_closeness", "group_closeness", "group_closeness_grow_shrink", "group_closeness_local_swaps", "group_closeness_local_search", "top_closeness", "top_harmonic_closeness"} else {"weights": weights},
        plugin_name="NetworKit",
    )
    output = resolve_output_column(out_col, alg)
    guard_output_columns(
        prepared.graph,
        output,
        context="PageRank" if alg == "pagerank" else f"NetworKit {alg}",
    )
    if prepared.row_vids.size == 0:
        nodes = prepared.graph._nodes
        if nodes is None or prepared.graph._node is None:
            raise ValueError("NetworKit algorithms require a bound node table; call materialize_nodes() before computing.")
        dtype = np.float64 if alg in {"pagerank", "betweenness", "degree_centrality", "closeness", "harmonic_closeness", "bfs", "reverse_bfs", "eigenvector_centrality", "katz_centrality", "local_clustering_coefficient", "dijkstra", "sfigality", "laplacian_centrality", "local_square_clustering_coefficient", "approx_closeness", "approx_electrical_closeness", "approx_betweenness", "kadabra_betweenness", "local_partition_coverage", "permanence_centrality", "k_path_centrality"} else np.int64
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
        simple=alg in {"triangles", "connected_components", "degree_centrality", "core_number", "weakly_connected_components", "strongly_connected_components", "label_propagation", "parallel_connected_components", "local_clustering_coefficient", "sfigality", "laplacian_centrality", "local_square_clustering_coefficient", "approx_closeness", "approx_electrical_closeness", "approx_betweenness", "kadabra_betweenness", "local_partition_coverage", "permanence_centrality", "approx_group_betweenness", "group_degree", "group_harmonic_closeness", "group_closeness", "group_closeness_grow_shrink", "group_closeness_local_swaps", "group_closeness_local_search", "top_closeness", "top_harmonic_closeness", "reverse_bfs", "reachable_nodes", "reachable_nodes_lower_bound", "reachable_nodes_upper_bound", "independent_set", "k_path_centrality", "spectral_partitioner"},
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
    elif alg == "parallel_leiden":
        options = params or {}
        values = nk.community.ParallelLeiden(
            graph,
            randomize=_option_bool(options, "randomize", False),
            iterations=_option_int(options, "iterations", 3),
            gamma=_option_float(options, "gamma", 1.0),
        ).run().getPartition().getVector()
    elif alg == "label_propagation":
        options = params or {}
        values = nk.community.PLP(
            graph,
            updateThreshold=_option_optional_int(options, "updateThreshold"),
            maxIterations=_option_optional_int(options, "maxIterations"),
        ).run().getPartition().getVector()
    elif alg == "connected_components":
        values = nk.components.ConnectedComponents(graph).run().getPartition().getVector()
    elif alg == "parallel_connected_components":
        values = nk.components.ParallelConnectedComponents(graph).run().getPartition().getVector()
    elif alg == "weakly_connected_components":
        values = nk.components.WeaklyConnectedComponents(graph).run().getPartition().getVector()
    elif alg == "strongly_connected_components":
        values = nk.components.StronglyConnectedComponents(graph).run().getPartition().getVector()
    elif alg == "degree_centrality":
        out_degree = True if params is None else params.get("outDeg", True)
        values = nk.centrality.DegreeCentrality(
            graph,
            normalized=normalized,
            outDeg=bool(out_degree),
        ).run().scores()
    elif alg == "core_number":
        values = [int(value) for value in nk.centrality.CoreDecomposition(graph).run().scores()]
    elif alg == "closeness":
        variant_name = "generalized" if params is None else params.get("variant", "generalized")
        variant = (
            nk.centrality.ClosenessVariant.GENERALIZED
            if variant_name == "generalized"
            else nk.centrality.ClosenessVariant.STANDARD
        )
        values = nk.centrality.Closeness(graph, normalized=normalized, variant=variant).run().scores()
    elif alg == "harmonic_closeness":
        values = nk.centrality.HarmonicCloseness(graph, normalized=normalized).run().scores()
    elif alg == "bfs":
        assert params is not None
        source_id = params["source"]
        source_matches = np.flatnonzero(data.node_ids == source_id)
        if source_matches.size != 1:
            raise ValueError(f"NetworKit bfs source {source_id!r} is not in the graph.")
        values = nk.distance.BFS(graph, int(source_matches[0])).run().getDistances()
    elif alg == "reverse_bfs":
        assert params is not None
        source_id = params["source"]
        source_matches = np.flatnonzero(data.node_ids == source_id)
        if source_matches.size != 1:
            raise ValueError(f"NetworKit reverse_bfs source {source_id!r} is not in the graph.")
        values = nk.distance.ReverseBFS(
            graph, int(source_matches[0])
        ).run().getDistances()
    elif alg in {"reachable_nodes", "reachable_nodes_lower_bound", "reachable_nodes_upper_bound"}:
        exact = alg == "reachable_nodes"
        reachable = nk.reachability.ReachableNodes(graph, exact=exact).run()
        getter = {
            "reachable_nodes": reachable.numberOfReachableNodes,
            "reachable_nodes_lower_bound": reachable.numberOfReachableNodesLB,
            "reachable_nodes_upper_bound": reachable.numberOfReachableNodesUB,
        }[alg]
        values = [int(getter(node)) for node in range(graph.numberOfNodes())]
    elif alg == "independent_set":
        values = [
            int(member)
            for member in nk.independentset.Luby().run(graph)
        ]
    elif alg == "k_path_centrality":
        options = params or {}
        values = nk.centrality.KPathCentrality(
            graph,
            alpha=_option_float(options, "alpha", 0.2),
            k=_option_int(options, "k", 0),
        ).run().scores()
    elif alg == "spectral_partitioner":
        options = params or {}
        values = nk.community.SpectralPartitioner(
            graph,
            _option_int(options, "count", 2),
            balances=_option_bool(options, "balances", True),
        ).run().getPartition().getVector()
    elif alg == "dijkstra":
        assert params is not None
        source_id = params["source"]
        source_matches = np.flatnonzero(data.node_ids == source_id)
        if source_matches.size != 1:
            raise ValueError(f"NetworKit dijkstra source {source_id!r} is not in the graph.")
        values = nk.distance.Dijkstra(graph, int(source_matches[0])).run().getDistances()
    elif alg == "topological_sort":
        order = nk.graphtools.topologicalSort(graph)
        if len(order) != graph.numberOfNodes() or len(set(order)) != graph.numberOfNodes():
            raise ValueError("NetworKit topological_sort requires an acyclic directed graph.")
        values = np.empty(graph.numberOfNodes(), dtype=np.int64)
        for rank, node in enumerate(order):
            values[int(node)] = rank
        if any(values[int(source)] >= values[int(target)] for source, target in graph.iterEdges()):
            raise ValueError("NetworKit topological_sort requires an acyclic directed graph.")
    elif alg == "eigenvector_centrality":
        values = nk.centrality.EigenvectorCentrality(graph, tol=tol).run().scores()
    elif alg == "katz_centrality":
        katz_options = params or {}
        values = nk.centrality.KatzCentrality(
            graph,
            alpha=_option_float(katz_options, "alpha", 0.0),
            beta=_option_float(katz_options, "beta", 0.1),
            tol=_option_float(katz_options, "tol", 1e-8),
        ).run().scores()
        norm = float(np.linalg.norm(np.asarray(values, dtype=np.float64)))
        if norm > 0.0:
            values = [float(value) / norm for value in values]
    elif alg == "local_clustering_coefficient":
        values = nk.centrality.LocalClusteringCoefficient(graph).run().scores()
    elif alg == "sfigality":
        values = nk.centrality.Sfigality(graph).run().scores()
    elif alg == "laplacian_centrality":
        values = nk.centrality.LaplacianCentrality(graph, normalized=normalized).run().scores()
    elif alg == "local_square_clustering_coefficient":
        values = nk.centrality.LocalSquareClusteringCoefficient(graph).run().scores()
    elif alg == "approx_closeness":
        options = params or {}
        values = nk.centrality.ApproxCloseness(
            graph,
            nSamples=_option_int(options, "nSamples", 64),
            epsilon=_option_float(options, "epsilon", 0.1),
            normalized=_option_bool(options, "normalized", normalized),
        ).run().scores()
    elif alg == "approx_electrical_closeness":
        options = params or {}
        values = nk.centrality.ApproxElectricalCloseness(
            graph,
            epsilon=_option_float(options, "epsilon", 0.1),
            kappa=_option_float(options, "kappa", 0.3),
        ).run().getDiagonal()
    elif alg == "approx_betweenness":
        options = params or {}
        values = nk.centrality.ApproxBetweenness(
            graph,
            epsilon=_option_float(options, "epsilon", 0.01),
            delta=_option_float(options, "delta", 0.1),
            universalConstant=_option_float(options, "universalConstant", 1.0),
        ).run().scores()
    elif alg == "kadabra_betweenness":
        options = params or {}
        values = nk.centrality.KadabraBetweenness(
            graph,
            err=_option_float(options, "err", 0.01),
            delta=_option_float(options, "delta", 0.1),
            deterministic=_option_bool(options, "deterministic", False),
            k=_option_int(options, "k", 0),
            unionSample=_option_int(options, "unionSample", 0),
            startFactor=_option_int(options, "startFactor", 100),
        ).run().scores()
    elif alg == "local_partition_coverage":
        options = params or {}
        labels = options["partition"]
        if not isinstance(labels, (list, tuple)) or len(labels) != graph.numberOfNodes():
            raise ValueError("NetworKit local_partition_coverage partition must have one label per dense graph node.")
        partition = nk.structures.Partition([int(label) for label in labels])
        values = nk.centrality.LocalPartitionCoverage(graph, partition).run().scores()
    elif alg == "permanence_centrality":
        options = params or {}
        labels = options["partition"]
        if not isinstance(labels, (list, tuple)) or len(labels) != graph.numberOfNodes():
            raise ValueError("NetworKit permanence_centrality partition must have one label per dense graph node.")
        partition = nk.structures.Partition([int(label) for label in labels])
        algorithm = nk.centrality.PermanenceCentrality(graph, partition)
        values = [algorithm.getPermanence(node) for node in range(graph.numberOfNodes())]
    elif alg == "approx_group_betweenness":
        options = params or {}
        group_size = _option_int(options, "groupSize", 1)
        if group_size > graph.numberOfNodes():
            raise ValueError("NetworKit approx_group_betweenness groupSize cannot exceed the node count.")
        group = nk.centrality.ApproxGroupBetweenness(
            graph, groupSize=group_size, epsilon=_option_float(options, "epsilon", 0.1)
        ).run().groupMaxBetweenness()
        selected = set(int(node) for node in group)
        values = [int(node in selected) for node in range(graph.numberOfNodes())]
    elif alg == "group_degree":
        options = params or {}
        group_size = _option_int(options, "k", 1)
        if group_size > graph.numberOfNodes():
            raise ValueError("NetworKit group_degree k cannot exceed the node count.")
        group = nk.centrality.GroupDegree(
            graph,
            k=group_size,
            countGroupNodes=_option_bool(options, "countGroupNodes", True),
        ).run().groupMaxDegree()
        selected = set(int(node) for node in group)
        values = [int(node in selected) for node in range(graph.numberOfNodes())]
    elif alg == "group_harmonic_closeness":
        group_size = _option_int(params or {}, "k", 1)
        if group_size > graph.numberOfNodes():
            raise ValueError("NetworKit group_harmonic_closeness k cannot exceed the node count.")
        group = nk.centrality.GroupHarmonicCloseness(
            graph, k=group_size
        ).run().groupMaxHarmonicCloseness()
        selected = set(int(node) for node in group)
        values = [int(node in selected) for node in range(graph.numberOfNodes())]
    elif alg == "group_closeness":
        options = params or {}
        group_size = _option_int(options, "k", 1)
        if group_size > graph.numberOfNodes():
            raise ValueError("NetworKit group_closeness k cannot exceed the node count.")
        group = nk.centrality.GroupCloseness(
            graph, k=group_size, H=_option_int(options, "H", 0)
        ).run().groupMaxCloseness()
        selected = set(int(node) for node in group)
        values = [int(node in selected) for node in range(graph.numberOfNodes())]
    elif alg == "group_closeness_grow_shrink":
        options = params or {}
        initial_group = [int(node) for node in options["group"]]
        if min(initial_group) < 0 or max(initial_group) >= graph.numberOfNodes():
            raise ValueError("NetworKit group_closeness_grow_shrink group IDs must be within the node range.")
        group = nk.centrality.GroupClosenessGrowShrink(
            graph,
            initial_group,
            extended=_option_bool(options, "extended", False),
            insertions=_option_int(options, "insertions", 0),
        ).run().groupMaxCloseness()
        selected = set(int(node) for node in group)
        values = [int(node in selected) for node in range(graph.numberOfNodes())]
    elif alg == "group_closeness_local_swaps":
        options = params or {}
        initial_group = [int(node) for node in options["group"]]
        if max(initial_group) >= graph.numberOfNodes():
            raise ValueError("NetworKit group_closeness_local_swaps group IDs must be below the node count.")
        group = nk.centrality.GroupClosenessLocalSwaps(
            graph, initial_group, maxSwaps=_option_int(options, "maxSwaps", 0)
        ).run().groupMaxCloseness()
        selected = set(int(node) for node in group)
        values = [int(node in selected) for node in range(graph.numberOfNodes())]
    elif alg == "group_closeness_local_search":
        options = params or {}
        initial_group = [int(node) for node in options["group"]]
        if min(initial_group) < 0 or max(initial_group) >= graph.numberOfNodes():
            raise ValueError("NetworKit group_closeness_local_search group IDs must be within the node range.")
        group = nk.centrality.GroupClosenessLocalSearch(
            graph,
            initial_group,
            runGrowShrink=_option_bool(options, "runGrowShrink", False),
            maxIterations=_option_int(options, "maxIterations", 0),
        ).run().groupMaxCloseness()
        selected = set(int(node) for node in group)
        values = [int(node in selected) for node in range(graph.numberOfNodes())]
    elif alg == "top_closeness":
        options = params or {}
        group_size = _option_int(options, "k", 1)
        if group_size > graph.numberOfNodes():
            raise ValueError("NetworKit top_closeness k cannot exceed the node count.")
        algorithm = nk.centrality.TopCloseness(
            graph,
            k=group_size,
            first_heu=_option_bool(options, "first_heu", True),
            sec_heu=_option_bool(options, "sec_heu", True),
        ).run()
        selected = set(int(node) for node in algorithm.topkNodesList())
        values = [int(node in selected) for node in range(graph.numberOfNodes())]
    elif alg == "top_harmonic_closeness":
        options = params or {}
        group_size = _option_int(options, "k", 1)
        if group_size > graph.numberOfNodes():
            raise ValueError("NetworKit top_harmonic_closeness k cannot exceed the node count.")
        algorithm = nk.centrality.TopHarmonicCloseness(
            graph,
            k=group_size,
            useNBbound=_option_bool(options, "useNBbound", False),
        ).run()
        selected = set(int(node) for node in algorithm.topkNodesList())
        values = [int(node in selected) for node in range(graph.numberOfNodes())]
    else:
        clustering = nk.centrality.LocalClusteringCoefficient(graph).run().scores()
        values = [
            int(round(float(clustering[vid]) * graph.degree(vid) * (graph.degree(vid) - 1) / 2.0))
            for vid in range(graph.numberOfNodes())
        ]

    if alg == "degree_centrality":
        values = [float(value) for value in values]
    values = [score for _vid, score in _zip_equal(data.row_vids, values, context="NetworKit node scores")]

    nodes = data.graph._nodes
    if nodes is None or data.graph._node is None:
        raise ValueError("NetworKit algorithms require a bound node table; call materialize_nodes() before computing.")
    result = data.graph.nodes(assign_columns(nodes, {output: list(values)}), data.graph._node)
    from graphistry.compute.engine_coercion import restore_engine
    return restore_engine(result, original_nodes, original_edges)
