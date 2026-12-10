"""Algorithm-family validation for NetworKit procedures."""

from __future__ import annotations

from typing import Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from graphistry.compute.typing import ArrowConvertibleSeries
from graphistry.plugins.networkit._options import OptionValue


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
    if alg == "approx_closeness":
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
        if directed:
            raise ValueError("NetworKit approx_group_betweenness requires directed=False.")
        if weights is not None:
            raise ValueError("NetworKit approx_group_betweenness is unweighted; pass weights=None.")
    if alg == "group_degree":
        if directed:
            raise ValueError("NetworKit group_degree requires directed=False.")
        if weights is not None:
            raise ValueError("NetworKit group_degree is unweighted; pass weights=None.")
    if alg == "group_harmonic_closeness":
        if weights is not None:
            raise ValueError("NetworKit group_harmonic_closeness is unweighted; pass weights=None.")
    if alg == "group_closeness":
        if weights is not None:
            raise ValueError("NetworKit group_closeness is unweighted; pass weights=None.")
    if alg == "group_closeness_local_swaps":
        if directed:
            raise ValueError("NetworKit group_closeness_local_swaps requires directed=False.")
        if weights is not None:
            raise ValueError("NetworKit group_closeness_local_swaps is unweighted; pass weights=None.")
    if alg == "top_closeness":
        if weights is not None:
            raise ValueError("NetworKit top_closeness is unweighted; pass weights=None.")
    if alg == "top_harmonic_closeness":
        if weights is not None:
            raise ValueError("NetworKit top_harmonic_closeness is unweighted; pass weights=None.")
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
        if directed:
            raise ValueError("NetworKit spectral_partitioner requires directed=False.")
        if weights is not None:
            raise ValueError("NetworKit spectral_partitioner is unweighted; pass weights=None.")
    if alg == "dijkstra" and (
        params is None or "source" not in params
    ):
        raise ValueError("NetworKit dijkstra requires params.source with a public node ID.")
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
    if not isinstance(out_col, (str, type(None))) or out_col == "":
        raise ValueError(f"NetworKit {alg} out_col must be a non-empty string or None; choose a separate output column name.")
    if not isinstance(directed, bool):
        raise ValueError("NetworKit directed must be a bool; pass True or False.")
    if alg == "betweenness":
        if k is not None and (not isinstance(k, int) or isinstance(k, bool) or k <= 0):
            raise ValueError("NetworKit betweenness k must be a positive integer; increase it or omit it for exact betweenness.")
        if not isinstance(normalized, bool):
            raise ValueError("NetworKit betweenness normalized must be a bool; pass True or False.")
    if alg == "parallel_leiden" and directed:
        raise ValueError("NetworKit parallel_leiden requires directed=False; pass an undirected graph.")
    if alg == "laplacian_centrality" and not isinstance(normalized, bool):
        raise ValueError("NetworKit laplacian_centrality normalized must be a bool; pass True or False.")
