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
    if alg == "weakly_connected_components" and not directed:
        raise ValueError(
            "NetworKit weakly_connected_components requires directed=True; "
            "for an undirected graph use connected_components."
        )
    if alg == "approx_closeness":
        if weights is not None:
            raise ValueError("NetworKit approx_closeness is unweighted; pass weights=None.")
    if alg == "estimate_betweenness" and weights is not None:
        raise ValueError("NetworKit estimate_betweenness is unweighted; pass weights=None.")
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
    if alg == "spectral_partitioner":
        if directed:
            raise ValueError("NetworKit spectral_partitioner requires directed=False.")
        if weights is not None:
            raise ValueError("NetworKit spectral_partitioner is unweighted; pass weights=None.")
    if alg == "dijkstra" and (
        params is None or "source" not in params
    ):
        raise ValueError("NetworKit dijkstra requires params.source with a public node ID.")
    if not isinstance(out_col, (str, type(None))) or out_col == "":
        raise ValueError(f"NetworKit {alg} out_col must be a non-empty string or None; choose a separate output column name.")
    if not isinstance(directed, bool):
        raise ValueError("NetworKit directed must be a bool; pass True or False.")
    if alg == "betweenness":
        if k is not None and (not isinstance(k, int) or isinstance(k, bool) or k <= 0):
            raise ValueError("NetworKit betweenness k must be a positive integer; increase it or omit it for exact betweenness.")
        if not isinstance(normalized, bool):
            raise ValueError("NetworKit betweenness normalized must be a bool; pass True or False.")
    if alg == "laplacian_centrality" and not isinstance(normalized, bool):
        raise ValueError("NetworKit laplacian_centrality normalized must be a bool; pass True or False.")
