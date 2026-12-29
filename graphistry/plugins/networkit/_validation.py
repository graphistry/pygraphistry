"""Input and option validation for NetworKit graph procedures."""

from __future__ import annotations

from typing import Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from graphistry.compute.typing import ArrowConvertibleSeries
from graphistry.plugins.networkit._options import OptionValue
from graphistry.plugins.networkit._validation_specific import validate_networkit_algorithm_options
from graphistry.plugins.networkit._spec import validate_spec_graph, validate_spec_params
from graphistry.plugins.networkit._registry import (
    NETWORKIT_DEFAULT_UNDIRECTED_ALGORITHMS,
    NETWORKIT_PARAM_ALLOWLISTS,
    compute_algs,
)


_Weights = Optional[Union[str, Sequence[float], np.ndarray, pd.Series, ArrowConvertibleSeries]]


def validate_networkit_options(
    alg: str,
    out_col: Optional[str],
    directed: Optional[bool],
    weights: _Weights,
    damping: float,
    tol: float,
    max_iter: Optional[int],
    k: Optional[int],
    normalized: bool,
    params: Optional[Mapping[str, OptionValue]],
) -> tuple[bool, _Weights, float, float, Optional[int]]:
    if alg not in compute_algs:
        raise ValueError(
            f"NetworKit supports {', '.join(compute_algs)}; choose one of those algorithms or another backend."
        )
    if directed is None:
        directed = alg not in NETWORKIT_DEFAULT_UNDIRECTED_ALGORITHMS
    if params is not None:
        supported = NETWORKIT_PARAM_ALLOWLISTS[alg]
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
            if param_k is None or (
                isinstance(param_k, int) and not isinstance(param_k, bool)
            ):
                k = param_k
            if isinstance(param_normalized, bool):
                normalized = param_normalized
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
    spec_params = dict(params or {})
    if alg == "pagerank":
        spec_params.setdefault("damping", damping)
        spec_params.setdefault("tol", tol)
        spec_params.setdefault("max_iter", max_iter)
    if alg in {"betweenness", "approx_closeness"}:
        spec_params.setdefault("normalized", normalized)
    if alg == "betweenness" and k is not None:
        spec_params.setdefault("k", k)
    if alg == "degree_centrality":
        spec_params.setdefault("normalized", normalized)
    validate_spec_params(alg, spec_params, options_supplied=params is not None)
    validate_spec_graph(alg, directed, weights)
    validate_networkit_algorithm_options(
        alg, out_col, directed, weights, damping, tol, max_iter, k, normalized, params
    )
    return directed, weights, damping, tol, max_iter
