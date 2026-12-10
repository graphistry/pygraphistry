"""Opt-in algorithm and parameter metadata for the NetworKit adapter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Mapping, Optional, Sequence, Tuple, Type, Union

import numpy as np
import pandas as pd

from graphistry.compute.typing import ArrowConvertibleSeries


ParamDefault = Optional[Union[bool, int, float, str]]
RowKind = Literal["node", "edge", "graph_only", "node_or_graph"]
OutputType = Literal["int64", "float64"]


@dataclass(frozen=True)
class ParamSpec:
    name: str
    types: Tuple[Type[object], ...]
    default: ParamDefault = None
    required: bool = False
    constraint: Optional[str] = None
    description: str = ""
    constraint_source: Optional[str] = None
    required_when_options_supplied: bool = False
    type_error_message: Optional[str] = None


@dataclass(frozen=True)
class AlgorithmSpec:
    name: str
    handler_family: str
    row_kind: RowKind
    output_columns: Tuple[str, ...]
    output_types: Tuple[OutputType, ...]
    weight_meaning: Optional[str]
    directedness: str
    params: Mapping[str, ParamSpec]
    weight_error_message: Optional[str] = None
    allow_ignored_weights: bool = False


def _param(
    name: str,
    types: Tuple[Type[object], ...],
    default: ParamDefault,
    constraint: Optional[str] = None,
    description: str = "",
    required: bool = False,
    constraint_source: Optional[str] = None,
    required_when_options_supplied: bool = False,
    type_error_message: Optional[str] = None,
) -> ParamSpec:
    return ParamSpec(
        name,
        types,
        default,
        required,
        constraint,
        description,
        constraint_source,
        required_when_options_supplied,
        type_error_message,
    )


_int = (int,)
_number = (int, float)
_bool = (bool,)
_str = (str,)
_group = (list, tuple, np.ndarray)
_seed = (int, np.integer, str, list, tuple, np.ndarray)


NETWORKIT_ALGORITHM_SPECS: Mapping[str, AlgorithmSpec] = {
    "pagerank": AlgorithmSpec(
        "pagerank", "centrality", "node", ("pagerank",), ("float64",), "strength", "directed-default",
        {"weights": _param("weights", (object,), None, description="Edge weights supplied as strengths."),
         "damping": _param("damping", _number, 0.85, "range-[0,1]"),
         "tol": _param("tol", _number, 1e-9, "positive-finite"),
         "max_iter": _param("max_iter", _int, None, "positive-int-or-none")},
    ),
    "louvain": AlgorithmSpec(
        "louvain", "community", "node", ("louvain",), ("int64",), "strength", "undirected",
        {"weights": _param("weights", (object,), None, description="Optional edge strengths.")},
    ),
    "triangles": AlgorithmSpec(
        "triangles", "components", "node", ("triangles",), ("int64",), None, "undirected", {},
    ),
    "connected_components": AlgorithmSpec(
        "connected_components", "components", "node", ("connected_components",), ("int64",), None, "undirected", {},
    ),
    "degree_centrality": AlgorithmSpec(
        "degree_centrality", "centrality", "node", ("degree_centrality",), ("float64",), None, "directed-default",
        {"normalized": _param("normalized", _bool, False),
         "outDeg": _param("outDeg", _bool, True)},
    ),
    "core_number": AlgorithmSpec(
        "core_number", "components", "node", ("core_number",), ("int64",), None, "undirected", {},
    ),
    "normalized_core_number": AlgorithmSpec(
        "normalized_core_number", "components", "node", ("normalized_core_number",), ("float64",), None, "undirected", {},
    ),
    "forest_centrality": AlgorithmSpec(
        "forest_centrality", "centrality", "node", ("forest_centrality",), ("float64",), None, "undirected",
        {"eps": _param("eps", _number, 0.1, "positive-finite"),
         "kappa": _param("kappa", _number, 0.3, "positive-finite")},
    ),
    "cut_clustering": AlgorithmSpec(
        "cut_clustering", "community", "node", ("cut_clustering",), ("int64",), None, "undirected",
        {"alpha": _param("alpha", _number, 0.5, "positive-finite")},
    ),
    "spanning_edge_centrality": AlgorithmSpec(
        "spanning_edge_centrality", "centrality", "edge", ("spanning_edge_centrality",), ("float64",), None, "undirected",
        {"tol": _param("tol", _number, 0.1, "positive-finite")},
    ),
    "articulation_points": AlgorithmSpec(
        "articulation_points", "components", "node", ("articulation_points",), ("int64",), None, "undirected", {},
    ),
    "louvain_map_equation": AlgorithmSpec(
        "louvain_map_equation", "community", "node", ("louvain_map_equation",), ("int64",), "strength", "undirected",
        {"weights": _param("weights", (object,), None, description="Optional edge strengths."),
         "hierarchical": _param("hierarchical", _bool, False),
         "maxIterations": _param("maxIterations", _int, 32, "positive-int"),
         "parallelizationStrategy": _param("parallelizationStrategy", _str, "relaxmap", "map-equation-strategy")},
    ),
    "spectral_coloring": AlgorithmSpec(
        "spectral_coloring", "components", "node", ("spectral_coloring",), ("int64",), None, "undirected", {},
    ),
    "approx_spanning_edge_centrality": AlgorithmSpec(
        "approx_spanning_edge_centrality", "centrality", "edge", ("approx_spanning_edge_centrality",), ("float64",), None, "undirected",
        {"eps": _param("eps", _number, 0.1, "positive-finite")},
    ),
    "gedwalk": AlgorithmSpec(
        "gedwalk", "community", "node", ("gedwalk",), ("int64",), None, "undirected",
        {"k": _param("k", _int, 1, "positive-int"),
         "epsilon": _param("epsilon", _number, 0.1, "positive-finite"),
         "alpha": _param("alpha", _number, -1.0, "finite-number"),
         "bs": _param("bs", _str, "geometric", "gedwalk-bound-strategy"),
         "gs": _param("gs", _str, "lazy", "gedwalk-greedy-strategy"),
         "spectralDelta": _param("spectralDelta", _number, 0.5, "range-(0,1)")},
    ),
    "approximate_pagerank": AlgorithmSpec(
        "approximate_pagerank", "community", "node", ("approximate_pagerank",), ("float64",), None, "undirected",
        {"seed": _param("seed", _seed, None, "non-empty-seed", required=True,
                         constraint_source="Graphistry adapter: `_options.py::_option_seed_node_ids` and `_conversion.py::resolve_networkit_node_ids"),
         "alpha": _param("alpha", _number, 0.98, "range-[0,1)"),
         "epsilon": _param("epsilon", _number, 1e-4, "positive-finite")},
    ),
    "clique_detect": AlgorithmSpec(
        "clique_detect", "community", "node", ("clique_detect",), ("int64",), "strength", "undirected",
        {"seed": _param("seed", _seed, None, "non-empty-seed", required=True,
                         constraint_source="Graphistry adapter: `_options.py::_option_seed_node_ids` and `_conversion.py::resolve_networkit_node_ids")},
    ),
    "gce": AlgorithmSpec(
        "gce", "community", "node", ("gce",), ("int64",), None, "undirected",
        {"seed": _param("seed", _seed, None, "non-empty-seed", required=True,
                         constraint_source="Graphistry adapter: `_options.py::_option_seed_node_ids` and `_conversion.py::resolve_networkit_node_ids"),
         "Q": _param("Q", _str, "M", "gce-quality")},
    ),
    "lfm_local": AlgorithmSpec(
        "lfm_local", "community", "node", ("lfm_local",), ("int64",), None, "undirected",
        {"seed": _param("seed", _seed, None, "non-empty-seed", required=True,
                         constraint_source="Graphistry adapter: `_options.py::_option_seed_node_ids` and `_conversion.py::resolve_networkit_node_ids"),
         "alpha": _param("alpha", _number, 1.0, "positive-finite")},
    ),
    "local_t": AlgorithmSpec(
        "local_t", "community", "node", ("local_t",), ("int64",), None, "undirected",
        {"seed": _param("seed", _seed, None, "non-empty-seed", required=True,
                         constraint_source="Graphistry adapter: `_options.py::_option_seed_node_ids` and `_conversion.py::resolve_networkit_node_ids")},
    ),
    "closeness": AlgorithmSpec(
        "closeness", "centrality", "node", ("closeness",), ("float64",), None, "either",
        {"normalized": _param("normalized", _bool, False),
         "variant": _param("variant", _str, "generalized")},
    ),
    "harmonic_closeness": AlgorithmSpec(
        "harmonic_closeness", "centrality", "node", ("harmonic_closeness",), ("float64",), None, "either",
        {"normalized": _param("normalized", _bool, False)},
    ),
    "bfs": AlgorithmSpec(
        "bfs", "centrality", "node", ("bfs",), ("float64",), None, "either",
        {"source": _param(
            "source",
            (int, np.integer, str),
            None,
            required=True,
            type_error_message="NetworKit bfs source {value} is not in the graph.",
        )},
    ),
    "reverse_bfs": AlgorithmSpec(
        "reverse_bfs", "centrality", "node", ("reverse_bfs",), ("float64",), None, "either",
        {"source": _param("source", (int, np.integer, str), None, required=True)},
        allow_ignored_weights=True,
    ),
    "reachable_nodes": AlgorithmSpec(
        "reachable_nodes", "components", "node", ("reachable_nodes",), ("int64",), None, "either", {},
    ),
    "reachable_nodes_lower_bound": AlgorithmSpec(
        "reachable_nodes_lower_bound", "components", "node", ("reachable_nodes_lower_bound",), ("int64",), None, "either", {},
    ),
    "reachable_nodes_upper_bound": AlgorithmSpec(
        "reachable_nodes_upper_bound", "components", "node", ("reachable_nodes_upper_bound",), ("int64",), None, "either", {},
    ),
    "independent_set": AlgorithmSpec(
        "independent_set", "community", "node", ("independent_set",), ("int64",), None, "undirected", {},
    ),
    "weakly_connected_components": AlgorithmSpec(
        "weakly_connected_components", "components", "node", ("weakly_connected_components",), ("int64",), None, "directed-default", {},
    ),
    "strongly_connected_components": AlgorithmSpec(
        "strongly_connected_components", "components", "node", ("strongly_connected_components",), ("int64",), None, "directed-default", {},
    ),
    "parallel_connected_components": AlgorithmSpec(
        "parallel_connected_components", "components", "node", ("parallel_connected_components",), ("int64",), None, "undirected", {},
    ),
    "local_clustering_coefficient": AlgorithmSpec(
        "local_clustering_coefficient", "centrality", "node", ("local_clustering_coefficient",), ("float64",), None, "undirected", {},
    ),
    "local_square_clustering_coefficient": AlgorithmSpec(
        "local_square_clustering_coefficient", "centrality", "node", ("local_square_clustering_coefficient",), ("float64",), None, "undirected", {},
        weight_error_message="does not support edge weights; pass weights=None.",
    ),
    "sfigality": AlgorithmSpec(
        "sfigality", "centrality", "node", ("sfigality",), ("float64",), None, "undirected", {},
        weight_error_message="does not support edge weights; pass weights=None.",
    ),
    "topological_sort": AlgorithmSpec(
        "topological_sort", "distance", "node", ("topological_sort",), ("int64",), None, "directed-default", {},
    ),
    "dijkstra": AlgorithmSpec(
        "dijkstra", "distance", "node", ("dijkstra",), ("float64",), "distance", "directed-default",
        {"source": _param("source", (int, np.integer, str), None, required=True),
         "weights": _param("weights", (object,), None, description="Edge distances supplied through the shared weight input.")},
    ),
    "local_tightness_expansion": AlgorithmSpec(
        "local_tightness_expansion", "community", "node", ("local_tightness_expansion",), ("int64",), "strength", "undirected",
        {"seed": _param("seed", _seed, None, "non-empty-seed", required=True,
                         constraint_source="Graphistry adapter: `_options.py::_option_seed_node_ids` and `_conversion.py::resolve_networkit_node_ids"),
         "alpha": _param("alpha", _number, 1.0, "positive-finite")},
    ),
    "page_rank_nibble": AlgorithmSpec(
        "page_rank_nibble", "community", "node", ("page_rank_nibble",), ("int64",), None, "undirected",
        {"seed": _param("seed", _seed, None, "non-empty-seed", required=True,
                         constraint_source="Graphistry adapter: `_options.py::_option_seed_node_ids` and `_conversion.py::resolve_networkit_node_ids"),
         "alpha": _param("alpha", _number, 0.15, "range-(0,1)"),
         "epsilon": _param("epsilon", _number, 1e-4, "positive-finite")},
    ),
    "tce": AlgorithmSpec(
        "tce", "community", "node", ("tce",), ("int64",), None, "undirected",
        {"seed": _param("seed", _seed, None, "non-empty-seed", required=True,
                         constraint_source="Graphistry adapter: `_options.py::_option_seed_node_ids` and `_conversion.py::resolve_networkit_node_ids"),
         "refine": _param("refine", _bool, True),
         "useJaccard": _param("useJaccard", _bool, False)},
    ),
    "two_phase_l": AlgorithmSpec(
        "two_phase_l", "community", "node", ("two_phase_l",), ("int64",), None, "undirected",
        {"seed": _param("seed", _seed, None, "non-empty-seed", required=True,
                         constraint_source="Graphistry adapter: `_options.py::_option_seed_node_ids` and `_conversion.py::resolve_networkit_node_ids")},
    ),
    "eigenvector_centrality": AlgorithmSpec(
        "eigenvector_centrality", "centrality", "node", ("eigenvector_centrality",), ("float64",), None, "either",
        {"tol": _param("tol", _number, 1e-9, "positive-finite")},
    ),
    "katz_centrality": AlgorithmSpec(
        "katz_centrality", "centrality", "node", ("katz_centrality",), ("float64",), None, "either",
        {"alpha": _param("alpha", _number, 0, "non-negative-finite"),
         "beta": _param("beta", _number, 0.1, "finite-number"),
         "tol": _param("tol", _number, 1e-8, "positive-finite")},
    ),
    "label_propagation": AlgorithmSpec(
        "label_propagation", "community", "node", ("label_propagation",), ("int64",), None, "undirected",
        {"maxIterations": _param("maxIterations", (int, type(None)), None, "positive-int-or-none"),
         "updateThreshold": _param("updateThreshold", (int, type(None)), None, "non-negative-int-or-none")},
    ),
    "laplacian_centrality": AlgorithmSpec(
        "laplacian_centrality", "centrality", "node", ("laplacian_centrality",), ("float64",), None, "undirected",
        {"normalized": _param("normalized", _bool, False)},
        weight_error_message="does not support edge weights; pass weights=None.",
    ),
    "parallel_leiden": AlgorithmSpec(
        "parallel_leiden", "community", "node", ("parallel_leiden",), ("int64",), "strength", "undirected",
        {"randomize": _param("randomize", _bool, False),
         "iterations": _param("iterations", _int, 3, "positive-int"),
         "gamma": _param("gamma", _number, 1.0, "non-negative-finite"),
         "weights": _param("weights", (object,), None, description="Optional edge strengths.")},
    ),
    "approx_electrical_closeness": AlgorithmSpec(
        "approx_electrical_closeness", "centrality", "node", ("approx_electrical_closeness",), ("float64",), None, "undirected",
        {"epsilon": _param("epsilon", _number, 0.1, "positive-finite"),
         "kappa": _param("kappa", _number, 0.3, "positive-finite")},
    ),
    "approx_betweenness": AlgorithmSpec(
        "approx_betweenness", "centrality", "node", ("approx_betweenness",), ("float64",), None, "undirected",
        {"epsilon": _param("epsilon", _number, 0.01, "range-(0,1)"),
         "delta": _param("delta", _number, 0.1, "range-(0,1)"),
         "universalConstant": _param("universalConstant", _number, 1.0, "positive-finite")},
    ),
    "k_path_centrality": AlgorithmSpec(
        "k_path_centrality", "centrality", "node", ("k_path_centrality",), ("float64",), None, "either",
        {"alpha": _param("alpha", _number, 0.2, "range-[-0.5,0.5]"),
         "k": _param("k", _int, 0, "non-negative-int")},
    ),
    "kadabra_betweenness": AlgorithmSpec(
        "kadabra_betweenness", "centrality", "node", ("kadabra_betweenness",), ("float64",), None, "undirected",
        {"err": _param("err", _number, 0.01, "range-(0,1)"),
         "delta": _param("delta", _number, 0.1, "range-(0,1)"),
         "deterministic": _param("deterministic", _bool, False),
         "k": _param("k", _int, 0, "zero-int"),
         "unionSample": _param("unionSample", _int, 0, "non-negative-int"),
         "startFactor": _param("startFactor", _int, 100, "positive-int")},
    ),
    "local_partition_coverage": AlgorithmSpec(
        "local_partition_coverage", "centrality", "node", ("local_partition_coverage",), ("float64",), None, "either",
        {"partition": _param("partition", (list, tuple), None, "partition-labels-match-n", required=True,
                              constraint_source="Graphistry adapter: `graphistry/plugins/networkit/_centrality.py:184-188`" )},
    ),
    "permanence_centrality": AlgorithmSpec(
        "permanence_centrality", "centrality", "node", ("permanence_centrality",), ("float64",), None, "undirected",
        {"partition": _param("partition", (list, tuple), None, "partition-labels-match-n", required=True,
                              constraint_source="Graphistry adapter: `graphistry/plugins/networkit/_community.py:76-84`" )},
    ),
    "stable_partition_nodes": AlgorithmSpec(
        "stable_partition_nodes", "community", "node", ("stable_partition_nodes",), ("int64",), None, "undirected",
        {"partition": _param("partition", (list, tuple), None, "partition-labels-match-n", required=True,
                              constraint_source="Graphistry adapter: `graphistry/plugins/networkit/_community.py:86-98`" )},
    ),
    "betweenness": AlgorithmSpec(
        "betweenness", "centrality", "node", ("betweenness",), ("float64",), "distance", "directed-default",
        {"weights": _param("weights", (object,), None, description="Edge weights supplied through the shared weight input."),
         "k": _param("k", _int, None, "positive-int", "Sample count; None computes exact scores."),
         "nSamples": _param("nSamples", _int, None, "positive-int", "Alias for k."),
         "normalized": _param("normalized", _bool, False, description="Normalize scores.")},
    ),
    "estimate_betweenness": AlgorithmSpec(
        "estimate_betweenness", "centrality", "node", ("estimate_betweenness",), ("float64",), None, "directed-default",
        {"nSamples": _param("nSamples", _int, 100, "positive-int", "Number of sampled sources.",
                             required_when_options_supplied=True),
         "normalized": _param("normalized", _bool, False),
         "parallel": _param("parallel", _bool, False)},
    ),
    "approx_closeness": AlgorithmSpec(
        "approx_closeness", "centrality", "node", ("approx_closeness",), ("float64",), None, "undirected",
        {"nSamples": _param("nSamples", _int, 64, "positive-int"),
         "epsilon": _param("epsilon", _number, 0.1, "range-[0,1)"),
         "normalized": _param("normalized", _bool, False)},
    ),
    "approx_group_betweenness": AlgorithmSpec(
        "approx_group_betweenness", "community", "node", ("approx_group_betweenness",), ("int64",), None, "undirected",
        {"groupSize": _param("groupSize", _int, 1, "le-n-minus-1",
                               constraint_source="NetworKit 11.3 ApproxGroupBetweenness.cpp:25-29; see evidence/p0729-networkit-bounds.md"),
         "epsilon": _param("epsilon", _number, 0.1, "positive-finite")},
    ),
    "group_degree": AlgorithmSpec(
        "group_degree", "community", "node", ("group_degree",), ("int64",), None, "undirected",
        {"k": _param("k", _int, 1, "le-n",
                      constraint_source="NetworKit 11.3 GroupDegree.cpp:12-16; see evidence/p0729-networkit-bounds.md"),
         "countGroupNodes": _param("countGroupNodes", _bool, True)},
    ),
    "group_harmonic_closeness": AlgorithmSpec(
        "group_harmonic_closeness", "community", "node", ("group_harmonic_closeness",), ("int64",), None, "undirected",
        {"k": _param("k", _int, 1, "le-n-minus-1",
                      constraint_source="NetworKit 11.3 GroupHarmonicCloseness.cpp:106-107; see evidence/p0729-networkit-bounds.md")},
    ),
    "group_closeness": AlgorithmSpec(
        "group_closeness", "community", "node", ("group_closeness",), ("int64",), None, "undirected",
        {"k": _param("k", _int, 1, "le-n",
                      constraint_source="NetworKit 11.3 GroupCloseness.cpp:22-25; see evidence/p0729-networkit-bounds.md"),
         "H": _param("H", _int, 0, "non-negative-int")},
    ),
    "group_closeness_local_swaps": AlgorithmSpec(
        "group_closeness_local_swaps", "community", "node", ("group_closeness_local_swaps",), ("int64",), None, "undirected",
        {"group": _param("group", _group, None, "non-empty-group", required=True),
         "maxSwaps": _param("maxSwaps", _int, 0, "non-negative-int")},
    ),
    "top_closeness": AlgorithmSpec(
        "top_closeness", "community", "node", ("top_closeness",), ("int64",), None, "either",
        {"k": _param("k", _int, 1, "le-n",
                      constraint_source="Graphistry adapter contract: evidence/p0729-networkit-bounds.md, TopCloseness.cpp:24-37"),
         "first_heu": _param("first_heu", _bool, True), "sec_heu": _param("sec_heu", _bool, True)},
    ),
    "top_harmonic_closeness": AlgorithmSpec(
        "top_harmonic_closeness", "community", "node", ("top_harmonic_closeness",), ("int64",), None, "either",
        {"k": _param("k", _int, 1, "le-n",
                      constraint_source="NetworKit 11.3 TopHarmonicCloseness.cpp:24-27; see evidence/p0729-networkit-bounds.md"),
         "useNBbound": _param("useNBbound", _bool, False)},
    ),
    "spectral_partitioner": AlgorithmSpec(
        "spectral_partitioner", "community", "node", ("spectral_partitioner",), ("int64",), None, "undirected",
        {"count": _param("count", _int, 2, "count-plus-one-lt-n",
                          type_error_message="NetworKit spectral_partitioner count must be a positive integer.",
                          constraint_source="NetworKit 11.3 community.pyx:2058 and algebraic.py:176; P0700 runtime receipt; see evidence/p0729-networkit-bounds.md"),
         "balances": _param("balances", _bool, True)},
    ),
}


ConstraintPredicate = Callable[[object], bool]
ContextConstraintPredicate = Callable[[object, int], bool]
CONSTRAINTS: Mapping[str, Tuple[Callable[..., bool], str]] = {
    "positive-int": (lambda value: value > 0, "positive integer"),
    "positive-int-or-none": (lambda value: value is None or value > 0, "positive integer or None"),
    "non-negative-int-or-none": (lambda value: value is None or value >= 0, "non-negative integer or None"),
    "non-negative-int": (lambda value: value >= 0, "non-negative integer"),
    "zero-int": (lambda value: value == 0, "exactly 0"),
    "non-negative-finite": (lambda value: np.isfinite(value) and value >= 0, "finite value greater than or equal to 0"),
    "range-[-0.5,0.5]": (lambda value: np.isfinite(value) and -0.5 <= value <= 0.5, "finite value in [-0.5, 0.5]"),
    "positive-finite": (lambda value: np.isfinite(value) and value > 0, "positive finite number"),
    "finite-number": (lambda value: np.isfinite(value), "finite number"),
    "range-(0,1)": (lambda value: np.isfinite(value) and 0 < value < 1, "finite value in (0, 1)"),
    "range-[0,1)": (lambda value: np.isfinite(value) and 0 <= value < 1, "finite value in [0, 1)"),
    "range-[0,1]": (lambda value: np.isfinite(value) and 0 <= value <= 1, "finite value in [0, 1]"),
    "non-empty-group": (lambda value: len(value) > 0, "non-empty sequence of public node IDs"),
    "partition-labels-match-n": (
        lambda value, n: len(value) == n and all(
            isinstance(label, (int, np.integer))
            and not isinstance(label, (bool, np.bool_))
            and label >= 0
            for label in value
        ),
        "non-negative integer labels with one label per dense graph node",
    ),
    "non-empty-seed": (
        lambda value: not isinstance(value, (list, tuple, np.ndarray)) or len(value) > 0,
        "a public node ID or non-empty sequence of public node IDs",
    ),
    "map-equation-strategy": (
        lambda value: value in {"relaxmap", "synchronous", "none"},
        "one of 'relaxmap', 'synchronous', or 'none'",
    ),
    "gedwalk-bound-strategy": (
        lambda value: value in {"no", "spectral", "geometric", "adaptive_geometric"},
        "one of 'no', 'spectral', 'geometric', or 'adaptive_geometric'",
    ),
    "gedwalk-greedy-strategy": (
        lambda value: value in {"lazy", "stochastic"},
        "one of 'lazy' or 'stochastic'",
    ),
    "gce-quality": (lambda value: value in {"M", "L"}, "'M' or 'L'"),
    "le-n-minus-1": (lambda value, n: 1 <= value <= n - 1, "in [1, n - 1]"),
    "le-n": (lambda value, n: 1 <= value <= n, "in [1, n]"),
    "count-plus-one-lt-n": (
        lambda value, n: value > 0 and value + 1 < n,
        "a positive integer with count + 1 less than node count",
    ),
}


CONTEXT_CONSTRAINTS = frozenset({"le-n-minus-1", "le-n", "count-plus-one-lt-n", "partition-labels-match-n"})
CONTEXT_PRECONDITIONS: Mapping[str, Tuple[ConstraintPredicate, str]] = {
    "count-plus-one-lt-n": (
        lambda value: isinstance(value, int) and not isinstance(value, bool) and value > 0,
        "a positive integer",
    ),
}


def validate_spec_params(
    algorithm: str,
    params: Optional[Mapping[str, object]],
    *,
    options_supplied: Optional[bool] = None,
) -> None:
    """Validate plain parameter metadata for the migrated algorithm slice."""
    spec = NETWORKIT_ALGORITHM_SPECS.get(algorithm)
    if spec is None:
        return
    values = params or {}
    if options_supplied is None:
        options_supplied = params is not None
    unknown = set(values) - set(spec.params)
    if unknown:
        raise ValueError(f"unsupported NetworKit parameters for {algorithm}: {sorted(unknown)}")
    for name, definition in spec.params.items():
        value = values.get(name, definition.default)
        if name not in values and definition.required:
            raise ValueError(f"NetworKit {algorithm} requires params.{name}.")
        if (
            name not in values
            and definition.required_when_options_supplied
            and options_supplied
        ):
            raise ValueError(f"NetworKit {algorithm} requires params.{name} when params is supplied.")
        if value is None and not definition.required:
            continue
        if not isinstance(value, definition.types) or (
            bool not in definition.types and isinstance(value, bool)
        ):
            if definition.type_error_message is not None:
                raise ValueError(definition.type_error_message.format(value=value))
            raise ValueError(f"NetworKit {algorithm} {name} has an invalid type.")
        constraint = definition.constraint
        if constraint is None or value is None:
            continue
        if constraint in CONTEXT_CONSTRAINTS:
            precondition = CONTEXT_PRECONDITIONS.get(constraint)
            if precondition is not None and not precondition[0](value):
                raise ValueError(f"NetworKit {algorithm} {name} must be {precondition[1]}.")
            continue
        predicate, message = CONSTRAINTS[constraint]
        if not predicate(value):
            raise ValueError(f"NetworKit {algorithm} {name} must be a {message}.")


def validate_spec_graph(
    algorithm: str,
    directed: bool,
    weights: Optional[Union[str, Sequence[float], np.ndarray, pd.Series, ArrowConvertibleSeries]],
) -> None:
    """Validate graph-level constraints represented by the algorithm metadata."""
    spec = NETWORKIT_ALGORITHM_SPECS.get(algorithm)
    if spec is None:
        return
    unweighted = spec.weight_meaning is None and not spec.allow_ignored_weights
    if not isinstance(directed, bool):
        return
    if spec.directedness == "undirected" and directed and unweighted and weights is not None:
        raise ValueError(f"NetworKit {algorithm} requires directed=False and weights=None.")
    if spec.directedness == "undirected" and directed:
        raise ValueError(f"NetworKit {algorithm} requires directed=False.")
    if unweighted and weights is not None:
        message = spec.weight_error_message or "is unweighted; pass weights=None."
        raise ValueError(f"NetworKit {algorithm} {message}")


def validate_spec_context(
    algorithm: str,
    params: Optional[Mapping[str, object]],
    node_count: int,
    *,
    top_level_k: Optional[int] = None,
) -> None:
    """Validate constraints that need the converted graph's node count."""
    spec = NETWORKIT_ALGORITHM_SPECS.get(algorithm)
    if spec is None:
        return
    values = dict(params or {})
    if algorithm == "betweenness" and top_level_k is not None:
        values.setdefault("k", top_level_k)
    if algorithm == "betweenness" and "k" not in values and "nSamples" in values:
        values["k"] = values["nSamples"]
    for name, definition in spec.params.items():
        if definition.constraint not in CONTEXT_CONSTRAINTS:
            continue
        value = values.get(name, definition.default)
        if value is None:
            continue
        predicate, message = CONSTRAINTS[definition.constraint]
        if not predicate(value, node_count):
            raise ValueError(
                f"NetworKit {algorithm} {name} must be {message} for a graph with {node_count} nodes."
            )
