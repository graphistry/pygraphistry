"""Opt-in algorithm and parameter metadata for the NetworKit adapter."""

from __future__ import annotations

from dataclasses import replace
from typing import Callable, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from graphistry.compute.typing import ArrowConvertibleSeries
from graphistry.plugins._algorithm_spec import AlgorithmSpec, ParamSpec


_int = (int,)
_number = (int, float)
_bool = (bool,)
_str = (str,)
_group = (list, tuple, np.ndarray)
_seed = (int, np.integer, str, list, tuple, np.ndarray)


NETWORKIT_ALGORITHM_SPECS: Mapping[str, AlgorithmSpec] = {
    "pagerank": AlgorithmSpec(
        "pagerank", "centrality", "node", ("pagerank",), ("float64",), "strength", "directed-default",
        {"weights": ParamSpec(name="weights", types=(object,), default=None, description="Edge weights supplied as strengths."),
         "damping": ParamSpec(name="damping", types=_number, default=0.85, constraint="range-[0,1]"),
         "tol": ParamSpec(name="tol", types=_number, default=1e-9, constraint="positive-finite"),
         "max_iter": ParamSpec(name="max_iter", types=_int, default=None, constraint="positive-int-or-none")},
    ),
    "louvain": AlgorithmSpec(
        "louvain", "community", "node", ("louvain",), ("int64",), "strength", "undirected",
        {"weights": ParamSpec(name="weights", types=(object,), default=None, description="Optional edge strengths.")},
    ),
    "triangles": AlgorithmSpec(
        "triangles", "components", "node", ("triangles",), ("int64",), None, "undirected", {},
    ),
    "connected_components": AlgorithmSpec(
        "connected_components", "components", "node", ("connected_components",), ("int64",), None, "undirected", {},
    ),
    "degree_centrality": AlgorithmSpec(
        "degree_centrality", "centrality", "node", ("degree_centrality",), ("float64",), None, "directed-default",
        {"normalized": ParamSpec(name="normalized", types=_bool, default=False),
         "outDeg": ParamSpec(name="outDeg", types=_bool, default=True)},
    ),
    "core_number": AlgorithmSpec(
        "core_number", "components", "node", ("core_number",), ("int64",), None, "undirected", {},
    ),
    "normalized_core_number": AlgorithmSpec(
        "normalized_core_number", "components", "node", ("normalized_core_number",), ("float64",), None, "undirected", {},
    ),
    "forest_centrality": AlgorithmSpec(
        "forest_centrality", "centrality", "node", ("forest_centrality",), ("float64",), None, "undirected",
        {"eps": ParamSpec(name="eps", types=_number, default=0.1, constraint="positive-finite"),
         "kappa": ParamSpec(name="kappa", types=_number, default=0.3, constraint="positive-finite")},
    ),
    "cut_clustering": AlgorithmSpec(
        "cut_clustering", "community", "node", ("cut_clustering",), ("int64",), None, "undirected",
        {"alpha": ParamSpec(name="alpha", types=_number, default=0.5, constraint="positive-finite")},
    ),
    "spanning_edge_centrality": AlgorithmSpec(
        "spanning_edge_centrality", "centrality", "edge", ("spanning_edge_centrality",), ("float64",), None, "undirected",
        {"tol": ParamSpec(name="tol", types=_number, default=0.1, constraint="positive-finite")},
    ),
    "articulation_points": AlgorithmSpec(
        "articulation_points", "components", "node", ("articulation_points",), ("int64",), None, "undirected", {},
    ),
    "louvain_map_equation": AlgorithmSpec(
        "louvain_map_equation", "community", "node", ("louvain_map_equation",), ("int64",), "strength", "undirected",
        {"weights": ParamSpec(name="weights", types=(object,), default=None, description="Optional edge strengths."),
         "hierarchical": ParamSpec(name="hierarchical", types=_bool, default=False),
         "maxIterations": ParamSpec(name="maxIterations", types=_int, default=32, constraint="positive-int"),
         "parallelizationStrategy": ParamSpec(name="parallelizationStrategy", types=_str, default="relaxmap", constraint="map-equation-strategy")},
    ),
    "spectral_coloring": AlgorithmSpec(
        "spectral_coloring", "components", "node", ("spectral_coloring",), ("int64",), None, "undirected", {},
    ),
    "approx_spanning_edge_centrality": AlgorithmSpec(
        "approx_spanning_edge_centrality", "centrality", "edge", ("approx_spanning_edge_centrality",), ("float64",), None, "undirected",
        {"eps": ParamSpec(name="eps", types=_number, default=0.1, constraint="positive-finite")},
    ),
    "gedwalk": AlgorithmSpec(
        "gedwalk", "community", "node", ("gedwalk",), ("int64",), None, "undirected",
        {"k": ParamSpec(name="k", types=_int, default=1, constraint="positive-int"),
         "epsilon": ParamSpec(name="epsilon", types=_number, default=0.1, constraint="positive-finite"),
         "alpha": ParamSpec(name="alpha", types=_number, default=-1.0, constraint="finite-number"),
         "bs": ParamSpec(name="bs", types=_str, default="geometric", constraint="gedwalk-bound-strategy"),
         "gs": ParamSpec(name="gs", types=_str, default="lazy", constraint="gedwalk-greedy-strategy"),
         "spectralDelta": ParamSpec(name="spectralDelta", types=_number, default=0.5, constraint="range-(0,1)")},
    ),
    "approximate_pagerank": AlgorithmSpec(
        "approximate_pagerank", "community", "node", ("approximate_pagerank",), ("float64",), None, "undirected",
        {"seed": ParamSpec(name="seed", types=_seed, default=None, constraint="non-empty-seed", required=True,
                         constraint_source="Graphistry adapter: `_options.py::_option_seed_node_ids` and `_conversion.py::resolve_networkit_node_ids"),
         "alpha": ParamSpec(name="alpha", types=_number, default=0.98, constraint="range-[0,1)"),
         "epsilon": ParamSpec(name="epsilon", types=_number, default=1e-4, constraint="positive-finite")},
        default_directed=True,
    ),
    "clique_detect": AlgorithmSpec(
        "clique_detect", "community", "node", ("clique_detect",), ("int64",), "strength", "undirected",
        {"seed": ParamSpec(name="seed", types=_seed, default=None, constraint="non-empty-seed", required=True,
                         constraint_source="Graphistry adapter: `_options.py::_option_seed_node_ids` and `_conversion.py::resolve_networkit_node_ids")},
        unweighted_input=True,
    ),
    "gce": AlgorithmSpec(
        "gce", "community", "node", ("gce",), ("int64",), None, "undirected",
        {"seed": ParamSpec(name="seed", types=_seed, default=None, constraint="non-empty-seed", required=True,
                         constraint_source="Graphistry adapter: `_options.py::_option_seed_node_ids` and `_conversion.py::resolve_networkit_node_ids"),
         "Q": ParamSpec(name="Q", types=_str, default="M", constraint="gce-quality")},
    ),
    "lfm_local": AlgorithmSpec(
        "lfm_local", "community", "node", ("lfm_local",), ("int64",), None, "undirected",
        {"seed": ParamSpec(name="seed", types=_seed, default=None, constraint="non-empty-seed", required=True,
                         constraint_source="Graphistry adapter: `_options.py::_option_seed_node_ids` and `_conversion.py::resolve_networkit_node_ids"),
         "alpha": ParamSpec(name="alpha", types=_number, default=1.0, constraint="positive-finite")},
    ),
    "local_t": AlgorithmSpec(
        "local_t", "community", "node", ("local_t",), ("int64",), None, "undirected",
        {"seed": ParamSpec(name="seed", types=_seed, default=None, constraint="non-empty-seed", required=True,
                         constraint_source="Graphistry adapter: `_options.py::_option_seed_node_ids` and `_conversion.py::resolve_networkit_node_ids")},
    ),
    "closeness": AlgorithmSpec(
        "closeness", "centrality", "node", ("closeness",), ("float64",), None, "either",
        {"normalized": ParamSpec(name="normalized", types=_bool, default=False),
         "variant": ParamSpec(name="variant", types=_str, default="generalized")},
    ),
    "harmonic_closeness": AlgorithmSpec(
        "harmonic_closeness", "centrality", "node", ("harmonic_closeness",), ("float64",), None, "either",
        {"normalized": ParamSpec(name="normalized", types=_bool, default=False)},
        default_directed=False,
    ),
    "bfs": AlgorithmSpec(
        "bfs", "centrality", "node", ("bfs",), ("float64",), None, "either",
        {"source": ParamSpec(
            name="source",
            types=(int, np.integer, str),
            default=None,
            required=True,
            type_error_message="NetworKit bfs source {value} is not in the graph.",
        )},
    ),
    "reverse_bfs": AlgorithmSpec(
        "reverse_bfs", "centrality", "node", ("reverse_bfs",), ("float64",), None, "either",
        {"source": ParamSpec(name="source", types=(int, np.integer, str), default=None, required=True)},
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
        unweighted_input=False,
    ),
    "dijkstra": AlgorithmSpec(
        "dijkstra", "distance", "node", ("dijkstra",), ("float64",), "distance", "directed-default",
        {"source": ParamSpec(name="source", types=(int, np.integer, str), default=None, required=True),
         "weights": ParamSpec(name="weights", types=(object,), default=None, description="Edge distances supplied through the shared weight input.")},
    ),
    "local_tightness_expansion": AlgorithmSpec(
        "local_tightness_expansion", "community", "node", ("local_tightness_expansion",), ("int64",), "strength", "undirected",
        {"seed": ParamSpec(name="seed", types=_seed, default=None, constraint="non-empty-seed", required=True,
                         constraint_source="Graphistry adapter: `_options.py::_option_seed_node_ids` and `_conversion.py::resolve_networkit_node_ids"),
         "alpha": ParamSpec(name="alpha", types=_number, default=1.0, constraint="positive-finite")},
        unweighted_input=True,
    ),
    "page_rank_nibble": AlgorithmSpec(
        "page_rank_nibble", "community", "node", ("page_rank_nibble",), ("int64",), None, "undirected",
        {"seed": ParamSpec(name="seed", types=_seed, default=None, constraint="non-empty-seed", required=True,
                         constraint_source="Graphistry adapter: `_options.py::_option_seed_node_ids` and `_conversion.py::resolve_networkit_node_ids"),
         "alpha": ParamSpec(name="alpha", types=_number, default=0.15, constraint="range-(0,1)"),
         "epsilon": ParamSpec(name="epsilon", types=_number, default=1e-4, constraint="positive-finite")},
    ),
    "tce": AlgorithmSpec(
        "tce", "community", "node", ("tce",), ("int64",), None, "undirected",
        {"seed": ParamSpec(name="seed", types=_seed, default=None, constraint="non-empty-seed", required=True,
                         constraint_source="Graphistry adapter: `_options.py::_option_seed_node_ids` and `_conversion.py::resolve_networkit_node_ids"),
         "refine": ParamSpec(name="refine", types=_bool, default=True),
         "useJaccard": ParamSpec(name="useJaccard", types=_bool, default=False)},
    ),
    "two_phase_l": AlgorithmSpec(
        "two_phase_l", "community", "node", ("two_phase_l",), ("int64",), None, "undirected",
        {"seed": ParamSpec(name="seed", types=_seed, default=None, constraint="non-empty-seed", required=True,
                         constraint_source="Graphistry adapter: `_options.py::_option_seed_node_ids` and `_conversion.py::resolve_networkit_node_ids")},
    ),
    "eigenvector_centrality": AlgorithmSpec(
        "eigenvector_centrality", "centrality", "node", ("eigenvector_centrality",), ("float64",), None, "either",
        {"tol": ParamSpec(name="tol", types=_number, default=1e-9, constraint="positive-finite")},
    ),
    "katz_centrality": AlgorithmSpec(
        "katz_centrality", "centrality", "node", ("katz_centrality",), ("float64",), None, "either",
        {"alpha": ParamSpec(name="alpha", types=_number, default=0, constraint="non-negative-finite"),
         "beta": ParamSpec(name="beta", types=_number, default=0.1, constraint="finite-number"),
         "tol": ParamSpec(name="tol", types=_number, default=1e-8, constraint="positive-finite")},
    ),
    "label_propagation": AlgorithmSpec(
        "label_propagation", "community", "node", ("label_propagation",), ("int64",), None, "undirected",
        {"maxIterations": ParamSpec(name="maxIterations", types=(int, type(None)), default=None, constraint="positive-int-or-none"),
         "updateThreshold": ParamSpec(name="updateThreshold", types=(int, type(None)), default=None, constraint="non-negative-int-or-none")},
    ),
    "laplacian_centrality": AlgorithmSpec(
        "laplacian_centrality", "centrality", "node", ("laplacian_centrality",), ("float64",), None, "undirected",
        {"normalized": ParamSpec(name="normalized", types=_bool, default=False)},
        weight_error_message="does not support edge weights; pass weights=None.",
    ),
    "parallel_leiden": AlgorithmSpec(
        "parallel_leiden", "community", "node", ("parallel_leiden",), ("int64",), "strength", "undirected",
        {"randomize": ParamSpec(name="randomize", types=_bool, default=False),
         "iterations": ParamSpec(name="iterations", types=_int, default=3, constraint="positive-int"),
         "gamma": ParamSpec(name="gamma", types=_number, default=1.0, constraint="non-negative-finite"),
         "weights": ParamSpec(name="weights", types=(object,), default=None, description="Optional edge strengths.")},
    ),
    "approx_electrical_closeness": AlgorithmSpec(
        "approx_electrical_closeness", "centrality", "node", ("approx_electrical_closeness",), ("float64",), None, "undirected",
        {"epsilon": ParamSpec(name="epsilon", types=_number, default=0.1, constraint="positive-finite"),
         "kappa": ParamSpec(name="kappa", types=_number, default=0.3, constraint="positive-finite")},
    ),
    "approx_betweenness": AlgorithmSpec(
        "approx_betweenness", "centrality", "node", ("approx_betweenness",), ("float64",), None, "undirected",
        {"epsilon": ParamSpec(name="epsilon", types=_number, default=0.01, constraint="range-(0,1)"),
         "delta": ParamSpec(name="delta", types=_number, default=0.1, constraint="range-(0,1)"),
         "universalConstant": ParamSpec(name="universalConstant", types=_number, default=1.0, constraint="positive-finite")},
    ),
    "k_path_centrality": AlgorithmSpec(
        "k_path_centrality", "centrality", "node", ("k_path_centrality",), ("float64",), None, "either",
        {"alpha": ParamSpec(name="alpha", types=_number, default=0.2, constraint="range-[-0.5,0.5]"),
         "k": ParamSpec(name="k", types=_int, default=0, constraint="non-negative-int")},
    ),
    "kadabra_betweenness": AlgorithmSpec(
        "kadabra_betweenness", "centrality", "node", ("kadabra_betweenness",), ("float64",), None, "undirected",
        {"err": ParamSpec(name="err", types=_number, default=0.01, constraint="range-(0,1)"),
         "delta": ParamSpec(name="delta", types=_number, default=0.1, constraint="range-(0,1)"),
         "deterministic": ParamSpec(name="deterministic", types=_bool, default=False),
         "k": ParamSpec(name="k", types=_int, default=0, constraint="zero-int"),
         "unionSample": ParamSpec(name="unionSample", types=_int, default=0, constraint="non-negative-int"),
         "startFactor": ParamSpec(name="startFactor", types=_int, default=100, constraint="positive-int")},
    ),
    "local_partition_coverage": AlgorithmSpec(
        "local_partition_coverage", "centrality", "node", ("local_partition_coverage",), ("float64",), None, "either",
        {"partition": ParamSpec(name="partition", types=(list, tuple), default=None, constraint="partition-labels-match-n", required=True,
                              constraint_source="Graphistry adapter: `graphistry/plugins/networkit/_centrality.py:184-188`" )},
    ),
    "permanence_centrality": AlgorithmSpec(
        "permanence_centrality", "centrality", "node", ("permanence_centrality",), ("float64",), None, "undirected",
        {"partition": ParamSpec(name="partition", types=(list, tuple), default=None, constraint="partition-labels-match-n", required=True,
                              constraint_source="Graphistry adapter: `graphistry/plugins/networkit/_community.py:76-84`" )},
    ),
    "stable_partition_nodes": AlgorithmSpec(
        "stable_partition_nodes", "community", "node", ("stable_partition_nodes",), ("int64",), None, "undirected",
        {"partition": ParamSpec(name="partition", types=(list, tuple), default=None, constraint="partition-labels-match-n", required=True,
                              constraint_source="Graphistry adapter: `graphistry/plugins/networkit/_community.py:86-98`" )},
    ),
    "betweenness": AlgorithmSpec(
        "betweenness", "centrality", "node", ("betweenness",), ("float64",), "distance", "directed-default",
        {"weights": ParamSpec(name="weights", types=(object,), default=None, description="Edge weights supplied through the shared weight input."),
         "k": ParamSpec(name="k", types=_int, default=None, constraint="positive-int", description="Sample count; None computes exact scores."),
         "nSamples": ParamSpec(name="nSamples", types=_int, default=None, constraint="positive-int", description="Alias for k."),
         "normalized": ParamSpec(name="normalized", types=_bool, default=False, description="Normalize scores.")},
    ),
    "estimate_betweenness": AlgorithmSpec(
        "estimate_betweenness", "centrality", "node", ("estimate_betweenness",), ("float64",), None, "directed-default",
        {"nSamples": ParamSpec(name="nSamples", types=_int, default=100, constraint="positive-int", description="Number of sampled sources.",
                             required_when_options_supplied=True),
         "normalized": ParamSpec(name="normalized", types=_bool, default=False),
         "parallel": ParamSpec(name="parallel", types=_bool, default=False)},
        unweighted_input=False,
    ),
    "approx_closeness": AlgorithmSpec(
        "approx_closeness", "centrality", "node", ("approx_closeness",), ("float64",), None, "undirected",
        {"nSamples": ParamSpec(name="nSamples", types=_int, default=64, constraint="positive-int"),
         "epsilon": ParamSpec(name="epsilon", types=_number, default=0.1, constraint="range-[0,1)"),
         "normalized": ParamSpec(name="normalized", types=_bool, default=False)},
    ),
    "approx_group_betweenness": AlgorithmSpec(
        "approx_group_betweenness", "community", "node", ("approx_group_betweenness",), ("int64",), None, "undirected",
        {"groupSize": ParamSpec(name="groupSize", types=_int, default=1, constraint="le-n-minus-1",
                               constraint_source="NetworKit 11.3 ApproxGroupBetweenness.cpp:25-29; see evidence/p0729-networkit-bounds.md"),
         "epsilon": ParamSpec(name="epsilon", types=_number, default=0.1, constraint="positive-finite")},
    ),
    "group_degree": AlgorithmSpec(
        "group_degree", "community", "node", ("group_degree",), ("int64",), None, "undirected",
        {"k": ParamSpec(name="k", types=_int, default=1, constraint="le-n",
                      constraint_source="NetworKit 11.3 GroupDegree.cpp:12-16; see evidence/p0729-networkit-bounds.md"),
         "countGroupNodes": ParamSpec(name="countGroupNodes", types=_bool, default=True)},
    ),
    "group_harmonic_closeness": AlgorithmSpec(
        "group_harmonic_closeness", "community", "node", ("group_harmonic_closeness",), ("int64",), None, "undirected",
        {"k": ParamSpec(name="k", types=_int, default=1, constraint="le-n-minus-1",
                      constraint_source="NetworKit 11.3 GroupHarmonicCloseness.cpp:106-107; see evidence/p0729-networkit-bounds.md")},
    ),
    "group_closeness": AlgorithmSpec(
        "group_closeness", "community", "node", ("group_closeness",), ("int64",), None, "undirected",
        {"k": ParamSpec(name="k", types=_int, default=1, constraint="le-n",
                      constraint_source="NetworKit 11.3 GroupCloseness.cpp:22-25; see evidence/p0729-networkit-bounds.md"),
         "H": ParamSpec(name="H", types=_int, default=0, constraint="non-negative-int")},
    ),
    "group_closeness_local_swaps": AlgorithmSpec(
        "group_closeness_local_swaps", "community", "node", ("group_closeness_local_swaps",), ("int64",), None, "undirected",
        {"group": ParamSpec(name="group", types=_group, default=None, constraint="non-empty-group", required=True),
         "maxSwaps": ParamSpec(name="maxSwaps", types=_int, default=0, constraint="non-negative-int")},
    ),
    "top_closeness": AlgorithmSpec(
        "top_closeness", "community", "node", ("top_closeness",), ("int64",), None, "either",
        {"k": ParamSpec(name="k", types=_int, default=1, constraint="le-n",
                      constraint_source="Graphistry adapter contract: evidence/p0729-networkit-bounds.md, TopCloseness.cpp:24-37"),
         "first_heu": ParamSpec(name="first_heu", types=_bool, default=True), "sec_heu": ParamSpec(name="sec_heu", types=_bool, default=True)},
    ),
    "top_harmonic_closeness": AlgorithmSpec(
        "top_harmonic_closeness", "community", "node", ("top_harmonic_closeness",), ("int64",), None, "either",
        {"k": ParamSpec(name="k", types=_int, default=1, constraint="le-n",
                      constraint_source="NetworKit 11.3 TopHarmonicCloseness.cpp:24-27; see evidence/p0729-networkit-bounds.md"),
         "useNBbound": ParamSpec(name="useNBbound", types=_bool, default=False)},
    ),
    "spectral_partitioner": AlgorithmSpec(
        "spectral_partitioner", "community", "node", ("spectral_partitioner",), ("int64",), None, "undirected",
        {"count": ParamSpec(name="count", types=_int, default=2, constraint="count-plus-one-lt-n",
                          type_error_message="NetworKit spectral_partitioner count must be a positive integer.",
                          constraint_source="NetworKit 11.3 community.pyx:2058 and algebraic.py:176; P0700 runtime receipt; see evidence/p0729-networkit-bounds.md"),
         "balances": ParamSpec(name="balances", types=_bool, default=True)},
    ),
}

_NATIVE_EXECUTIONS = {
    "louvain": (("community", "PLM"), ("getPartition", "getVector"), ()),
    "louvain_map_equation": (
        ("community", "LouvainMapEquation"), ("getPartition", "getVector"),
        (("hierarchical", "hierarchical"), ("maxIterations", "maxIterations"),
         ("parallelizationStrategy", "parallelizationStrategy")),
    ),
    "parallel_leiden": (
        ("community", "ParallelLeiden"), ("getPartition", "getVector"),
        (("randomize", "randomize"), ("iterations", "iterations"), ("gamma", "gamma")),
    ),
    "connected_components": (("components", "ConnectedComponents"), ("getPartition", "getVector"), ()),
    "parallel_connected_components": (("components", "ParallelConnectedComponents"), ("getPartition", "getVector"), ()),
    "weakly_connected_components": (("components", "WeaklyConnectedComponents"), ("getPartition", "getVector"), ()),
    "strongly_connected_components": (("components", "StronglyConnectedComponents"), ("getPartition", "getVector"), ()),
    "local_clustering_coefficient": (("centrality", "LocalClusteringCoefficient"), ("scores",), ()),
    "local_square_clustering_coefficient": (("centrality", "LocalSquareClusteringCoefficient"), ("scores",), ()),
}
NETWORKIT_ALGORITHM_SPECS = {
    name: replace(
        spec,
        native=_NATIVE_EXECUTIONS[name][0],
        native_result=_NATIVE_EXECUTIONS[name][1],
        native_params=_NATIVE_EXECUTIONS[name][2],
    ) if name in _NATIVE_EXECUTIONS else spec
    for name, spec in NETWORKIT_ALGORITHM_SPECS.items()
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
