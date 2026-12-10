"""GraphBLAS algorithm input validation and graph-context preparation."""

from __future__ import annotations

from inspect import signature
from typing import Any, Mapping, Optional

import numpy as np
import pandas as pd

from graphistry.plugins._algorithm_spec import AlgorithmSpec
from graphistry.plugins._cpu_graph_substrate import DenseGraphInput
from graphistry.plugins.graphblas._conversion import _graphblas
from graphistry.plugins.graphblas._registry import GRAPHBLAS_ALGORITHM_SPECS


def _parameter_constraint_valid(name: Optional[str], value: Any) -> bool:
    if name is None:
        return True
    if name == "non-negative-int":
        return isinstance(value, int) and not isinstance(value, bool) and value >= 0
    if name == "non-negative-int-or-none":
        return value is None or (
            isinstance(value, int) and not isinstance(value, bool) and value >= 0
        )
    if name == "finite-number-or-none":
        return value is None or (
            isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, (bool, np.bool_))
            and bool(np.isfinite(value))
        )
    if name == "finite-range-[0,1]":
        return (
            isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, (bool, np.bool_))
            and bool(np.isfinite(value))
            and 0 <= value <= 1
        )
    if name == "must-be-falsey":
        return not bool(value)
    if name == "unsupported":
        return False
    return True


def validate_graphblas_param_specs(
    spec: AlgorithmSpec, options: Mapping[str, Any]
) -> None:
    """Apply declared required, type, and simple scalar constraints."""
    for name, declaration in spec.params.items():
        present = name in options
        if not present:
            if declaration.required and declaration.required_error_message is not None:
                raise ValueError(declaration.required_error_message)
            continue
        value = options[name]
        if declaration.type_error_message is not None or declaration.constraint_error_message is not None:
            if not isinstance(value, declaration.types) or (
                bool not in declaration.types and isinstance(value, (bool, np.bool_))
            ):
                message = declaration.type_error_message or declaration.constraint_error_message
                if message is not None:
                    raise ValueError(message)
        constraint = declaration.constraint
        if constraint is not None and declaration.constraint_error_message is not None:
            primary_constraint = constraint.split(";", 1)[0].strip()
            if not _parameter_constraint_valid(primary_constraint, value):
                raise ValueError(declaration.constraint_error_message)


def validate_graphblas_call_spec(
    spec: AlgorithmSpec,
    *,
    params: Optional[Mapping[str, object]],
    directed: Optional[bool],
    out_col: Optional[str],
    weights: Any,
    damping: Any,
    max_iter: Any,
    tol: Any,
) -> tuple[bool, bool, Any, dict[str, Any], Any, Any, Any]:
    """Validate top-level dispatch and PageRank options from the selected spec."""
    alg = spec.name
    if weights is not None and params is not None and "weights" in params:
        raise ValueError("GraphBLAS weights cannot be specified both at top level and in params.")
    if directed is None:
        directed = spec.directedness != "undirected-default"

    if alg not in {"pagerank", "triangles"}:
        if not isinstance(directed, bool):
            raise ValueError("GraphBLAS directed must be a bool; pass True or False.")
        if not isinstance(out_col, (str, type(None))) or out_col == "":
            raise ValueError("GraphBLAS out_col must be a non-empty string or None.")
        algorithm_params = dict(params or {})
        if "weights" in algorithm_params:
            weights = algorithm_params.pop("weights")
        return True, directed, weights, algorithm_params, damping, max_iter, tol

    if params is not None:
        # Triangles historically run the PageRank parameter checks before the
        # later "no params" rejection, preserving error precedence.
        param_specs = spec.params if alg == "pagerank" else GRAPHBLAS_ALGORITHM_SPECS["pagerank"].params
        supported = set(param_specs)
        unsupported = set(params) - supported
        if unsupported:
            raise ValueError(
                f"unsupported GraphBLAS parameters: {sorted(unsupported)}; remove them or use damping, max_iter, tol, and weights for PageRank."
            )
        values = {"damping": damping, "max_iter": max_iter, "tol": tol, "weights": weights}
        for name, declaration in param_specs.items():
            value = params.get(name, values[name])
            if name == "weights":
                if value is not None and not isinstance(value, declaration.types):
                    raise ValueError(declaration.type_error_message)
            elif not isinstance(value, declaration.types) or isinstance(value, bool):
                raise ValueError(declaration.type_error_message)
            values[name] = value
        damping = float(values["damping"])
        max_iter = values["max_iter"]
        tol = float(values["tol"])
        weights = values["weights"]

    if alg == "triangles" and (weights is not None or params):
        raise ValueError(
            "GraphBLAS triangles do not accept PageRank parameters or weights; remove those arguments, or call pagerank for weighted/damped computation."
        )
    if not isinstance(out_col, (str, type(None))) or out_col == "":
        raise ValueError("GraphBLAS out_col must be a non-empty string or None; choose a separate output column name.")
    if not isinstance(directed, bool):
        raise ValueError("GraphBLAS directed must be a bool; pass True or False.")
    if alg == "pagerank":
        if "range-[0,1]" in (spec.params["damping"].constraint or "") and (
            not isinstance(damping, (int, float)) or isinstance(damping, bool) or not 0 <= damping <= 1
        ):
            raise ValueError("GraphBLAS PageRank damping must be between 0 and 1; pass a value in that range.")
        if "positive-int" in (spec.params["max_iter"].constraint or "") and (
            not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter <= 0
        ):
            raise ValueError("GraphBLAS PageRank max_iter must be a positive integer; increase it or use the default.")
        if "positive-finite" in (spec.params["tol"].constraint or "") and (
            not isinstance(tol, (int, float)) or isinstance(tol, bool) or not np.isfinite(tol) or tol <= 0
        ):
            raise ValueError("GraphBLAS PageRank tol must be positive and finite; pass a finite value greater than zero.")
    if alg == "triangles" and "directed-false" in spec.graph_constraints and directed:
        raise ValueError("GraphBLAS triangles require directed=False; pass directed=False for undirected triangle counts.")
    return False, directed, weights, {}, damping, max_iter, tol


def validate_graphblas_algorithm_spec(
    spec: AlgorithmSpec,
    *,
    ga: Any,
    graph: Any,
    data: DenseGraphInput,
    adjacency: Any,
    directed: bool,
    weights: Any,
    out_col: Optional[str],
    options: dict[str, Any],
    node_ids: Any,
    node_index: pd.Index,
    run_algorithm: Any,
) -> tuple[dict[str, Any], Any, Any]:
    """Validate and prepare GraphBLAS parameters without changing legacy errors."""
    alg = spec.name
    precomputed_result: Any = None
    if (
        "output-pairs-at-most-1000000" in spec.graph_constraints
        and len(data.row_vids) ** 2 > 1_000_000
    ):
        message = (spec.graph_constraint_messages or {}).get(
            "output-pairs-at-most-1000000",
            f"GraphBLAS {alg} is limited to at most 1,000,000 output pairs.",
        )
        raise ValueError(message)
    if alg in {
        "adjacency_matrix",
        "laplacian_matrix",
        "normalized_laplacian_matrix",
        "modularity_matrix",
        "directed_modularity_matrix",
        "bethe_hessian_matrix",
    }:
        if options:
            if alg == "bethe_hessian_matrix" and set(options) == {"r"}:
                pass
            else:
                raise ValueError(f"GraphBLAS {alg} does not accept params in this adapter.")
        if alg in {"modularity_matrix", "bethe_hessian_matrix"} and directed:
            raise ValueError(f"GraphBLAS {alg} requires directed=False.")
        if alg == "directed_modularity_matrix" and not directed:
            raise ValueError("GraphBLAS directed_modularity_matrix requires directed=True.")
        if alg == "bethe_hessian_matrix" and weights is not None:
            raise ValueError("GraphBLAS bethe_hessian_matrix does not accept edge weights.")
    if alg in {"inter_community_edges", "intra_community_edges"}:
        partition = options.get("partition")
        if not isinstance(partition, (list, tuple)):
            raise ValueError(f"GraphBLAS {alg} requires params.partition as a collection of node collections.")
        assigned: set[int] = set()
        dense_partition = []
        for community in partition:
            if not isinstance(community, (list, tuple, set, frozenset)):
                raise ValueError(f"GraphBLAS {alg} params.partition entries must be node collections.")
            unknown_nodes = set(community) - set(node_index)
            if unknown_nodes:
                raise ValueError(
                    f"GraphBLAS {alg} params.partition contains unknown node IDs: {sorted(unknown_nodes, key=repr)!r}."
                )
            dense_community = {int(node_index.get_loc(node)) for node in community}
            if assigned.intersection(dense_community):
                raise ValueError(f"GraphBLAS {alg} params.partition communities must be disjoint.")
            assigned.update(dense_community)
            dense_partition.append(dense_community)
        if assigned != set(range(len(data.row_vids))):
            raise ValueError(f"GraphBLAS {alg} params.partition must cover every graph node exactly once.")
        options["partition"] = [
            graph.set_to_vector(sorted(community)) for community in dense_partition
        ]
    for key in ("source", "target", "node", "n", "node1", "node2", "default", "u", "v", "s", "t"):
        if key not in options:
            continue
        value = options[key]
        if value is None and key == "default":
            continue
        if value not in node_index:
            declaration = spec.params.get(key)
            if declaration is not None and declaration.constraint == "known-node-id-or-zero-if-unknown":
                precomputed_result = 0.0
                continue
            raise ValueError(f"GraphBLAS {alg} {key} node {value!r} is not in the graph.")
        options[key] = int(node_index.get_loc(value))
    if alg == "bfs_layers":
        if weights is not None:
            raise ValueError("GraphBLAS bfs_layers is unweighted and does not accept weights.")
        sources = options.get("sources")
        if isinstance(sources, (list, tuple, set)):
            unknown_sources = set(sources) - set(node_index)
            if unknown_sources:
                raise ValueError(
                    f"GraphBLAS bfs_layers sources contain unknown node IDs: {sorted(unknown_sources, key=repr)!r}."
                )
            options["sources"] = [int(node_index.get_loc(node)) for node in sources]
        elif sources in node_index:
            options["sources"] = int(node_index.get_loc(sources))
        else:
            raise ValueError("GraphBLAS bfs_layers requires params.sources as a node ID or node collection.")
    algorithm_name = spec.runtime_name or alg
    algorithm = None if spec.custom_adapter else getattr(ga, algorithm_name)  # hygiene-ok: dynamic-attr -- algorithm_name is selected from the validated GraphBLAS registry.
    if alg in {
        "edge_boundary",
        "node_boundary",
        "cut_size",
        "volume",
        "normalized_cut_size",
        "conductance",
        "edge_expansion",
        "mixing_expansion",
        "node_expansion",
        "boundary_expansion",
    }:
        if alg in {"edge_boundary", "node_boundary"} and weights is not None:
            raise ValueError(f"GraphBLAS {alg} does not accept edge weights.")
        if alg == "edge_boundary" and options.get("is_weighted", False):
            raise ValueError("GraphBLAS edge_boundary does not expose weighted boundaries.")
        if alg in {
            "cut_size",
            "volume",
            "normalized_cut_size",
            "conductance",
            "edge_expansion",
            "mixing_expansion",
            "node_expansion",
            "boundary_expansion",
        }:
            node_key = "S"
            if node_key not in options:
                raise ValueError(f"GraphBLAS {alg} requires params.S as a node collection.")
            if alg in {"cut_size", "normalized_cut_size", "conductance", "edge_expansion", "mixing_expansion"} and options.get("T") is None:
                selected_nodes = options[node_key]
                if not isinstance(selected_nodes, (list, tuple, set)):
                    raise ValueError(f"GraphBLAS {alg} params.S must be a node collection.")
                selected_set = set(selected_nodes)
                options["T"] = [node for node in node_ids if node not in selected_set]
            node_set_names = [node_key]
            if (
                alg in {"cut_size", "normalized_cut_size", "conductance", "edge_expansion", "mixing_expansion"}
                and options.get("T") is not None
            ):
                node_set_names.append("T")
            if alg not in {"cut_size", "volume"} and weights is not None:
                raise ValueError(f"GraphBLAS {alg} does not accept edge weights.")
            if alg == "volume":
                requested_weighted = options.pop("weighted", None)
                if requested_weighted is not None and (
                    not isinstance(requested_weighted, bool) or requested_weighted != (weights is not None)
                ):
                    raise ValueError("GraphBLAS volume weighted mode is determined by the weights argument.")
                options["weighted"] = weights is not None
            elif alg == "cut_size":
                requested_weighted = options.pop("is_weighted", None)
                if requested_weighted is not None and (
                    not isinstance(requested_weighted, bool) or requested_weighted != (weights is not None)
                ):
                    raise ValueError("GraphBLAS cut_size weighted mode is determined by the weights argument.")
                options["is_weighted"] = weights is not None
            elif "is_weighted" in options:
                requested_weighted = options.pop("is_weighted")
                if requested_weighted:
                    raise ValueError(f"GraphBLAS {alg} does not support is_weighted=True.")
        else:
            node_set_names = ["nbunch1"]
        if alg == "edge_boundary":
            if options.get("nbunch2") is not None:
                node_set_names.append("nbunch2")
        elif alg == "node_boundary" and options.get("mask") is not None:
            node_set_names.append("mask")
        for key in node_set_names:
            node_set = options.get(key)
            if not isinstance(node_set, (list, tuple, set)):
                raise ValueError(f"GraphBLAS {alg} params.{key} must be a node collection.")
            unknown_nodes = set(node_set) - set(node_index)
            if unknown_nodes:
                raise ValueError(
                    f"GraphBLAS {alg} params.{key} contains unknown node IDs: {sorted(unknown_nodes, key=repr)!r}."
                )
            indices = np.asarray(sorted({int(node_index.get_loc(node)) for node in node_set}), dtype=np.int64)
            gb = _graphblas()
            options[key] = gb.Vector.from_coo(
                indices,
                np.ones(len(indices), dtype=np.bool_),
                size=len(data.row_vids),
                dtype=gb.dtypes.BOOL,
            )
    if alg == "is_simple_path":
        path = options.get("nodes")
        if not isinstance(path, (list, tuple)):
            raise ValueError("GraphBLAS is_simple_path requires params.nodes as a list or tuple.")
        if any(node not in node_index for node in path):
            precomputed_result = False
        else:
            options["nodes"] = [int(node_index.get_loc(node)) for node in path]
    if alg == "is_dominating_set":
        if directed:
            raise ValueError("GraphBLAS is_dominating_set requires directed=False.")
        nbunch = options.get("nbunch")
        if not isinstance(nbunch, (list, tuple, set)):
            raise ValueError("GraphBLAS is_dominating_set requires params.nbunch as a node collection.")
        unknown_nodes = set(nbunch) - set(node_index)
        if unknown_nodes:
            raise ValueError(
                f"GraphBLAS is_dominating_set nbunch contains unknown node IDs: {sorted(unknown_nodes, key=repr)!r}."
            )
        dense_nodes = [int(node_index.get_loc(node)) for node in nbunch]
        options["nbunch"] = graph.set_to_vector(dense_nodes)
    if alg == "common_neighbors":
        if directed:
            raise ValueError("GraphBLAS common_neighbors requires directed=False.")
        if weights is not None:
            raise ValueError("GraphBLAS common_neighbors is unweighted and does not accept weights.")
        if set(options) != {"u", "v"}:
            raise ValueError("GraphBLAS common_neighbors requires params.u and params.v.")
        neighbor_sets: list[set[int]] = [set() for _ in data.row_vids]
        for source, target in data.pairs:
            neighbor_sets[int(source)].add(int(target))
            neighbor_sets[int(target)].add(int(source))
        shared = neighbor_sets[options["u"]].intersection(neighbor_sets[options["v"]])
        values = np.zeros(len(data.row_vids), dtype=bool)
        if shared:
            values[list(shared)] = True
        precomputed_result = values
    if alg == "jaccard":
        if directed:
            raise ValueError("GraphBLAS jaccard requires directed=False.")
        if weights is not None:
            raise ValueError("GraphBLAS jaccard is unweighted and does not accept weights.")
        ebunch = options.get("ebunch")
        if not isinstance(ebunch, (list, tuple)):
            raise ValueError("GraphBLAS jaccard requires params.ebunch as a collection of node-ID pairs.")
        if len(ebunch) > 1_000_000:
            raise ValueError("GraphBLAS jaccard accepts at most 1,000,000 candidate pairs.")
        dense_pairs = []
        for pair in ebunch:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError("GraphBLAS jaccard params.ebunch entries must be node-ID pairs.")
            source, target = pair
            if source == target:
                raise ValueError("GraphBLAS jaccard candidate pairs must contain distinct node IDs.")
            if source not in node_index or target not in node_index:
                raise ValueError(f"GraphBLAS jaccard pair {pair!r} contains a node ID not in the graph.")
            dense_pairs.append((int(node_index.get_loc(source)), int(node_index.get_loc(target))))
        options["ebunch"] = dense_pairs
        neighbor_sets = [set() for _ in data.row_vids]
        for source, target in data.pairs:
            neighbor_sets[int(source)].add(int(target))
            neighbor_sets[int(target)].add(int(source))
        scores = []
        for source, target in dense_pairs:
            union = neighbor_sets[source] | neighbor_sets[target]
            scores.append(len(neighbor_sets[source] & neighbor_sets[target]) / len(union) if union else 0.0)
        precomputed_result = scores
    if alg == "core_number":
        if directed:
            raise ValueError("GraphBLAS core_number requires directed=False.")
        if weights is not None:
            raise ValueError("GraphBLAS core_number is unweighted and does not accept weights.")
    if alg == "descendants_at_distance":
        if weights is not None:
            raise ValueError("GraphBLAS descendants_at_distance is unweighted and does not accept weights.")
        validate_graphblas_param_specs(spec, options)
    if alg == "single_source_shortest_path_length":
        if weights is not None:
            raise ValueError("GraphBLAS single_source_shortest_path_length is unweighted and does not accept weights.")
        validate_graphblas_param_specs(spec, options)
    if alg == "single_target_shortest_path_length":
        if weights is not None:
            raise ValueError("GraphBLAS single_target_shortest_path_length is unweighted and does not accept weights.")
        validate_graphblas_param_specs(spec, options)
    if alg == "single_source_bellman_ford_path_length":
        validate_graphblas_param_specs(spec, options)
    if alg == "lowest_common_ancestor":
        if weights is not None:
            raise ValueError("GraphBLAS lowest_common_ancestor is unweighted and does not accept weights.")
        if directed is False:
            raise ValueError("GraphBLAS lowest_common_ancestor requires directed=True on a DAG.")
        if "node1" not in options or "node2" not in options:
            raise ValueError("GraphBLAS lowest_common_ancestor requires params.node1 and params.node2.")
    if alg == "all_pairs_shortest_path_length":
        if weights is not None:
            raise ValueError("GraphBLAS all_pairs_shortest_path_length is unweighted and does not accept weights.")
        cutoff = options.get("cutoff")
        if cutoff is not None and (not isinstance(cutoff, int) or isinstance(cutoff, bool) or cutoff < 0):
            raise ValueError("GraphBLAS all_pairs_shortest_path_length requires params.cutoff >= 0 or None.")
        unsupported = set(options) - {"cutoff"}
        if unsupported:
            raise ValueError(f"unsupported GraphBLAS all_pairs_shortest_path_length parameters: {sorted(unsupported)}.")
        node_count = len(data.row_vids)
        if node_count * node_count > 1_000_000:
            raise ValueError("GraphBLAS all_pairs_shortest_path_length is limited to at most 1,000,000 node pairs.")
    if alg == "all_pairs_bellman_ford_path_length":
        unsupported = set(options) - {"weight"}
        if unsupported:
            raise ValueError(
                f"GraphBLAS all_pairs_bellman_ford_path_length accepts only the weight parameter; got {sorted(unsupported)}."
            )
        if "weight" in options:
            raise ValueError(
                "GraphBLAS all_pairs_bellman_ford_path_length uses the Graphistry weights argument; "
                "params.weight is unsupported."
            )
        if len(data.row_vids) ** 2 > 1_000_000:
            raise ValueError("GraphBLAS all_pairs_bellman_ford_path_length is limited to 1,000,000 output pairs.")
    if alg == "floyd_warshall":
        unsupported = set(options) - {"permutation"}
        if unsupported:
            raise ValueError(f"unsupported GraphBLAS floyd_warshall parameters: {sorted(unsupported)}.")
        if "permutation" in options:
            raise ValueError("GraphBLAS floyd_warshall does not expose params.permutation.")
        node_count = len(data.row_vids)
        if node_count * node_count > 1_000_000:
            raise ValueError("GraphBLAS floyd_warshall is limited to at most 1,000,000 output pairs.")
    if alg == "floyd_warshall_predecessor_and_distance":
        if out_col is not None:
            raise ValueError("GraphBLAS floyd_warshall_predecessor_and_distance returns multiple columns and rejects out_col.")
        unsupported = set(options) - {"permutation"}
        if unsupported or "permutation" in options:
            raise ValueError("GraphBLAS floyd_warshall_predecessor_and_distance accepts no params.")
        if len(data.row_vids) ** 2 > 1_000_000:
            raise ValueError("GraphBLAS floyd_warshall_predecessor_and_distance is limited to 1,000,000 output pairs.")
    if alg == "google_matrix":
        if len(data.row_vids) ** 2 > 1_000_000:
            raise ValueError("GraphBLAS google_matrix is limited to at most 1,000,000 output pairs.")
        validate_graphblas_param_specs(spec, options)
        alpha = options.get("alpha", 0.85)
        options["alpha"] = float(alpha)
        gb = _graphblas()
        for key in ("personalization", "dangling"):
            preferences = options.get(key)
            if preferences is None:
                continue
            if not isinstance(preferences, Mapping) or not preferences:
                raise ValueError(f"GraphBLAS google_matrix params.{key} must be a non-empty node-to-weight mapping.")
            unknown_nodes = set(preferences) - set(node_index)
            if unknown_nodes:
                raise ValueError(
                    f"GraphBLAS google_matrix params.{key} contains unknown node IDs: {sorted(unknown_nodes, key=repr)!r}."
                )
            indices = np.asarray([int(node_index.get_loc(node)) for node in preferences], dtype=np.int64)
            values = np.asarray(list(preferences.values()), dtype=np.float64)
            if not np.isfinite(values).all() or (values < 0).any() or float(values.sum()) <= 0:
                raise ValueError(
                    f"GraphBLAS google_matrix params.{key} values must be finite, non-negative, and sum to a positive value."
                )
            options[key] = gb.Vector.from_coo(
                indices,
                values,
                size=len(data.row_vids),
                dtype=gb.dtypes.FP64,
            )
    if alg == "tournament_matrix":
        if not directed:
            raise ValueError("GraphBLAS tournament_matrix requires directed=True.")
        if weights is not None:
            raise ValueError("GraphBLAS tournament_matrix does not accept edge weights.")
        if len(data.row_vids) ** 2 > 1_000_000:
            raise ValueError("GraphBLAS tournament_matrix is limited to at most 1,000,000 output pairs.")
    if alg == "adjacency_matrix":
        options["is_weighted"] = weights is not None
    if alg == "betweenness_centrality":
        unsupported = set(options) - {"normalized", "endpoints"}
        if unsupported:
            raise ValueError(f"unsupported GraphBLAS betweenness_centrality parameters: {sorted(unsupported)}.")
        validate_graphblas_param_specs(spec, options)
    if alg == "all_pairs_bellman_ford_path_length":
        algorithm = None
    if alg == "square_clustering":
        if directed:
            raise ValueError("GraphBLAS square_clustering requires directed=False.")
        if weights is not None:
            raise ValueError("GraphBLAS square_clustering is unweighted and does not accept weights.")
    if alg == "total_triangles":
        if directed:
            raise ValueError("GraphBLAS total_triangles requires directed=False.")
        if weights is not None:
            raise ValueError("GraphBLAS total_triangles is unweighted and does not accept weights.")
    if alg == "node_connected_component":
        if directed:
            raise ValueError("GraphBLAS node_connected_component requires directed=False.")
        if weights is not None:
            raise ValueError("GraphBLAS node_connected_component is unweighted and does not accept weights.")
    if alg == "personalized_pagerank":
        personalization = options.get("personalization")
        if not isinstance(personalization, Mapping) or not personalization:
            raise ValueError("GraphBLAS personalized_pagerank requires a non-empty params.personalization mapping.")
        unknown_nodes = set(personalization) - set(node_index)
        if unknown_nodes:
            raise ValueError(
                "GraphBLAS personalized_pagerank personalization contains unknown node IDs: "
                f"{sorted(unknown_nodes, key=repr)!r}."
            )
        preferences = np.asarray(list(personalization.values()), dtype=np.float64)
        if not np.isfinite(preferences).all() or (preferences < 0).any():
            raise ValueError("GraphBLAS personalized_pagerank preference weights must be finite and non-negative.")
        if float(preferences.sum()) <= 0:
            raise ValueError("GraphBLAS personalized_pagerank preference weights must sum to a positive value.")
        gb = _graphblas()
        indices = np.asarray([int(node_index.get_loc(node)) for node in personalization], dtype=np.int64)
        options["personalization"] = gb.Vector.from_coo(
            indices,
            preferences,
            size=len(data.row_vids),
            dtype=gb.dtypes.FP64,
        )
    accepted = set(signature(algorithm).parameters) - {"G"} if algorithm is not None else set()
    if alg == "betweenness_centrality":
        accepted = {"normalized", "endpoints"}
    allowed = accepted | ({"k"} if alg == "k_truss" else set())
    if alg == "common_neighbors":
        allowed |= {"u", "v"}
    if alg == "jaccard":
        allowed |= {"ebunch"}
    if alg == "reciprocity":
        allowed.discard("mask")
    unsupported = set(options) - allowed
    if unsupported:
        raise ValueError(f"unsupported GraphBLAS {alg} parameters: {sorted(unsupported)}.")

    return options, precomputed_result, algorithm
