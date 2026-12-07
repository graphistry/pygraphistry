"""NetworkX-compatible GraphBLAS algorithm adapters."""

from __future__ import annotations

from inspect import signature
from heapq import heapify, heappop, heappush
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from graphistry.Engine import assign_columns, is_polars_df, series_to_numpy
from graphistry.utils._output_column import resolve_output_column
from graphistry.Plottable import Plottable
from graphistry.plugins._cpu_graph_substrate import DenseGraphInput, _zip_equal, guard_output_columns
from graphistry.plugins.graphblas._conversion import _graphblas, _to_graphblas_with_data
from graphistry.plugins.graphblas._registry import (
    GRAPH_ALGORITHMS,
    NODE_BOOL_OUTPUTS,
    NODE_FLOAT_OUTPUTS,
    NODE_INT_OUTPUTS,
    NODE_MULTI_OUTPUTS,
    PAIR_INT_OUTPUTS,
    PAIR_FLOAT_OUTPUTS,
    PAIR_MULTI_OUTPUTS,
    SCALAR_BOOL_OUTPUTS,
    SCALAR_FLOAT_OUTPUTS,
    SCALAR_INT_OUTPUTS,
)

GraphBLASValue = Any


def _graphblas_algorithms() -> GraphBLASValue:
    try:
        import graphblas_algorithms as ga  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "This GraphBLAS algorithm requires graphblas-algorithms; install graphistry[graphblas] on Python 3.9 or newer."
        ) from exc
    return ga


def _run_algorithm(
    algorithm: Optional[GraphBLASValue], graph: GraphBLASValue,
    *args: GraphBLASValue, **kwargs: GraphBLASValue
) -> GraphBLASValue:
    if algorithm is None:
        raise ValueError("This GraphBLAS algorithm uses a Graphistry adapter.")
    return algorithm(graph, *args, **kwargs)


def _node_values(result: GraphBLASValue, node_count: int) -> np.ndarray:
    if isinstance(result, Mapping):
        values = np.zeros(node_count, dtype=np.float64)
        for node, value in result.items():
            index = int(node)
            if 0 <= index < node_count:
                values[index] = value
        return values
    if hasattr(result, "to_dense"):  # hygiene-ok: dynamic-attr -- GraphBLAS vectors expose sparse-only conversion methods.
        return np.asarray(result.to_dense(fill_value=0), dtype=np.float64).reshape(-1)
    return np.asarray(result, dtype=np.float64).reshape(-1)


def _node_float_values(result: GraphBLASValue, node_count: int, *, missing: float = np.inf) -> np.ndarray:
    if isinstance(result, Mapping):
        values = np.full(node_count, missing, dtype=np.float64)
        for node, value in result.items():
            index = int(node)
            if 0 <= index < node_count:
                values[index] = float(value)
        return values
    if hasattr(result, "to_dense"):  # hygiene-ok: dynamic-attr -- GraphBLAS vectors expose sparse-only conversion methods.
        return np.asarray(result.to_dense(fill_value=missing), dtype=np.float64).reshape(-1)
    return np.asarray(result, dtype=np.float64).reshape(-1)


def _node_bool_values(result: GraphBLASValue, node_count: int) -> np.ndarray:
    if isinstance(result, Mapping):
        values = np.zeros(node_count, dtype=bool)
        for node, value in result.items():
            index = int(node)
            if 0 <= index < node_count:
                values[index] = bool(value)
        return values
    if hasattr(result, "to_dense"):  # hygiene-ok: dynamic-attr -- GraphBLAS vectors expose sparse-only conversion methods.
        return np.asarray(result.to_dense(fill_value=False), dtype=bool).reshape(-1)
    return np.asarray(result, dtype=bool).reshape(-1)


def _node_int_values(result: GraphBLASValue, node_count: int, *, missing: int = -1) -> np.ndarray:
    if isinstance(result, Mapping):
        values = np.full(node_count, missing, dtype=np.int64)
        for node, value in result.items():
            index = int(node)
            if 0 <= index < node_count:
                values[index] = int(value)
        return values
    if hasattr(result, "to_dense"):  # hygiene-ok: dynamic-attr -- GraphBLAS vectors expose sparse-only conversion methods.
        return np.asarray(result.to_dense(fill_value=missing), dtype=np.int64).reshape(-1)
    return np.asarray(result, dtype=np.int64).reshape(-1)


def _pair_float_values(result: GraphBLASValue, node_count: int, *, missing: float = 0.0) -> np.ndarray:
    if isinstance(result, np.ndarray):
        return np.asarray(result, dtype=np.float64)
    if hasattr(result, "to_dense"):  # hygiene-ok: dynamic-attr -- GraphBLAS matrices expose sparse-only conversion methods.
        return np.asarray(result.to_dense(fill_value=missing), dtype=np.float64)
    if hasattr(result, "toarray"):  # hygiene-ok: dynamic-attr -- SciPy sparse matrices expose this conversion method.
        return np.asarray(result.toarray(), dtype=np.float64)
    values = np.full((node_count, node_count), missing, dtype=np.float64)
    if isinstance(result, Mapping):
        for source, distances in result.items():
            if not isinstance(distances, Mapping):
                continue
            for destination, distance in distances.items():
                values[int(source), int(destination)] = float(distance)
        return values
    raise TypeError("GraphBLAS pair-distance algorithms must return a matrix or nested mapping.")


def _all_pairs_bellman_ford(ga: GraphBLASValue, graph: GraphBLASValue, node_count: int) -> np.ndarray:
    distances = np.full((node_count, node_count), np.inf, dtype=np.float64)
    for source in range(node_count):
        result = ga.single_source_bellman_ford_path_length(graph, source)
        if hasattr(result, "to_coo"):  # hygiene-ok: dynamic-attr -- GraphBLAS vectors expose coordinate conversion.
            indices, values = result.to_coo()
            distances[source, np.asarray(indices, dtype=np.intp)] = np.asarray(values, dtype=np.float64)
        elif isinstance(result, Mapping):
            for target, distance in result.items():
                distances[source, int(target)] = float(distance)
        else:
            values = np.asarray(result, dtype=np.float64).reshape(-1)
            distances[source, : len(values)] = values
    return distances


def _scalar_graph(data: DenseGraphInput, column: str, value: GraphBLASValue) -> Plottable:
    if data.graph._source is None or data.graph._destination is None:
        raise ValueError("GraphBLAS scalar algorithms require bound edge endpoint columns.")
    nodes = pd.DataFrame({"__graph_metric__": ["graph"], column: [value]})
    edges = pd.DataFrame(columns=[data.graph._source, data.graph._destination])
    result = data.graph.nodes(nodes, "__graph_metric__").edges(
        edges, data.graph._source, data.graph._destination, edge=None
    )
    result._edge = None
    return result


def _original_node_ids(data: DenseGraphInput) -> np.ndarray:
    if data.graph._nodes is None or data.graph._node is None:
        raise ValueError("GraphBLAS algorithms require a bound node table.")
    return series_to_numpy(data.graph._nodes[data.graph._node])


def _core_numbers(data: DenseGraphInput) -> np.ndarray:
    neighbors: list[set[int]] = [set() for _ in data.row_vids]
    for source, target in data.pairs:
        source, target = int(source), int(target)
        if source != target:
            neighbors[source].add(target)
            neighbors[target].add(source)
    degrees = [len(row) for row in neighbors]
    queue = [(degree, node) for node, degree in enumerate(degrees)]
    heapify(queue)
    removed = [False] * len(neighbors)
    values = np.zeros(len(neighbors), dtype=np.int64)
    core = 0
    while queue:
        degree, node = heappop(queue)
        if removed[node] or degree != degrees[node]:
            continue
        removed[node] = True
        core = max(core, degree)
        values[node] = core
        for neighbor in neighbors[node]:
            if not removed[neighbor] and degrees[neighbor] > degree:
                degrees[neighbor] -= 1
                heappush(queue, (degrees[neighbor], neighbor))
    return values


def _betweenness_centrality(
    adjacency: GraphBLASValue,
    node_count: int,
    *,
    directed: bool,
    weighted: bool,
    normalized: bool,
) -> np.ndarray:
    rows, columns, values = adjacency.to_coo(values=True)
    neighbors: list[list[tuple[int, float]]] = [[] for _ in range(node_count)]
    for source, target, value in zip(rows, columns, values):
        weight = float(value) if weighted else 1.0
        if weight <= 0 or not np.isfinite(weight):
            raise ValueError("GraphBLAS betweenness_centrality requires positive finite weights.")
        neighbors[int(source)].append((int(target), weight))
    scores = np.zeros(node_count, dtype=np.float64)
    for source in range(node_count):
        stack: list[int] = []
        predecessors: list[list[int]] = [[] for _ in range(node_count)]
        path_counts = np.zeros(node_count, dtype=np.float64)
        path_counts[source] = 1.0
        distances = np.full(node_count, np.inf, dtype=np.float64)
        distances[source] = 0.0
        if weighted:
            queue: list[tuple[float, int]] = [(0.0, source)]
            settled = np.zeros(node_count, dtype=bool)
            while queue:
                distance, node = heappop(queue)
                if settled[node] or distance > distances[node]:
                    continue
                settled[node] = True
                stack.append(node)
                for neighbor, weight in neighbors[node]:
                    candidate = distance + weight
                    if candidate < distances[neighbor]:
                        distances[neighbor] = candidate
                        path_counts[neighbor] = path_counts[node]
                        predecessors[neighbor] = [node]
                        heappush(queue, (candidate, neighbor))
                    elif candidate == distances[neighbor]:
                        path_counts[neighbor] += path_counts[node]
                        predecessors[neighbor].append(node)
        else:
            queue_nodes = [source]
            for node in queue_nodes:
                stack.append(node)
                for neighbor, _weight in neighbors[node]:
                    if not np.isfinite(distances[neighbor]):
                        distances[neighbor] = distances[node] + 1.0
                        queue_nodes.append(neighbor)
                    if distances[neighbor] == distances[node] + 1.0:
                        path_counts[neighbor] += path_counts[node]
                        predecessors[neighbor].append(node)
        dependency = np.zeros(node_count, dtype=np.float64)
        while stack:
            node = stack.pop()
            if path_counts[node]:
                coefficient = (1.0 + dependency[node]) / path_counts[node]
                for predecessor in predecessors[node]:
                    dependency[predecessor] += path_counts[predecessor] * coefficient
            if node != source:
                scores[node] += dependency[node]
    if not directed:
        scores /= 2.0
    if normalized:
        if node_count <= 2:
            scores[:] = 0.0
        else:
            scores *= (1.0 if directed else 2.0) / ((node_count - 1) * (node_count - 2))
    return scores


def _synthetic_edge_result(data: DenseGraphInput, edges: pd.DataFrame) -> Plottable:
    result = data.graph.edges(edges, data.graph._source, data.graph._destination, edge=None)
    result._edge = None
    return result


def _selected_graph_edges(
    data: DenseGraphInput,
    matrix: GraphBLASValue,
    *,
    directed: bool,
    compact_to_dense: Optional[Mapping[int, int]] = None,
) -> Plottable:
    if data.graph._source is None or data.graph._destination is None:
        raise ValueError("GraphBLAS matrix algorithms require bound edge endpoint columns.")
    if data.graph._edges is None:
        raise ValueError("GraphBLAS matrix algorithms require a bound edge table.")
    selected_rows, selected_columns, _values = matrix.to_coo(values=True)
    if compact_to_dense is not None:
        selected_rows = np.asarray([compact_to_dense[int(row)] for row in selected_rows], dtype=np.int64)
        selected_columns = np.asarray([compact_to_dense[int(column)] for column in selected_columns], dtype=np.int64)
    if directed:
        selected_pairs = {(int(source), int(target)) for source, target in zip(selected_rows, selected_columns)}
        keep = [index for index, (source, target) in enumerate(data.pairs) if (int(source), int(target)) in selected_pairs]
    else:
        selected_pairs = {
            (min(int(source), int(target)), max(int(source), int(target)))
            for source, target in zip(selected_rows, selected_columns)
        }
        keep = [
            index
            for index, (source, target) in enumerate(data.pairs)
            if (min(int(source), int(target)), max(int(source), int(target))) in selected_pairs
        ]
    edge_frame = data.graph._edges[keep] if is_polars_df(data.graph._edges) else data.graph._edges.iloc[keep]
    return data.graph.edges(edge_frame, data.graph._source, data.graph._destination)


def run_graphblas_algorithm(
    self: Plottable,
    alg: str,
    *,
    out_col: Optional[str],
    directed: bool,
    weights: Optional[Union[str, Sequence[float], np.ndarray, pd.Series]],
    params: Optional[Mapping[str, GraphBLASValue]],
) -> Plottable:
    """Run a catalogued high-level algorithm and adapt its result to a graph."""
    ga = _graphblas_algorithms()
    adjacency, data = _to_graphblas_with_data(
        self,
        directed,
        weights,
        validate_nonnegative_finite=alg
        in {
            "betweenness_centrality",
            "eigenvector_centrality",
            "katz_centrality",
            "floyd_warshall",
            "google_matrix",
        },
        validate_finite_weights=alg
        in {
            "all_pairs_bellman_ford_path_length",
            "bellman_ford_path",
            "bellman_ford_path_length",
            "negative_edge_cycle",
            "single_source_bellman_ford_path_length",
            "ego_graph",
        },
        weight_context=f"GraphBLAS {alg}",
    )
    graph_type = ga.DiGraph if directed else ga.Graph
    graph = graph_type(adjacency)
    options = dict(params or {})
    node_ids = _original_node_ids(data)
    node_index = pd.Index(node_ids)
    precomputed_result: Optional[GraphBLASValue] = None
    if alg in PAIR_FLOAT_OUTPUTS and alg != "jaccard" and len(data.row_vids) ** 2 > 1_000_000:
        raise ValueError(f"GraphBLAS {alg} is limited to at most 1,000,000 output pairs.")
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
            if alg == "mutual_weight":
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
    algorithm_name = "pagerank" if alg == "personalized_pagerank" else alg
    custom_algorithms = {
        "connected_components",
        "common_neighbors",
        "jaccard",
        "core_number",
        "betweenness_centrality",
        "all_pairs_bellman_ford_path_length",
    }
    algorithm = None if alg in custom_algorithms else getattr(ga, algorithm_name)  # hygiene-ok: dynamic-attr -- algorithm_name is selected from the validated GraphBLAS registry.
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
        distance = options.get("distance")
        if not isinstance(distance, int) or isinstance(distance, bool) or distance < 0:
            raise ValueError("GraphBLAS descendants_at_distance requires params.distance >= 0.")
    if alg == "single_source_shortest_path_length":
        if weights is not None:
            raise ValueError("GraphBLAS single_source_shortest_path_length is unweighted and does not accept weights.")
        if "source" not in options:
            raise ValueError("GraphBLAS single_source_shortest_path_length requires params.source.")
        cutoff = options.get("cutoff")
        if cutoff is not None and (not isinstance(cutoff, int) or isinstance(cutoff, bool) or cutoff < 0):
            raise ValueError("GraphBLAS single_source_shortest_path_length requires params.cutoff >= 0 or None.")
    if alg == "single_target_shortest_path_length":
        if weights is not None:
            raise ValueError("GraphBLAS single_target_shortest_path_length is unweighted and does not accept weights.")
        if "target" not in options:
            raise ValueError("GraphBLAS single_target_shortest_path_length requires params.target.")
        cutoff = options.get("cutoff")
        if cutoff is not None and (not isinstance(cutoff, int) or isinstance(cutoff, bool) or cutoff < 0):
            raise ValueError("GraphBLAS single_target_shortest_path_length requires params.cutoff >= 0 or None.")
    if alg == "single_source_bellman_ford_path_length":
        if "source" not in options:
            raise ValueError("GraphBLAS single_source_bellman_ford_path_length requires params.source.")
        cutoff = options.get("cutoff")
        if cutoff is not None and (
            isinstance(cutoff, bool)
            or not isinstance(cutoff, (int, float, np.integer, np.floating))
            or not np.isfinite(cutoff)
        ):
            raise ValueError("GraphBLAS single_source_bellman_ford_path_length requires a finite numeric cutoff or None.")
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
        if "nodelist" in options or "name" in options:
            raise ValueError("GraphBLAS google_matrix does not accept params.nodelist or params.name.")
        alpha = options.get("alpha", 0.85)
        if (
            not isinstance(alpha, (int, float, np.integer, np.floating))
            or isinstance(alpha, (bool, np.bool_))
            or not np.isfinite(alpha)
            or not 0 <= alpha <= 1
        ):
            raise ValueError("GraphBLAS google_matrix alpha must be finite and between 0 and 1.")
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
        if options.get("endpoints", False):
            raise ValueError("GraphBLAS betweenness_centrality does not support params.endpoints=True.")
        if "normalized" in options and not isinstance(options["normalized"], bool):
            raise ValueError("GraphBLAS betweenness_centrality params.normalized must be a bool.")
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
    if alg in GRAPH_ALGORITHMS:
        if alg == "ego_graph":
            if out_col is not None:
                raise ValueError("GraphBLAS ego_graph returns a graph and does not accept out_col.")
            if weights is not None:
                if options.get("distance") is not None:
                    raise ValueError("GraphBLAS ego_graph selects weighted mode through the weights argument.")
                options["is_weighted"] = True
            elif options.get("distance") is not None:
                raise ValueError("GraphBLAS ego_graph selects edge weights through the weights argument.")
            result = _run_algorithm(algorithm, graph, **options)
            return _ego_graph_result(data, result)
        if alg == "edge_boundary":
            if out_col is not None:
                raise ValueError("GraphBLAS edge_boundary returns a graph and does not accept out_col.")
            boundary = _run_algorithm(algorithm, graph, **options)
            return _selected_graph_edges(data, boundary, directed=bool(directed))
        if alg in {"complement", "reverse"}:
            if out_col is not None:
                raise ValueError(f"GraphBLAS {alg} returns a graph and does not accept out_col.")
            if weights is not None:
                raise ValueError(f"GraphBLAS {alg} does not accept weights.")
            if alg == "complement":
                node_count = len(data.row_vids)
                possible_pairs = node_count * (node_count - 1)
                rows, columns, _values = adjacency.to_coo(values=True)
                if directed:
                    existing_pairs = int(np.count_nonzero(rows != columns))
                else:
                    possible_pairs //= 2
                    existing_pairs = int(np.count_nonzero(rows < columns))
                pair_count = possible_pairs - existing_pairs
                if pair_count > 1_000_000:
                    raise ValueError("GraphBLAS complement is limited to at most 1,000,000 output pairs.")
            result = _run_algorithm(algorithm, graph, **options)
            return _graph_from_matrix(data, result.matrix, directed=bool(directed))
        if out_col is not None:
            raise ValueError(f"GraphBLAS {alg} returns a graph and does not accept out_col.")
        if directed:
            raise ValueError("GraphBLAS k_truss requires directed=False.")
        if weights is not None:
            raise ValueError("GraphBLAS k_truss is unweighted and does not accept weights.")
        k = options.pop("k", None)
        if not isinstance(k, int) or isinstance(k, bool) or k < 2:
            raise ValueError("GraphBLAS k_truss requires integer params.k >= 2.")
        result = _run_algorithm(algorithm, graph, k, **options)
        compact_to_dense = {int(compact): int(original) for original, compact in result._key_to_id.items()}
        return _selected_graph_edges(data, result.matrix, directed=directed, compact_to_dense=compact_to_dense)
    if alg in NODE_FLOAT_OUTPUTS:
        if alg == "betweenness_centrality":
            result = _betweenness_centrality(
                adjacency,
                len(data.row_vids),
                directed=directed,
                weighted=weights is not None,
                normalized=options.get("normalized", True),
            )
        else:
            result = _run_algorithm(algorithm, graph, **options)
        if alg == "single_source_bellman_ford_path_length":
            values = _node_float_values(result, len(data.row_vids))
        else:
            values = _node_values(result, len(data.row_vids))
        output = resolve_output_column(out_col, NODE_FLOAT_OUTPUTS[alg])
        guard_output_columns(data.graph, output, context=f"GraphBLAS {alg}")
        nodes = data.graph._nodes
        if nodes is None or data.graph._node is None:
            raise ValueError(f"GraphBLAS {alg} requires a bound node table; materialize nodes first.")
        return data.graph.nodes(assign_columns(nodes, {output: values}), data.graph._node)
    if alg in NODE_BOOL_OUTPUTS:
        result = precomputed_result if precomputed_result is not None else _run_algorithm(algorithm, graph, **options)
        if alg == "lowest_common_ancestor":
            values = np.zeros(len(data.row_vids), dtype=bool)
            if result is not None:
                values[int(result)] = True
        else:
            values = _node_bool_values(result, len(data.row_vids))
        output = resolve_output_column(out_col, NODE_BOOL_OUTPUTS[alg])
        reserved = {data.graph._node, data.graph._source, data.graph._destination}
        if output in reserved:
            raise ValueError(f"GraphBLAS {alg} out_col cannot overwrite a node ID or edge endpoint.")
        nodes = data.graph._nodes
        if nodes is None or data.graph._node is None:
            raise ValueError(f"GraphBLAS {alg} requires a bound node table; materialize nodes first.")
        return data.graph.nodes(assign_columns(nodes, {output: values}), data.graph._node)
    if alg in NODE_MULTI_OUTPUTS:
        if out_col is not None:
            raise ValueError(f"GraphBLAS {alg} returns multiple node columns and does not accept out_col.")
        if weights is not None:
            raise ValueError(f"GraphBLAS {alg} is unweighted and does not accept weights.")
        result_values = _run_algorithm(algorithm, graph, **options)
        nodes = data.graph._nodes
        if nodes is None or data.graph._node is None:
            raise ValueError(f"GraphBLAS {alg} requires a bound node table; materialize nodes first.")
        reserved = {data.graph._node, data.graph._source, data.graph._destination}
        columns = NODE_MULTI_OUTPUTS[alg]
        guard_output_columns(data.graph, columns, context=f"GraphBLAS {alg}")
        values = {
            column: _node_values(result, len(data.row_vids))
            for column, result in _zip_equal(columns, result_values, context=f"GraphBLAS {alg}")
        }
        return data.graph.nodes(assign_columns(nodes, values), data.graph._node)
    if alg in NODE_INT_OUTPUTS:
        if alg == "connected_components":
            if directed:
                raise ValueError("GraphBLAS connected_components requires directed=False.")
            if weights is not None:
                raise ValueError("GraphBLAS connected_components is unweighted and does not accept weights.")
            values = np.full(len(data.row_vids), -1, dtype=np.int64)
            label = 0
            for seed in range(len(data.row_vids)):
                if values[seed] >= 0:
                    continue
                members = ga.node_connected_component(graph, seed)
                member_indices, _member_values = members.to_coo()
                values[np.asarray(member_indices, dtype=np.intp)] = label
                label += 1
        elif alg == "bellman_ford_path":
            path = _run_algorithm(algorithm, graph, **options)
            values = np.full(len(data.row_vids), -1, dtype=np.int64)
            for position, node in enumerate(path):
                values[int(node)] = position
        elif alg == "core_number":
            values = _core_numbers(data)
        elif alg == "bfs_layers":
            values = np.full(len(data.row_vids), -1, dtype=np.int64)
            for layer_index, layer in enumerate(_run_algorithm(algorithm, graph, **options)):
                layer_nodes, _layer_values = layer.to_coo()
                values[layer_nodes] = layer_index
        else:
            values = _node_int_values(_run_algorithm(algorithm, graph, **options), len(data.row_vids))
        output = resolve_output_column(out_col, NODE_INT_OUTPUTS[alg])
        guard_output_columns(data.graph, output, context=f"GraphBLAS {alg}")
        nodes = data.graph._nodes
        if nodes is None or data.graph._node is None:
            raise ValueError(f"GraphBLAS {alg} requires a bound node table; materialize nodes first.")
        return data.graph.nodes(assign_columns(nodes, {output: values}), data.graph._node)
    if alg in PAIR_INT_OUTPUTS:
        result = _run_algorithm(algorithm, graph, **options)
        distances = np.asarray(result.to_dense(fill_value=-1), dtype=np.int64)
        sources = np.repeat(node_ids, len(node_ids))
        destinations = np.tile(node_ids, len(node_ids))
        output = resolve_output_column(out_col, PAIR_INT_OUTPUTS[alg])
        guard_output_columns(data.graph, output, context=f"GraphBLAS {alg}")
        edges = pd.DataFrame(
            {
                data.graph._source: sources,
                data.graph._destination: destinations,
                output: distances.reshape(-1),
            }
        )
        return _synthetic_edge_result(data, edges)
    if alg in PAIR_FLOAT_OUTPUTS:
        if alg == "jaccard":
            if data.graph._source is None or data.graph._destination is None:
                raise ValueError("GraphBLAS jaccard requires bound edge endpoint columns.")
            dense_pairs = options["ebunch"]
            output = resolve_output_column(out_col, PAIR_FLOAT_OUTPUTS[alg])
            guard_output_columns(data.graph, output, context="GraphBLAS jaccard")
            edges = pd.DataFrame(
                {
                    data.graph._source: [node_ids[source] for source, _target in dense_pairs],
                    data.graph._destination: [node_ids[target] for _source, target in dense_pairs],
                    output: precomputed_result,
                }
            )
            return _synthetic_edge_result(data, edges)
        if alg == "floyd_warshall":
            result = _run_algorithm(algorithm, graph, is_weighted=weights is not None)
            distances = np.asarray(result.to_dense(fill_value=np.inf), dtype=np.float64)
        elif alg == "all_pairs_bellman_ford_path_length":
            distances = _all_pairs_bellman_ford(ga, graph, len(data.row_vids))
        else:
            if alg == "tournament_matrix" and not ga.is_tournament(graph):
                raise ValueError("GraphBLAS tournament_matrix requires a directed tournament graph.")
            if alg in {
                "laplacian_matrix",
                "normalized_laplacian_matrix",
                "modularity_matrix",
                "directed_modularity_matrix",
            }:
                result = _run_algorithm(algorithm, graph, is_weighted=weights is not None, **options)
            else:
                result = _run_algorithm(algorithm, graph, **options)
            missing = np.inf if alg == "all_pairs_bellman_ford_path_length" else 0.0
            distances = _pair_float_values(result, len(data.row_vids), missing=missing)
        sources = np.repeat(node_ids, len(node_ids))
        destinations = np.tile(node_ids, len(node_ids))
        output = resolve_output_column(out_col, PAIR_FLOAT_OUTPUTS[alg])
        guard_output_columns(data.graph, output, context=f"GraphBLAS {alg}")
        edges = pd.DataFrame(
            {
                data.graph._source: sources,
                data.graph._destination: destinations,
                output: distances.reshape(-1),
            }
        )
        return _synthetic_edge_result(data, edges)
    if alg in PAIR_MULTI_OUTPUTS:
        predecessor_matrix, distance_matrix = _run_algorithm(
            algorithm, graph, is_weighted=weights is not None, compute_predecessors=True
        )
        predecessors = np.asarray(predecessor_matrix.to_dense(fill_value=-1), dtype=np.int64)
        distances = np.asarray(distance_matrix.to_dense(fill_value=np.inf), dtype=np.float64)
        sources = np.repeat(node_ids, len(node_ids))
        destinations = np.tile(node_ids, len(node_ids))
        predecessor_index, distance = PAIR_MULTI_OUTPUTS[alg]
        guard_output_columns(data.graph, (predecessor_index, distance), context=f"GraphBLAS {alg}")
        edges = pd.DataFrame(
            {
                data.graph._source: sources,
                data.graph._destination: destinations,
                predecessor_index: predecessors.reshape(-1),
                distance: distances.reshape(-1),
            }
        )
        return _synthetic_edge_result(data, edges)
    if alg in SCALAR_FLOAT_OUTPUTS or alg in SCALAR_INT_OUTPUTS or alg in SCALAR_BOOL_OUTPUTS:
        result = precomputed_result if precomputed_result is not None else _run_algorithm(algorithm, graph, **options)
        if alg in {"inter_community_edges", "intra_community_edges"} and not directed:
            # GraphBLAS Algorithms counts both symmetric entries in an undirected adjacency matrix.
            result = int(result) // 2
        if alg in SCALAR_FLOAT_OUTPUTS:
            result = float(result)
        default_column = SCALAR_FLOAT_OUTPUTS.get(alg, SCALAR_INT_OUTPUTS.get(alg, SCALAR_BOOL_OUTPUTS.get(alg)))
        if default_column is None:
            raise RuntimeError(f"GraphBLAS {alg} is missing its result-column registry entry.")
        output = out_col or default_column
        guard_output_columns(data.graph, output, context=f"GraphBLAS {alg}")
        if output == "__graph_metric__":
            raise ValueError("GraphBLAS scalar output cannot overwrite its synthetic graph-metric node ID.")
        return _scalar_graph(data, output, result)
    raise ValueError(f"GraphBLAS algorithm {alg!r} is not implemented by the high-level adapter.")


def _graph_from_matrix(data: DenseGraphInput, matrix: GraphBLASValue, *, directed: bool) -> Plottable:
    if data.graph._source is None or data.graph._destination is None:
        raise ValueError("GraphBLAS graph transformations require bound edge endpoint columns.")
    rows, columns, _values = matrix.to_coo(values=True)
    if not directed:
        keep = rows <= columns
        rows, columns = rows[keep], columns[keep]
    node_ids = _original_node_ids(data)
    edges = pd.DataFrame(
        {
            data.graph._source: node_ids[rows],
            data.graph._destination: node_ids[columns],
        }
    )
    return _synthetic_edge_result(data, edges)


def _ego_graph_result(data: DenseGraphInput, result: GraphBLASValue) -> Plottable:
    graph = data.graph
    if graph._nodes is None or graph._node is None or graph._edges is None:
        raise ValueError("GraphBLAS ego_graph requires bound node and edge tables.")
    dense_ids = {int(original) for original in result._key_to_id}
    node_ids = _original_node_ids(data)
    selected_ids = set(node_ids[list(dense_ids)])
    compact_to_dense = {int(compact): int(original) for original, compact in result._key_to_id.items()}
    rows, columns, _values = result.matrix.to_coo(values=True)
    selected_pairs = {(compact_to_dense[int(row)], compact_to_dense[int(column)]) for row, column in zip(rows, columns)}
    keep_edges = [
        index
        for index, (source, destination) in enumerate(data.pairs)
        if (int(source), int(destination)) in selected_pairs or (int(destination), int(source)) in selected_pairs
    ]
    if is_polars_df(graph._nodes):
        nodes = graph._nodes.filter(graph._nodes[graph._node].is_in(list(selected_ids)))
        edges = graph._edges.filter(
            graph._edges[graph._source].is_in(list(selected_ids)) & graph._edges[graph._destination].is_in(list(selected_ids))
        )
    else:
        nodes = graph._nodes.loc[graph._nodes[graph._node].isin(selected_ids)]
        edges = graph._edges.iloc[keep_edges]
    return graph.nodes(nodes, graph._node).edges(edges, graph._source, graph._destination)
