"""NetworkX-compatible GraphBLAS algorithm adapters."""

from __future__ import annotations

from heapq import heapify, heappop, heappush
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from graphistry.Engine import assign_columns, is_polars_df, series_to_numpy
from graphistry.utils._output_column import resolve_output_column
from graphistry.Plottable import Plottable
from graphistry.plugins._cpu_graph_substrate import DenseGraphInput, _zip_equal, guard_output_columns
from graphistry.plugins.graphblas._conversion import _graphblas, _to_graphblas_with_data
from graphistry.plugins.graphblas._validation import (
    validate_graphblas_algorithm_spec,
    validate_graphblas_graph_constraints,
)
from graphistry.plugins.graphblas._registry import (
    DISTANCE_WEIGHT_ALGORITHMS,
    GRAPHBLAS_ALGORITHM_SPECS,
    GRAPH_ALGORITHMS,
    NODE_OUTPUTS,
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
    rows, columns = rows.astype(np.int64, copy=False), columns.astype(np.int64, copy=False)
    if weighted:
        scores = _weighted_dependencies(rows, columns, values, node_count)
    else:
        scores = _unweighted_dependencies(rows, columns, node_count)
    if not directed:
        scores /= 2.0
    if normalized:
        if node_count <= 2:
            scores[:] = 0.0
        else:
            scores *= (1.0 if directed else 2.0) / ((node_count - 1) * (node_count - 2))
    return scores


# (source, node) plus (source, edge) slots that one batch of breadth-first searches may hold
_BETWEENNESS_BATCH_SLOTS = 4_000_000


def _unweighted_dependencies(rows: np.ndarray, columns: np.ndarray, node_count: int) -> np.ndarray:
    """Brandes dependencies summed over every source, many sources searched level by level at once."""
    order = np.argsort(rows, kind="stable")
    targets = columns[order].astype(np.int64, copy=False)
    start = np.searchsorted(rows[order], np.arange(node_count + 1))
    batch = max(1, min(512, _BETWEENNESS_BATCH_SLOTS // max(1, node_count + len(rows))))
    scores = np.zeros(node_count, dtype=np.float64)
    for first in range(0, node_count, batch):
        sources = np.arange(first, min(first + batch, node_count))
        # slot = search number * node_count + node
        roots = np.arange(len(sources)) * node_count + sources
        paths = np.zeros(len(sources) * node_count, dtype=np.float64)
        seen = np.zeros(len(sources) * node_count, dtype=bool)
        paths[roots] = 1.0
        seen[roots] = True
        frontier = roots
        levels: list[tuple[np.ndarray, np.ndarray]] = []  # (predecessor, successor) slots of each level
        while frontier.size:
            nodes = frontier % node_count
            counts = start[nodes + 1] - start[nodes]
            offsets = np.repeat(start[nodes] - np.cumsum(counts) + counts, counts) + np.arange(counts.sum())
            before = np.repeat(frontier, counts)
            after = before - np.repeat(nodes, counts) + targets[offsets]
            unseen = ~seen[after]
            before, after = before[unseen], after[unseen]
            np.add.at(paths, after, paths[before])
            seen[after] = True
            levels.append((before, after))
            frontier = np.unique(after)
        dependency = np.zeros_like(paths)
        for before, after in reversed(levels):
            np.add.at(dependency, before, paths[before] * ((1.0 + dependency[after]) / paths[after]))
        dependency[roots] = 0.0
        scores += dependency.reshape(len(sources), node_count).sum(axis=0)
    return scores


def _weighted_dependencies(rows: np.ndarray, columns: np.ndarray, values: np.ndarray, node_count: int) -> np.ndarray:
    """Brandes with Dijkstra, on plain lists rather than element-by-element NumPy indexing."""
    neighbors: list[list[tuple[int, float]]] = [[] for _ in range(node_count)]
    for source, target, value in zip(rows.tolist(), columns.tolist(), values.tolist()):
        weight = float(value)
        if weight <= 0 or not np.isfinite(weight):
            raise ValueError("GraphBLAS betweenness_centrality requires positive finite weights.")
        neighbors[source].append((target, weight))
    scores = [0.0] * node_count
    infinity = float("inf")
    for source in range(node_count):
        stack: list[int] = []
        predecessors: list[list[int]] = [[] for _ in range(node_count)]
        path_counts = [0.0] * node_count
        path_counts[source] = 1.0
        distances = [infinity] * node_count
        distances[source] = 0.0
        queue: list[tuple[float, int]] = [(0.0, source)]
        settled = [False] * node_count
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
        dependency = [0.0] * node_count
        while stack:
            node = stack.pop()
            if path_counts[node]:
                coefficient = (1.0 + dependency[node]) / path_counts[node]
                for predecessor in predecessors[node]:
                    dependency[predecessor] += path_counts[predecessor] * coefficient
            if node != source:
                scores[node] += dependency[node]
    return np.array(scores, dtype=np.float64)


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
        lightest_parallel_edge=alg in DISTANCE_WEIGHT_ALGORITHMS,
    )
    if alg in {"square_clustering", "bethe_hessian_matrix"}:
        adjacency = adjacency.apply("one").new()  # one edge per node pair, not a parallel-edge count
    if alg == "square_clustering":
        adjacency = adjacency.select("offdiag").new()  # graphblas-algorithms miscounts self-loops
    graph_type = ga.DiGraph if directed else ga.Graph
    graph = graph_type(adjacency)
    options = dict(params or {})
    node_ids = _original_node_ids(data)
    node_index = pd.Index(node_ids)
    options, precomputed_result, algorithm = validate_graphblas_algorithm_spec(
        GRAPHBLAS_ALGORITHM_SPECS[alg],
        ga=ga,
        graph=graph,
        data=data,
        adjacency=adjacency,
        directed=directed,
        weights=weights,
        out_col=out_col,
        options=options,
        node_ids=node_ids,
        node_index=node_index,
        run_algorithm=_run_algorithm,
    )
    if alg == "katz_centrality":
        beta = options.get("beta", 1.0)
        if np.isscalar(beta):
            gb = _graphblas()
            options["beta"] = gb.Vector.from_dense(
                np.full(len(data.row_vids), float(beta), dtype=np.float64),
                dtype=gb.dtypes.FP64,
            )
    if alg in GRAPH_ALGORITHMS or alg == "edge_boundary":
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
            validate_graphblas_graph_constraints(
                GRAPHBLAS_ALGORITHM_SPECS[alg],
                phase="execute",
                directed=directed,
                weights=weights,
            )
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
        validate_graphblas_graph_constraints(
            GRAPHBLAS_ALGORITHM_SPECS[alg],
            phase="execute",
            directed=directed,
            weights=weights,
        )
        k = options.pop("k", None)
        if not isinstance(k, int) or isinstance(k, bool) or k < 2:
            raise ValueError("GraphBLAS k_truss requires integer params.k >= 2.")
        result = _run_algorithm(algorithm, graph, k, **options)
        compact_to_dense = {int(compact): int(original) for original, compact in result._key_to_id.items()}
        return _selected_graph_edges(data, result.matrix, directed=directed, compact_to_dense=compact_to_dense)
    if alg in NODE_OUTPUTS:
        output_type, default_output = NODE_OUTPUTS[alg]
        if output_type == "float64":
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
            values = (
                _node_float_values(result, len(data.row_vids))
                if alg == "single_source_bellman_ford_path_length"
                else _node_values(result, len(data.row_vids))
            )
        elif output_type == "bool":
            result = precomputed_result if precomputed_result is not None else _run_algorithm(algorithm, graph, **options)
            if alg == "lowest_common_ancestor":
                values = np.zeros(len(data.row_vids), dtype=bool)
                if result is not None:
                    values[int(result)] = True
            else:
                values = _node_bool_values(result, len(data.row_vids))
        else:
            if alg == "connected_components":
                validate_graphblas_graph_constraints(
                    GRAPHBLAS_ALGORITHM_SPECS[alg],
                    phase="execute",
                    directed=directed,
                    weights=weights,
                )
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
        output = resolve_output_column(out_col, default_output)
        if output_type == "bool" and output in {data.graph._node, data.graph._source, data.graph._destination}:
            raise ValueError(f"GraphBLAS {alg} out_col cannot overwrite a node ID or edge endpoint.")
        guard_output_columns(data.graph, output, context=f"GraphBLAS {alg}")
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
        columns = NODE_MULTI_OUTPUTS[alg]
        guard_output_columns(data.graph, columns, context=f"GraphBLAS {alg}")
        values = {
            column: _node_values(result, len(data.row_vids))
            for column, result in _zip_equal(columns, result_values, context=f"GraphBLAS {alg}")
        }
        return data.graph.nodes(assign_columns(nodes, values), data.graph._node)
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
