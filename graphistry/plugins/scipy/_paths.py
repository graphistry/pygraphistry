"""Sparse adjacency and path-specific helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, Mapping, Optional, Tuple, Union

import numpy as np
import pandas as pd

from graphistry.Engine import assign_columns, is_polars_df
from graphistry.Plottable import Plottable
from ._conversion import WeightInput, _to_scipy_with_data
from ._structure import selected_path_rows
from ._traversal import tree_coordinate_pairs

from graphistry.plugins._cpu_graph_substrate import DenseGraphInput, _zip_equal, guard_output_columns

if TYPE_CHECKING:
    from scipy.sparse import csr_matrix


def _shortest_path_adjacency(
    data: DenseGraphInput, directed: bool, csr_matrix_type: type["csr_matrix"]
) -> "csr_matrix":
    """Build a simple weighted graph, using the lightest parallel-edge weight."""
    raw_weights = data.weight_values
    weights = np.ones(len(data.pairs), dtype=np.float64) if raw_weights is None else np.asarray(raw_weights, dtype=np.float64)
    if not np.isfinite(weights).all():
        raise ValueError("SciPy shortest-path weights must be finite.")
    edge_weights: dict[tuple[int, int], float] = {}
    for (source, target), weight in _zip_equal(data.pairs, weights, context="weighted adjacency"):
        left, right = int(source), int(target)
        key = (left, right) if directed or left <= right else (right, left)
        edge_weights[key] = min(edge_weights.get(key, float("inf")), float(weight))
    rows: list[int] = []
    columns: list[int] = []
    values: list[float] = []
    for (source, target), weight in edge_weights.items():
        rows.append(source)
        columns.append(target)
        values.append(weight)
        if not directed and source != target:
            rows.append(target)
            columns.append(source)
            values.append(weight)
    return csr_matrix_type(
        (np.asarray(values, dtype=np.float64), (rows, columns)),
        shape=(len(data.row_vids), len(data.row_vids)),
    )


def run_path_graph_algorithm(
    self: Plottable,
    alg: str,
    out_col: Optional[str],
    directed: bool,
    weights: WeightInput,
    params: Optional[Mapping[str, object]],
) -> Plottable:
    if alg == "yen":
        if out_col is not None:
            raise ValueError("SciPy yen returns a path graph and does not accept out_col.")
        if not isinstance(directed, bool):
            raise ValueError("SciPy directed must be a bool; pass True or False.")
        if params is None or set(params) != {"source", "sink", "K"} and set(params) != {"source", "sink", "K", "unweighted"}:
            raise ValueError(
                "SciPy yen requires params.source, params.sink, and positive-integer params.K; optional params.unweighted is a bool."
            )
        path_count = params["K"]
        unweighted = params.get("unweighted", False)
        if not isinstance(path_count, int) or isinstance(path_count, bool) or path_count < 1:
            raise ValueError("SciPy yen params.K must be a positive integer.")
        if not isinstance(unweighted, bool):
            raise ValueError("SciPy yen params.unweighted must be a bool.")
        try:
            from scipy.sparse import csr_matrix
            from scipy.sparse import csgraph
            import scipy  # noqa: F401
        except ImportError as exc:
            raise ImportError("compute_scipy requires SciPy; install scipy or choose another graph backend.") from exc
        yen = getattr(csgraph, "yen", None)  # hygiene-ok: dynamic-attr -- scipy.csgraph.yen is optional by installed SciPy version.
        if not callable(yen):
            raise ImportError("SciPy yen requires scipy>=1.14.0; upgrade SciPy to use this algorithm.")

        original_nodes, original_edges = self._nodes, self._edges
        _adjacency, data = _to_scipy_with_data(self, True, weights)
        matrix = _shortest_path_adjacency(data, directed, csr_matrix)
        node_index = pd.Index(data.node_ids)
        source = int(node_index.get_indexer([params["source"]])[0])
        sink = int(node_index.get_indexer([params["sink"]])[0])
        if source < 0:
            raise ValueError(f"SciPy yen source node {params['source']!r} is not in the graph.")
        if sink < 0:
            raise ValueError(f"SciPy yen sink node {params['sink']!r} is not in the graph.")
        distances, predecessors = yen(
            matrix,
            source=source,
            sink=sink,
            K=path_count,
            directed=directed,
            return_predecessors=True,
            unweighted=unweighted,
        )
        if data.graph._source is None or data.graph._destination is None:
            raise ValueError("SciPy yen requires bound edge endpoint columns.")
        guard_output_columns(data.graph, ("path_index", "step", "distance"), context=f"SciPy {alg}")
        output_edges: list[dict[str, object]] = []
        if len(distances) != len(predecessors):
            raise ValueError("SciPy yen returned mismatched distance and predecessor counts.")
        for path_index, (distance, previous_nodes) in enumerate(zip(distances, predecessors)):
            reverse_path = [sink]
            current = sink
            while current != source:
                parent = int(previous_nodes[current])
                if parent < 0:
                    raise RuntimeError("SciPy yen returned an incomplete predecessor path.")
                reverse_path.append(parent)
                current = parent
            path = list(reversed(reverse_path))
            for step, (left, right) in enumerate(zip(path, path[1:])):
                output_edges.append(
                    {
                        data.graph._source: data.node_ids[left],
                        data.graph._destination: data.node_ids[right],
                        "path_index": path_index,
                        "step": step,
                        "distance": float(distance),
                    }
                )
        edge_frame = pd.DataFrame(
            output_edges,
            columns=[data.graph._source, data.graph._destination, "path_index", "step", "distance"],
        )
        result = data.graph.edges(edge_frame, data.graph._source, data.graph._destination, edge=None)
        result._edge = None
        from graphistry.compute.engine_coercion import restore_engine

        return restore_engine(result, original_nodes, original_edges)
    if alg == "reconstruct_path":
        if out_col is not None:
            raise ValueError("SciPy reconstruct_path returns a graph and does not accept out_col.")
        if params is None or set(params) != {"predecessors"}:
            raise ValueError("SciPy reconstruct_path requires only params.predecessors.")
        predecessors = np.asarray(params["predecessors"])
        if predecessors.ndim != 1 or not np.issubdtype(predecessors.dtype, np.integer):
            raise ValueError("SciPy reconstruct_path predecessors must be a one-dimensional integer sequence.")
        try:
            from scipy.sparse import csr_matrix
            from scipy.sparse.csgraph import reconstruct_path
            import scipy  # noqa: F401
        except ImportError as exc:
            raise ImportError("compute_scipy requires SciPy; install scipy or choose another graph backend.") from exc

        original_nodes, original_edges = self._nodes, self._edges
        _adjacency, data = _to_scipy_with_data(self, True, weights)
        if len(predecessors) != len(data.row_vids):
            raise ValueError("SciPy reconstruct_path predecessors must have one value per graph node.")
        invalid_predecessors = (predecessors != -9999) & ((predecessors < 0) | (predecessors >= len(data.row_vids)))
        if invalid_predecessors.any():
            raise ValueError("SciPy reconstruct_path predecessors must be -9999 or valid node indices.")
        matrix = _shortest_path_adjacency(data, directed, csr_matrix)
        tree = reconstruct_path(matrix, predecessors, directed=directed).tocoo()
        selected_pairs = tree_coordinate_pairs(tree.row, tree.col)
        if data.graph._edges is None or data.graph._source is None or data.graph._destination is None:
            raise ValueError("SciPy reconstruct_path requires bound edge endpoint columns.")
        raw_weights = (
            np.ones(len(data.pairs), dtype=np.float64)
            if data.weight_values is None
            else np.asarray(data.weight_values, dtype=np.float64)
        )
        chosen_rows = selected_path_rows(data.pairs, raw_weights, selected_pairs, directed=directed)
        edges = (
            data.graph._edges[chosen_rows]
            if is_polars_df(data.graph._edges)
            else data.graph._edges.iloc[chosen_rows].reset_index(drop=True)
        )
        result = data.graph.edges(edges, data.graph._source, data.graph._destination, edge=data.graph._edge)
        from graphistry.compute.engine_coercion import restore_engine

        return restore_engine(result, original_nodes, original_edges)
    if alg == "construct_dist_matrix":
        if out_col is not None:
            raise ValueError("SciPy construct_dist_matrix returns pair rows and does not accept out_col.")
        if params is None or set(params) - {"predecessors", "null_value"} or "predecessors" not in params:
            raise ValueError("SciPy construct_dist_matrix requires params.predecessors and optionally params.null_value.")
        predecessors = np.asarray(params["predecessors"])
        if predecessors.ndim != 2 or not np.issubdtype(predecessors.dtype, np.integer):
            raise ValueError("SciPy construct_dist_matrix predecessors must be a two-dimensional integer matrix.")
        int32 = np.iinfo(np.int32)
        if predecessors.size and ((predecessors < int32.min).any() or (predecessors > int32.max).any()):
            raise ValueError("SciPy construct_dist_matrix predecessor indices must fit in int32.")
        predecessors = predecessors.astype(np.int32, copy=False)
        null_value = params.get("null_value", np.inf)
        if not isinstance(null_value, (int, float)) or isinstance(null_value, bool):
            raise ValueError("SciPy construct_dist_matrix null_value must be numeric.")
        try:
            from scipy.sparse import csr_matrix
            from scipy.sparse.csgraph import construct_dist_matrix
            import scipy  # noqa: F401
        except ImportError as exc:
            raise ImportError("compute_scipy requires SciPy; install scipy or choose another graph backend.") from exc

        original_nodes, original_edges = self._nodes, self._edges
        _adjacency, data = _to_scipy_with_data(self, True, weights)
        node_count = len(data.row_vids)
        if predecessors.shape != (node_count, node_count):
            raise ValueError("SciPy construct_dist_matrix predecessors must be an N by N matrix for the graph nodes.")
        invalid_predecessors = (predecessors != -9999) & ((predecessors < 0) | (predecessors >= node_count))
        if invalid_predecessors.any():
            raise ValueError("SciPy construct_dist_matrix predecessors must be -9999 or valid node indices.")
        if data.graph._source is None or data.graph._destination is None:
            raise ValueError("SciPy construct_dist_matrix requires bound edge endpoint columns.")
        guard_output_columns(data.graph, ("distance",), context=f"SciPy {alg}")
        matrix = _shortest_path_adjacency(data, directed, csr_matrix)
        distances = construct_dist_matrix(matrix, predecessors, directed=directed, null_value=float(null_value))
        row_ids = np.repeat(data.node_ids, node_count)
        column_ids = np.tile(data.node_ids, node_count)
        edge_frame = pd.DataFrame(
            {
                data.graph._source: row_ids,
                data.graph._destination: column_ids,
                "distance": np.asarray(distances, dtype=np.float64).reshape(-1),
            }
        )
        result = data.graph.edges(edge_frame, data.graph._source, data.graph._destination, edge=None)
        result._edge = None
        from graphistry.compute.engine_coercion import restore_engine

        return restore_engine(result, original_nodes, original_edges)
    raise ValueError(f"unsupported SciPy path graph algorithm {alg!r}.")


def run_shortest_path_algorithm(
    self: Plottable,
    alg: str,
    out_col: Optional[str],
    directed: bool,
    weights: WeightInput,
    params: Optional[Mapping[str, object]],
    output_columns: Mapping[str, str],
) -> Plottable:
    if alg in {"shortest_path", "dijkstra", "bellman_ford", "johnson", "floyd_warshall"}:
        if not isinstance(out_col, (str, type(None))) or out_col == "":
            raise ValueError(f"SciPy {alg} out_col must be a non-empty string or None.")
        if not isinstance(directed, bool):
            raise ValueError("SciPy directed must be a bool; pass True or False.")
        if params is None or "source" not in params:
            raise ValueError(f"SciPy {alg} requires params.source with a node ID.")
        allowed_params = {"source", "weights"}
        if alg == "shortest_path":
            allowed_params.add("method")
        if alg == "dijkstra":
            allowed_params.add("limit")
        unsupported = set(params) - allowed_params
        if unsupported:
            raise ValueError(f"unsupported SciPy {alg} parameters: {sorted(unsupported)}.")
        if "weights" in params:
            weights = params["weights"]
        method = params.get("method", "auto")
        if alg == "shortest_path" and method not in {"auto", "FW", "D", "BF", "J"}:
            raise ValueError("SciPy shortest_path method must be 'auto', 'FW', 'D', 'BF', or 'J'.")
        limit = params.get("limit", np.inf)
        if alg == "dijkstra" and (
            not isinstance(limit, (int, float)) or isinstance(limit, bool) or np.isnan(limit) or limit < 0
        ):
            raise ValueError("SciPy dijkstra limit must be a non-negative number.")
        try:
            from scipy.sparse import csr_matrix
            from scipy.sparse.csgraph import (
                bellman_ford,
                dijkstra,
                floyd_warshall,
                johnson,
                shortest_path,
            )
            import scipy  # noqa: F401
        except ImportError as exc:
            raise ImportError("compute_scipy requires SciPy; install scipy or choose another graph backend.") from exc

        original_nodes, original_edges = self._nodes, self._edges
        _matrix, data = _to_scipy_with_data(self, True, weights)
        matrix = _shortest_path_adjacency(data, directed, csr_matrix)
        if len(data.row_vids) == 0:
            raise ValueError(f"SciPy {alg} requires a source node in a non-empty graph.")
        source_values = pd.Index(data.node_ids).get_indexer([params["source"]])
        if source_values[0] < 0:
            raise ValueError(f"SciPy {alg} source node {params['source']!r} is not in the graph.")
        source_index = int(source_values[0])
        if (alg == "dijkstra" or (alg == "shortest_path" and method == "D")) and (np.asarray(matrix.data) < 0).any():
            raise ValueError("SciPy Dijkstra requires non-negative edge weights.")
        if alg == "dijkstra":
            distances = dijkstra(matrix, directed=directed, indices=source_index, limit=limit)
        elif alg == "bellman_ford":
            distances = bellman_ford(matrix, directed=directed, indices=source_index)
        elif alg == "johnson":
            distances = johnson(matrix, directed=directed, indices=source_index)
        elif alg == "floyd_warshall":
            distances = floyd_warshall(matrix, directed=directed)[source_index]
        elif method == "FW":
            distances = shortest_path(matrix, method=method, directed=directed)[source_index]
        else:
            distances = shortest_path(matrix, method=method, directed=directed, indices=source_index)
        output = out_col or output_columns[alg]
        guard_output_columns(data.graph, output, context=f"SciPy {alg}")
        nodes = data.graph._nodes
        if nodes is None or data.graph._node is None:
            raise ValueError(f"SciPy {alg} requires a bound node table; call materialize_nodes() before computing.")
        result = data.graph.nodes(
            assign_columns(nodes, {output: np.asarray(distances, dtype=np.float64).reshape(-1)}),
            data.graph._node,
        )
        from graphistry.compute.engine_coercion import restore_engine

        return restore_engine(result, original_nodes, original_edges)
    raise ValueError(f"unsupported SciPy shortest path algorithm {alg!r}.")
