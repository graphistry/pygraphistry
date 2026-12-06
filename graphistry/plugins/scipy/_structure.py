"""Shared result-column and row-selection helpers for SciPy graph outputs."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from graphistry.Engine import assign_columns, is_polars_df
from graphistry.Plottable import Plottable
from graphistry.plugins._cpu_graph_substrate import DenseGraphInput
from ._conversion import _to_scipy_with_data
from ._traversal import tree_coordinate_pairs


def _guard_endpoint_columns(data: DenseGraphInput, result_columns: Sequence[str]) -> None:
    endpoints = {data.graph._source, data.graph._destination}
    collisions = endpoints.intersection(result_columns)
    if collisions:
        raise ValueError(
            f"SciPy synthetic result columns cannot overwrite bound edge endpoint columns: {sorted(collisions)!r}."
        )


def minimum_spanning_rows(
    pairs: np.ndarray,
    weights: np.ndarray,
    selected_pairs: Iterable[Tuple[int, int]],
) -> List[int]:
    """Select the lightest original row per canonical pair in one pass."""
    row_by_pair = {}
    for row, (source, target) in enumerate(pairs):
        key = (min(int(source), int(target)), max(int(source), int(target)))
        previous = row_by_pair.get(key)
        if previous is None or weights[row] < weights[previous]:
            row_by_pair[key] = row
    return [row_by_pair[pair] for pair in sorted(selected_pairs) if pair in row_by_pair]


def selected_path_rows(
    pairs: np.ndarray,
    weights: np.ndarray,
    selected_pairs: Iterable[Tuple[int, int]],
    *,
    directed: bool,
) -> List[int]:
    """Map selected path arcs to the original minimum-weight edge rows."""
    selected = set(selected_pairs)
    row_by_pair: Dict[Tuple[int, int], int] = {}
    for row, (source, target) in enumerate(pairs):
        pair = (int(source), int(target))
        if pair not in selected and (directed or pair[::-1] not in selected):
            continue
        key = pair if pair in selected else pair[::-1]
        previous = row_by_pair.get(key)
        if previous is None or weights[row] < weights[previous]:
            row_by_pair[key] = row
    return [row_by_pair[pair] for pair in sorted(row_by_pair)]


def run_minimum_spanning_tree(
    self: Plottable,
    alg: str,
    out_col: Optional[str],
    directed: bool,
    weights: Any,
    params: Optional[Mapping[str, Any]],
) -> Plottable:
    from ._paths import _shortest_path_adjacency

    if alg == "minimum_spanning_tree":
        if out_col is not None:
            raise ValueError("SciPy minimum_spanning_tree returns a graph and does not accept out_col.")
        if not isinstance(directed, bool):
            raise ValueError("SciPy directed must be a bool; pass True or False.")
        if params is not None and set(params) - {"weights"}:
            raise ValueError("SciPy minimum_spanning_tree accepts only params.weights.")
        if params is not None:
            weights = params.get("weights", weights)
        try:
            from scipy.sparse import csr_matrix
            from scipy.sparse.csgraph import minimum_spanning_tree
            import scipy  # noqa: F401
        except ImportError as exc:
            raise ImportError("compute_scipy requires SciPy; install scipy or choose another graph backend.") from exc

        original_nodes, original_edges = self._nodes, self._edges
        _adjacency, data = _to_scipy_with_data(self, True, weights)
        matrix = _shortest_path_adjacency(data, False, csr_matrix)
        tree = minimum_spanning_tree(matrix).tocoo()
        tree_pairs = tree_coordinate_pairs(tree.row, tree.col)
        selected_pairs = {(min(int(source), int(target)), max(int(source), int(target))) for source, target in tree_pairs}
        raw_weights = data.weight_values
        edge_weights = (
            np.ones(len(data.pairs), dtype=np.float64) if raw_weights is None else np.asarray(raw_weights, dtype=np.float64)
        )
        chosen_rows = minimum_spanning_rows(data.pairs, edge_weights, selected_pairs)
        if data.graph._edges is None:
            raise ValueError("SciPy minimum_spanning_tree requires an edge table.")
        if is_polars_df(data.graph._edges):
            tree_edges = data.graph._edges[chosen_rows]
        else:
            tree_edges = data.graph._edges.iloc[chosen_rows].reset_index(drop=True)
        result = data.graph.edges(
            tree_edges,
            data.graph._source,
            data.graph._destination,
            edge=data.graph._edge,
        )
        from graphistry.compute.engine_coercion import restore_engine

        return restore_engine(result, original_nodes, original_edges)


def run_structure_algorithm(
    self: Plottable,
    alg: str,
    out_col: Optional[str],
    directed: bool,
    weights: Any,
    params: Optional[Mapping[str, Any]],
) -> Plottable:
    if alg == "maximum_flow":
        if out_col is not None:
            raise ValueError("SciPy maximum_flow returns a flow graph and does not accept out_col.")
        if directed is not True:
            raise ValueError("SciPy maximum_flow requires directed=True.")
        if params is None or not {"source", "sink"}.issubset(params) or set(params) - {"source", "sink", "method"}:
            raise ValueError(
                "SciPy maximum_flow requires params.source and params.sink; optional params.method is 'dinic' or 'edmonds_karp'."
            )
        method = params.get("method", "dinic")
        if method not in {"dinic", "edmonds_karp"}:
            raise ValueError("SciPy maximum_flow method must be 'dinic' or 'edmonds_karp'.")
        try:
            from scipy.sparse import csr_matrix
            from scipy.sparse.csgraph import maximum_flow
            import scipy  # noqa: F401
        except ImportError as exc:
            raise ImportError("compute_scipy requires SciPy; install scipy or choose another graph backend.") from exc

        original_nodes, original_edges = self._nodes, self._edges
        _adjacency, data = _to_scipy_with_data(self, True, weights)
        node_index = pd.Index(data.row_vids)
        source = int(node_index.get_indexer([params["source"]])[0])
        sink = int(node_index.get_indexer([params["sink"]])[0])
        if source < 0 or sink < 0:
            raise ValueError("SciPy maximum_flow source and sink must both be graph node IDs.")
        if source == sink:
            raise ValueError("SciPy maximum_flow source and sink must be different nodes.")
        capacities = np.ones(len(data.pairs), dtype=np.int64) if data.weight_values is None else np.asarray(data.weight_values)
        if not np.isfinite(capacities).all() or (capacities < 0).any() or not np.equal(capacities, np.floor(capacities)).all():
            raise ValueError("SciPy maximum_flow capacities must be finite non-negative integers.")
        capacity_matrix = csr_matrix(
            (capacities.astype(np.int64), (data.pairs[:, 0], data.pairs[:, 1])),
            shape=(len(data.row_vids), len(data.row_vids)),
        )
        flow_result = maximum_flow(capacity_matrix, source, sink, method=method)
        flow = flow_result.flow.tocoo()
        nonzero = np.asarray(flow.data) != 0
        if data.graph._source is None or data.graph._destination is None:
            raise ValueError("SciPy maximum_flow requires bound edge endpoint columns.")
        _guard_endpoint_columns(data, ("flow", "flow_value"))
        edge_frame = pd.DataFrame(
            {
                data.graph._source: np.asarray(data.row_vids)[flow.row[nonzero]],
                data.graph._destination: np.asarray(data.row_vids)[flow.col[nonzero]],
                "flow": np.asarray(flow.data[nonzero], dtype=np.int64),
                "flow_value": int(flow_result.flow_value),
            }
        )
        result = data.graph.edges(edge_frame, data.graph._source, data.graph._destination, edge=None)
        from graphistry.compute.engine_coercion import restore_engine

        return restore_engine(result, original_nodes, original_edges)
    if alg == "laplacian":
        if out_col is not None:
            raise ValueError("SciPy laplacian returns ordered-pair rows and does not accept out_col.")
        if params is not None and set(params) - {"normed", "use_out_degree"}:
            raise ValueError("SciPy laplacian accepts only params.normed and params.use_out_degree.")
        normed = False if params is None else params.get("normed", False)
        use_out_degree = False if params is None else params.get("use_out_degree", False)
        if not isinstance(normed, bool) or not isinstance(use_out_degree, bool):
            raise ValueError("SciPy laplacian normed and use_out_degree options must be bools.")
        try:
            from scipy.sparse import csr_matrix
            from scipy.sparse.csgraph import laplacian
            import scipy  # noqa: F401
        except ImportError as exc:
            raise ImportError("compute_scipy requires SciPy; install scipy or choose another graph backend.") from exc

        original_nodes, original_edges = self._nodes, self._edges
        adjacency, data = _to_scipy_with_data(self, directed, weights)
        matrix = laplacian(adjacency, normed=normed, use_out_degree=use_out_degree)
        matrix = csr_matrix(matrix)
        if data.graph._source is None or data.graph._destination is None:
            raise ValueError("SciPy laplacian requires bound edge endpoint columns.")
        _guard_endpoint_columns(data, ("laplacian",))
        row_ids = np.repeat(data.row_vids, len(data.row_vids))
        column_ids = np.tile(data.row_vids, len(data.row_vids))
        edge_frame = pd.DataFrame(
            {
                data.graph._source: row_ids,
                data.graph._destination: column_ids,
                "laplacian": matrix.toarray().reshape(-1),
            }
        )
        result = data.graph.edges(edge_frame, data.graph._source, data.graph._destination, edge=None)
        from graphistry.compute.engine_coercion import restore_engine

        return restore_engine(result, original_nodes, original_edges)
    if alg in {"maximum_bipartite_matching", "min_weight_full_bipartite_matching"}:
        if out_col is not None:
            raise ValueError(f"SciPy {alg} returns a graph and does not accept out_col.")
        if alg == "maximum_bipartite_matching" and weights is not None:
            raise ValueError("SciPy maximum_bipartite_matching uses edge presence and does not accept weights.")
        if alg == "min_weight_full_bipartite_matching" and weights is None:
            raise ValueError("SciPy min_weight_full_bipartite_matching requires edge weights.")
        if params is None or set(params) != {"left_nodes"}:
            raise ValueError(f"SciPy {alg} requires params.left_nodes.")
        if not isinstance(params["left_nodes"], (list, tuple, np.ndarray, pd.Series)):
            raise ValueError(f"SciPy {alg} left_nodes must be a sequence of node IDs.")
        try:
            from scipy.sparse import csr_matrix
            from scipy.sparse.csgraph import maximum_bipartite_matching
            from scipy.sparse.csgraph import min_weight_full_bipartite_matching
            import scipy  # noqa: F401
        except ImportError as exc:
            raise ImportError("compute_scipy requires SciPy; install scipy or choose another graph backend.") from exc

        original_nodes, original_edges = self._nodes, self._edges
        _adjacency, data = _to_scipy_with_data(self, True, weights)
        node_index = pd.Index(data.row_vids)
        left_ids = list(params["left_nodes"])
        left_indices = node_index.get_indexer(left_ids)
        if len(set(left_ids)) != len(left_ids) or (left_indices < 0).any():
            raise ValueError(f"SciPy {alg} left_nodes must be unique graph node IDs.")
        left_lookup = {int(node): row for row, node in enumerate(left_indices)}
        right_indices = [index for index in range(len(data.row_vids)) if index not in left_lookup]
        right_lookup = {node: column for column, node in enumerate(right_indices)}
        rows: list[int] = []
        columns: list[int] = []
        for source, target in data.pairs:
            left, right = int(source), int(target)
            if left in left_lookup and right in right_lookup:
                rows.append(left_lookup[left])
                columns.append(right_lookup[right])
            elif right in left_lookup and left in right_lookup:
                rows.append(left_lookup[right])
                columns.append(right_lookup[left])
            else:
                raise ValueError(f"SciPy {alg} requires every edge to cross the left/right partition.")
        if len(rows) != len(columns):
            raise ValueError("SciPy bipartite adjacency returned mismatched coordinates.")
        unique_edges = sorted(set(zip(rows, columns)))
        rows = [row for row, _column in unique_edges]
        columns = [column for _row, column in unique_edges]
        if alg == "maximum_bipartite_matching":
            biadjacency = csr_matrix(
                (np.ones(len(rows), dtype=np.int8), (rows, columns)),
                shape=(len(left_ids), len(right_indices)),
            )
            matches = maximum_bipartite_matching(biadjacency, perm_type="column")
            pairs = [
                (left_ids[row], data.row_vids[right_indices[int(column)]])
                for row, column in enumerate(matches)
                if column >= 0
            ]
        else:
            assert data.weight_values is not None
            pair_weights: dict[tuple[int, int], float] = {}
            for row, (left, right) in enumerate(data.pairs):
                source, target = int(left), int(right)
                if source in left_lookup:
                    key = (left_lookup[source], right_lookup[target])
                else:
                    key = (left_lookup[target], right_lookup[source])
                value = float(data.weight_values[row])
                if not np.isfinite(value):
                    raise ValueError("SciPy min_weight_full_bipartite_matching weights must be finite.")
                pair_weights[key] = min(pair_weights.get(key, float("inf")), value)
            values = np.asarray([pair_weights[(row, column)] for row, column in unique_edges])
            if len(values) == 0:
                raise ValueError("SciPy min_weight_full_bipartite_matching found no cross-partition edges.")
            offset = max(0.0, 1.0 - float(values.min()))
            biadjacency = csr_matrix(
                (values + offset, (rows, columns)),
                shape=(len(left_ids), len(right_indices)),
            )
            matched_rows, matched_columns = min_weight_full_bipartite_matching(biadjacency)
            pairs = [
                (
                    left_ids[int(row)],
                    data.row_vids[right_indices[int(column)]],
                    pair_weights[(int(row), int(column))],
                )
                for row, column in zip(matched_rows, matched_columns)
            ]
        if data.graph._source is None or data.graph._destination is None:
            raise ValueError(f"SciPy {alg} requires bound edge endpoint columns.")
        columns = [data.graph._source, data.graph._destination]
        if alg == "min_weight_full_bipartite_matching":
            _guard_endpoint_columns(data, ("weight",))
            columns.append("weight")
        edge_frame = pd.DataFrame(pairs, columns=columns)
        result = data.graph.edges(edge_frame, data.graph._source, data.graph._destination, edge=None)
        from graphistry.compute.engine_coercion import restore_engine

        return restore_engine(result, original_nodes, original_edges)
    if alg == "structural_rank":
        if out_col is not None:
            raise ValueError("SciPy structural_rank returns a one-row scalar result and does not accept out_col.")
        if params:
            raise ValueError("SciPy structural_rank does not accept algorithm parameters.")
        if weights is not None:
            raise ValueError("SciPy structural_rank uses edge presence and does not accept weights.")
        try:
            from scipy.sparse.csgraph import structural_rank
            import scipy  # noqa: F401
        except ImportError as exc:
            raise ImportError("compute_scipy requires SciPy; install scipy or choose another graph backend.") from exc

        original_nodes, original_edges = self._nodes, self._edges
        adjacency, data = _to_scipy_with_data(self, directed, None)
        value = int(structural_rank(adjacency))
        if data.graph._source is None or data.graph._destination is None:
            raise ValueError("SciPy structural_rank requires bound edge endpoint columns.")
        scalar_nodes = pd.DataFrame({"__graph_metric__": ["graph"], "structural_rank": [value]})
        empty_edges = pd.DataFrame(columns=[data.graph._source, data.graph._destination])
        result = data.graph.nodes(scalar_nodes, "__graph_metric__").edges(
            empty_edges, data.graph._source, data.graph._destination
        )
        from graphistry.compute.engine_coercion import restore_engine

        return restore_engine(result, original_nodes, original_edges)


def run_connected_components(
    self: Plottable,
    alg: str,
    out_col: Optional[str],
    directed: bool,
    weights: Any,
    params: Optional[Mapping[str, Any]],
    output_columns: Mapping[str, str],
) -> Plottable:
    if alg in {"connected_components", "strongly_connected_components"}:
        if params:
            raise ValueError(f"SciPy {alg} does not accept algorithm parameters.")
        if weights is not None:
            raise ValueError(f"SciPy {alg} uses edge presence and does not accept weights.")
        if not isinstance(out_col, (str, type(None))) or out_col == "":
            raise ValueError(f"SciPy {alg} out_col must be a non-empty string or None.")
        if not isinstance(directed, bool):
            raise ValueError("SciPy directed must be a bool; pass True or False.")
        try:
            from scipy.sparse import csr_matrix
            from scipy.sparse.csgraph import connected_components
            import scipy  # noqa: F401
        except ImportError as exc:
            raise ImportError("compute_scipy requires SciPy; install scipy or choose another graph backend.") from exc

        original_nodes, original_edges = self._nodes, self._edges
        # Components depend on edge presence, not weight magnitude. Unit values keep
        # zero-weight edges in the graph and avoid overflow while duplicate edges sum.
        _matrix, data = _to_scipy_with_data(self, directed, None)
        if data.pairs.size:
            matrix = csr_matrix(
                (np.ones(len(data.pairs), dtype=np.int64), (data.pairs[:, 0], data.pairs[:, 1])),
                shape=(len(data.row_vids), len(data.row_vids)),
            )
        else:
            matrix = csr_matrix((len(data.row_vids), len(data.row_vids)), dtype=np.int64)
        _count, labels = connected_components(
            matrix,
            directed=directed,
            connection="strong" if alg == "strongly_connected_components" else "weak",
            return_labels=True,
        )
        output = out_col or output_columns[alg]
        reserved = {data.graph._node, data.graph._source, data.graph._destination}
        if output in reserved:
            raise ValueError(f"SciPy {alg} output column {output!r} cannot overwrite a node ID or edge endpoint column.")
        nodes = data.graph._nodes
        if nodes is None or data.graph._node is None:
            raise ValueError("SciPy components require a bound node table; call materialize_nodes() before computing.")
        result = data.graph.nodes(assign_columns(nodes, {output: np.asarray(labels, dtype=np.int64)}), data.graph._node)
        from graphistry.compute.engine_coercion import restore_engine

        return restore_engine(result, original_nodes, original_edges)
