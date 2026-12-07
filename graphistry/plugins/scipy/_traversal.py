"""Traversal tree coordinate helpers."""

from __future__ import annotations

from typing import Mapping, Optional, Set, Tuple

import numpy as np
import pandas as pd

from graphistry.Engine import assign_columns, is_polars_df
from graphistry.Plottable import Plottable
from graphistry.plugins._cpu_graph_substrate import guard_output_columns
from ._conversion import WeightInput, _to_scipy_with_data


def tree_coordinate_pairs(rows: np.ndarray, columns: np.ndarray) -> Set[Tuple[int, int]]:
    if len(rows) != len(columns):
        raise ValueError("SciPy traversal tree returned mismatched coordinate lengths.")
    return {(int(source), int(target)) for source, target in zip(rows, columns)}


def run_traversal(
    self: Plottable,
    alg: str,
    out_col: Optional[str],
    directed: bool,
    weights: WeightInput,
    params: Optional[Mapping[str, object]],
    output_columns: Mapping[str, str],
) -> Plottable:
    if alg in {"breadth_first_order", "breadth_first_tree", "depth_first_order", "depth_first_tree", "reverse_cuthill_mckee"}:
        is_tree = alg.endswith("_tree")
        if is_tree and out_col is not None:
            raise ValueError(f"SciPy {alg} returns a graph and does not accept out_col.")
        if not isinstance(out_col, (str, type(None))) or out_col == "":
            raise ValueError(f"SciPy {alg} out_col must be a non-empty string or None.")
        if not isinstance(directed, bool):
            raise ValueError("SciPy directed must be a bool; pass True or False.")
        if weights is not None:
            raise ValueError(f"SciPy {alg} uses edge presence and does not accept weights.")
        if alg == "reverse_cuthill_mckee":
            if params is not None and set(params) - {"symmetric_mode"}:
                raise ValueError("SciPy reverse_cuthill_mckee accepts only params.symmetric_mode.")
            if params is not None and "symmetric_mode" in params and not isinstance(params["symmetric_mode"], bool):
                raise ValueError("SciPy reverse_cuthill_mckee symmetric_mode must be a bool.")
        elif params is None or set(params) != {"start"}:
            raise ValueError(f"SciPy {alg} requires only params={{'start': <node_id>}}.")
        try:
            from scipy.sparse import csr_matrix
            from scipy.sparse.csgraph import (
                breadth_first_order,
                breadth_first_tree,
                depth_first_order,
                depth_first_tree,
                reverse_cuthill_mckee,
            )
            import scipy  # noqa: F401
        except ImportError as exc:
            raise ImportError("compute_scipy requires SciPy; install scipy or choose another graph backend.") from exc

        original_nodes, original_edges = self._nodes, self._edges
        _matrix, data = _to_scipy_with_data(self, directed, None)
        node_count = len(data.row_vids)
        matrix = csr_matrix(
            (np.ones(len(data.pairs), dtype=np.int64), (data.pairs[:, 0], data.pairs[:, 1])),
            shape=(node_count, node_count),
        )
        positions = np.full(node_count, -1, dtype=np.int64)
        if alg == "reverse_cuthill_mckee":
            permutation = reverse_cuthill_mckee(
                matrix,
                symmetric_mode=bool(params and params.get("symmetric_mode", False)),
            )
            positions[np.asarray(permutation, dtype=np.int64)] = np.arange(node_count, dtype=np.int64)
        else:
            if node_count == 0:
                raise ValueError(f"SciPy {alg} requires a start node in a non-empty graph.")
            assert params is not None
            start_values = pd.Index(data.row_vids).get_indexer([params["start"]])
            if start_values[0] < 0:
                raise ValueError(f"SciPy {alg} start node {params['start']!r} is not in the graph.")
            if is_tree:
                traversal_tree = breadth_first_tree if alg == "breadth_first_tree" else depth_first_tree
                tree = traversal_tree(matrix, int(start_values[0]), directed=directed).tocoo()
                selected_pairs = tree_coordinate_pairs(tree.row, tree.col)
                if data.graph._edges is None or data.graph._source is None or data.graph._destination is None:
                    raise ValueError(f"SciPy {alg} requires bound edge endpoint columns.")
                chosen_rows = []
                for row, (source, target) in enumerate(data.pairs):
                    pair = (int(source), int(target))
                    if pair in selected_pairs or (not directed and pair[::-1] in selected_pairs):
                        chosen_rows.append(row)
                        selected_pairs.discard(pair)
                        selected_pairs.discard(pair[::-1])
                edges = (
                    data.graph._edges[chosen_rows]
                    if is_polars_df(data.graph._edges)
                    else data.graph._edges.iloc[chosen_rows].reset_index(drop=True)
                )
                result = data.graph.edges(edges, data.graph._source, data.graph._destination, edge=data.graph._edge)
                from graphistry.compute.engine_coercion import restore_engine

                return restore_engine(result, original_nodes, original_edges)
            traversal = breadth_first_order if alg == "breadth_first_order" else depth_first_order
            order, _predecessors = traversal(matrix, int(start_values[0]), directed=directed, return_predecessors=True)
            positions[np.asarray(order, dtype=np.int64)] = np.arange(len(order), dtype=np.int64)
        output = out_col or output_columns[alg]
        guard_output_columns(data.graph, output, context=f"SciPy {alg}")
        nodes = data.graph._nodes
        if nodes is None or data.graph._node is None:
            raise ValueError(f"SciPy {alg} requires a bound node table; call materialize_nodes() before computing.")
        result = data.graph.nodes(assign_columns(nodes, {output: positions}), data.graph._node)
        from graphistry.compute.engine_coercion import restore_engine

        return restore_engine(result, original_nodes, original_edges)
    raise ValueError(f"unsupported SciPy traversal algorithm {alg!r}.")
