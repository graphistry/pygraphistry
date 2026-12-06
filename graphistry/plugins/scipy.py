"""Optional SciPy sparse graph algorithms and graph conversion."""

from typing import TYPE_CHECKING, Any, Iterator, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from graphistry._output_column import resolve_output_column
from graphistry.Engine import assign_columns, is_polars_df
from graphistry.Plottable import Plottable
from graphistry.plugins._cpu_graph_substrate import (
    DenseGraphInput,
    guard_pagerank_output_column,
    prepare_dense_graph_input,
    validate_pagerank_weights,
)

if TYPE_CHECKING:
    from scipy.sparse import coo_matrix, csr_matrix


def _zip_equal(
    left: Sequence[Any], right: Sequence[Any], *, context: str
) -> Iterator[Tuple[Any, Any]]:
    """Zip sequences after checking equal lengths for supported Python versions."""
    if len(left) != len(right):
        raise ValueError(f"SciPy {context} returned mismatched result lengths.")
    return zip(left, right)


def _guard_endpoint_columns(data: DenseGraphInput, result_columns: Sequence[str]) -> None:
    endpoints = {data.graph._source, data.graph._destination}
    collisions = endpoints.intersection(result_columns)
    if collisions:
        raise ValueError(
            "SciPy synthetic result columns cannot overwrite bound edge endpoint columns: "
            f"{sorted(collisions)!r}."
        )

compute_algs = (
    "pagerank",
    "personalized_pagerank",
    "shortest_path",
    "dijkstra",
    "bellman_ford",
    "johnson",
    "floyd_warshall",
    "yen",
    "reconstruct_path",
    "construct_dist_matrix",
    "maximum_flow",
    "laplacian",
    "maximum_bipartite_matching",
    "min_weight_full_bipartite_matching",
    "structural_rank",
    "connected_components",
    "strongly_connected_components",
    "breadth_first_order",
    "breadth_first_tree",
    "depth_first_order",
    "depth_first_tree",
    "reverse_cuthill_mckee",
    "degree_centrality",
    "in_degree_centrality",
    "out_degree_centrality",
    "eigenvector_centrality",
    "katz_centrality",
    "minimum_spanning_tree",
)

_OUTPUT_COLUMNS = {
    "pagerank": "pagerank",
    "personalized_pagerank": "personalized_pagerank",
    "shortest_path": "distance",
    "dijkstra": "distance",
    "bellman_ford": "distance",
    "johnson": "distance",
    "floyd_warshall": "distance",
    "yen": "",
    "reconstruct_path": "",
    "construct_dist_matrix": "",
    "maximum_flow": "",
    "laplacian": "",
    "maximum_bipartite_matching": "",
    "min_weight_full_bipartite_matching": "",
    "structural_rank": "structural_rank",
    "connected_components": "labels",
    "strongly_connected_components": "labels",
    "breadth_first_order": "order",
    "depth_first_order": "order",
    "breadth_first_tree": "",
    "depth_first_tree": "",
    "reverse_cuthill_mckee": "order",
    "degree_centrality": "degree_centrality",
    "in_degree_centrality": "in_degree_centrality",
    "out_degree_centrality": "out_degree_centrality",
    "eigenvector_centrality": "eigenvector_centrality",
    "katz_centrality": "katz_centrality",
    "minimum_spanning_tree": "",
}


def to_coo(
    pairs: np.ndarray,
    node_count: int,
    weights: Optional[np.ndarray] = None,
) -> "coo_matrix":
    """Build an optional SciPy COO adjacency matrix from dense edge pairs."""
    from scipy.sparse import coo_matrix

    values = np.ones(len(pairs), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    return coo_matrix((values, (pairs[:, 0], pairs[:, 1])), shape=(node_count, node_count))


def to_csr(
    pairs: np.ndarray,
    node_count: int,
    weights: Optional[np.ndarray] = None,
) -> "csr_matrix":
    """Build an optional SciPy CSR adjacency matrix from dense edge pairs."""
    return to_coo(pairs, node_count, weights).tocsr()


def to_scipy(
    self: Plottable,
    directed: bool = True,
    weights: Optional[Union[str, Sequence[float], np.ndarray, pd.Series]] = None,
) -> "csr_matrix":
    """Build a SciPy CSR adjacency matrix using dense row IDs."""
    matrix, _data = _to_scipy_with_data(self, directed, weights)
    return matrix


def _to_scipy_with_data(
    self: Plottable,
    directed: bool,
    weights: Optional[Union[str, Sequence[float], np.ndarray, pd.Series]],
    *,
    validate_pagerank: bool = False,
) -> Tuple["csr_matrix", DenseGraphInput]:
    if not isinstance(directed, bool):
        raise ValueError("SciPy directed must be a bool; pass True or False.")
    data = prepare_dense_graph_input(self, False, {"weights": weights}, plugin_name="SciPy")
    if validate_pagerank:
        validate_pagerank_weights(data.weight_values)
    pairs = data.pairs
    values = data.weight_values
    if not directed:
        pairs = np.concatenate((pairs, pairs[:, ::-1]), axis=0)
        if values is not None:
            values = np.concatenate((values, values))
    return to_csr(pairs, len(data.row_vids), values), data


def _shortest_path_adjacency(data: DenseGraphInput, directed: bool, csr_matrix_type: type) -> object:
    """Build a simple weighted graph, using the lightest parallel-edge weight."""
    raw_weights = data.weight_values
    weights = (
        np.ones(len(data.pairs), dtype=np.float64)
        if raw_weights is None
        else np.asarray(raw_weights, dtype=np.float64)
    )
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


def _pagerank(
    adjacency: "csr_matrix",
    damping: float,
    max_iter: int,
    tol: float,
    directed: bool = True,
    personalization: Optional[np.ndarray] = None,
) -> np.ndarray:
    matrix = adjacency.tocsr()
    n = matrix.shape[0]
    if n == 0:
        if personalization is not None:
            raise ValueError("SciPy PageRank personalization must have a positive sum.")
        return np.asarray([], dtype=np.float64)
    if personalization is None:
        teleport = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        teleport = np.asarray(personalization, dtype=np.float64)
        if teleport.shape != (n,) or not np.isfinite(teleport).all() or (teleport < 0).any():
            raise ValueError("SciPy PageRank personalization must contain one finite non-negative value per node.")
        total = float(teleport.sum())
        if not np.isfinite(total) or total <= 0:
            raise ValueError("SciPy PageRank personalization must have a positive sum.")
        teleport = teleport / total
    weights = np.asarray(matrix.data, dtype=np.float64)
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("SciPy PageRank weights must be finite and non-negative; correct the values or pass weights=None for unweighted PageRank.")
    out_degree = np.asarray(matrix.sum(axis=1)).reshape(-1)
    active = out_degree > 0
    inverse = np.zeros(n, dtype=np.float64)
    inverse[active] = 1.0 / out_degree[active]
    incoming = matrix.transpose().tocsr() if directed else matrix
    rank = teleport.copy()
    for _ in range(max_iter):
        dangling_mass = float(rank[~active].sum())
        candidate = damping * (incoming @ (rank * inverse))
        candidate += (1.0 - damping + damping * dangling_mass) * teleport
        if np.abs(candidate - rank).sum() <= tol:
            return candidate
        rank = candidate
    return rank


def compute_scipy(
    self: Plottable,
    alg: str = "pagerank",
    out_col: Optional[str] = None,
    directed: bool = True,
    damping: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-6,
    weights: Optional[Union[str, Sequence[float], np.ndarray, pd.Series]] = None,
    params: Optional[Mapping[str, Any]] = None,
) -> Plottable:
    """Compute a SciPy sparse graph algorithm and return its graph result."""
    if alg not in compute_algs:
        raise ValueError(f"unsupported SciPy algorithm {alg!r}; choose one of {compute_algs!r}.")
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
                if len(tree.row) != len(tree.col):
                    raise ValueError("SciPy traversal tree returned mismatched coordinate lengths.")
                selected_pairs = {(int(source), int(target)) for source, target in zip(tree.row, tree.col)}
                if data.graph._edges is None or data.graph._source is None or data.graph._destination is None:
                    raise ValueError(f"SciPy {alg} requires bound edge endpoint columns.")
                chosen_rows = []
                for row, (source, target) in enumerate(data.pairs):
                    pair = (int(source), int(target))
                    if pair in selected_pairs or (not directed and pair[::-1] in selected_pairs):
                        chosen_rows.append(row)
                        selected_pairs.discard(pair)
                        selected_pairs.discard(pair[::-1])
                edges = data.graph._edges[chosen_rows] if is_polars_df(data.graph._edges) else data.graph._edges.iloc[chosen_rows].reset_index(drop=True)
                result = data.graph.edges(edges, data.graph._source, data.graph._destination, edge=data.graph._edge)
                from graphistry.compute.engine_coercion import restore_engine
                return restore_engine(result, original_nodes, original_edges)
            traversal = breadth_first_order if alg == "breadth_first_order" else depth_first_order
            order, _predecessors = traversal(matrix, int(start_values[0]), directed=directed, return_predecessors=True)
            positions[np.asarray(order, dtype=np.int64)] = np.arange(len(order), dtype=np.int64)
        output = out_col or _OUTPUT_COLUMNS[alg]
        reserved = {data.graph._node, data.graph._source, data.graph._destination}
        if output in reserved:
            raise ValueError(f"SciPy {alg} output column {output!r} cannot overwrite a node ID or edge endpoint column.")
        nodes = data.graph._nodes
        if nodes is None or data.graph._node is None:
            raise ValueError(f"SciPy {alg} requires a bound node table; call materialize_nodes() before computing.")
        result = data.graph.nodes(assign_columns(nodes, {output: positions}), data.graph._node)
        from graphistry.compute.engine_coercion import restore_engine
        return restore_engine(result, original_nodes, original_edges)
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
        if len(tree.row) != len(tree.col):
            raise ValueError("SciPy minimum spanning tree returned mismatched coordinate lengths.")
        selected_pairs = {
            (min(int(source), int(target)), max(int(source), int(target)))
            for source, target in zip(tree.row, tree.col)
        }
        raw_weights = data.weight_values
        edge_weights = (
            np.ones(len(data.pairs), dtype=np.float64)
            if raw_weights is None
            else np.asarray(raw_weights, dtype=np.float64)
        )
        row_by_pair: dict[tuple[int, int], int] = {}
        for row, (source, target) in enumerate(data.pairs):
            key = (min(int(source), int(target)), max(int(source), int(target)))
            previous = row_by_pair.get(key)
            if previous is None or edge_weights[row] < edge_weights[previous]:
                row_by_pair[key] = row
        chosen_rows: list[int] = []
        for selected_pair in sorted(selected_pairs):
            row = row_by_pair.get(selected_pair)
            if row is not None:
                chosen_rows.append(row)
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
    if alg == "yen":
        if out_col is not None:
            raise ValueError("SciPy yen returns a path graph and does not accept out_col.")
        if not isinstance(directed, bool):
            raise ValueError("SciPy directed must be a bool; pass True or False.")
        if params is None or set(params) != {"source", "sink", "K"} and set(params) != {"source", "sink", "K", "unweighted"}:
            raise ValueError("SciPy yen requires params.source, params.sink, and positive-integer params.K; optional params.unweighted is a bool.")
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
        if not hasattr(csgraph, "yen"):
            raise ImportError("SciPy yen requires scipy>=1.14.0; upgrade SciPy to use this algorithm.")
        yen = csgraph.yen

        original_nodes, original_edges = self._nodes, self._edges
        _adjacency, data = _to_scipy_with_data(self, True, weights)
        matrix = _shortest_path_adjacency(data, directed, csr_matrix)
        node_index = pd.Index(data.row_vids)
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
        _guard_endpoint_columns(data, ("path_index", "step", "distance"))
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
                        data.graph._source: data.row_vids[left],
                        data.graph._destination: data.row_vids[right],
                        "path_index": path_index,
                        "step": step,
                        "distance": float(distance),
                    }
                )
        edge_frame = pd.DataFrame(
            output_edges,
            columns=[data.graph._source, data.graph._destination, "path_index", "step", "distance"],
        )
        result = data.graph.edges(edge_frame, data.graph._source, data.graph._destination)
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
        invalid_predecessors = (predecessors != -9999) & (
            (predecessors < 0) | (predecessors >= len(data.row_vids))
        )
        if invalid_predecessors.any():
            raise ValueError("SciPy reconstruct_path predecessors must be -9999 or valid node indices.")
        matrix = _shortest_path_adjacency(data, directed, csr_matrix)
        tree = reconstruct_path(matrix, predecessors, directed=directed).tocoo()
        if len(tree.row) != len(tree.col):
            raise ValueError("SciPy reconstructed path returned mismatched coordinate lengths.")
        selected_pairs = {(int(source), int(target)) for source, target in zip(tree.row, tree.col)}
        if data.graph._edges is None or data.graph._source is None or data.graph._destination is None:
            raise ValueError("SciPy reconstruct_path requires bound edge endpoint columns.")
        raw_weights = (
            np.ones(len(data.pairs), dtype=np.float64)
            if data.weight_values is None
            else np.asarray(data.weight_values, dtype=np.float64)
        )
        row_by_pair: dict[tuple[int, int], int] = {}
        for row, (source, target) in enumerate(data.pairs):
            pair = (int(source), int(target))
            if pair not in selected_pairs and (directed or pair[::-1] not in selected_pairs):
                continue
            key = pair if pair in selected_pairs else pair[::-1]
            previous = row_by_pair.get(key)
            if previous is None or raw_weights[row] < raw_weights[previous]:
                row_by_pair[key] = row
        chosen_rows = [row_by_pair[pair] for pair in sorted(row_by_pair)]
        edges = data.graph._edges[chosen_rows] if is_polars_df(data.graph._edges) else data.graph._edges.iloc[chosen_rows].reset_index(drop=True)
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
        invalid_predecessors = (predecessors != -9999) & (
            (predecessors < 0) | (predecessors >= node_count)
        )
        if invalid_predecessors.any():
            raise ValueError("SciPy construct_dist_matrix predecessors must be -9999 or valid node indices.")
        if data.graph._source is None or data.graph._destination is None:
            raise ValueError("SciPy construct_dist_matrix requires bound edge endpoint columns.")
        _guard_endpoint_columns(data, ("distance",))
        matrix = _shortest_path_adjacency(data, directed, csr_matrix)
        distances = construct_dist_matrix(
            matrix, predecessors, directed=directed, null_value=float(null_value)
        )
        row_ids = np.repeat(data.row_vids, node_count)
        column_ids = np.tile(data.row_vids, node_count)
        edge_frame = pd.DataFrame(
            {
                data.graph._source: row_ids,
                data.graph._destination: column_ids,
                "distance": np.asarray(distances, dtype=np.float64).reshape(-1),
            }
        )
        result = data.graph.edges(edge_frame, data.graph._source, data.graph._destination)
        from graphistry.compute.engine_coercion import restore_engine
        return restore_engine(result, original_nodes, original_edges)
    if alg == "maximum_flow":
        if out_col is not None:
            raise ValueError("SciPy maximum_flow returns a flow graph and does not accept out_col.")
        if directed is not True:
            raise ValueError("SciPy maximum_flow requires directed=True.")
        if params is None or not {"source", "sink"}.issubset(params) or set(params) - {"source", "sink", "method"}:
            raise ValueError("SciPy maximum_flow requires params.source and params.sink; optional params.method is 'dinic' or 'edmonds_karp'.")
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
        capacities = (
            np.ones(len(data.pairs), dtype=np.int64)
            if data.weight_values is None
            else np.asarray(data.weight_values)
        )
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
        result = data.graph.edges(edge_frame, data.graph._source, data.graph._destination)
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
        result = data.graph.edges(edge_frame, data.graph._source, data.graph._destination)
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
                (left_ids[row], data.row_vids[right_indices[int(column)]], None)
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
        result = data.graph.edges(edge_frame, data.graph._source, data.graph._destination)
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
            not isinstance(limit, (int, float))
            or isinstance(limit, bool)
            or np.isnan(limit)
            or limit < 0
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
        source_values = pd.Index(data.row_vids).get_indexer([params["source"]])
        if source_values[0] < 0:
            raise ValueError(f"SciPy {alg} source node {params['source']!r} is not in the graph.")
        source_index = int(source_values[0])
        if (alg == "dijkstra" or (alg == "shortest_path" and method == "D")) and (
            np.asarray(matrix.data) < 0
        ).any():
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
            distances = shortest_path(
                matrix, method=method, directed=directed, indices=source_index
            )
        output = out_col or _OUTPUT_COLUMNS[alg]
        reserved = {data.graph._node, data.graph._source, data.graph._destination}
        if output in reserved:
            raise ValueError(f"SciPy {alg} output column {output!r} cannot overwrite a node ID or edge endpoint column.")
        nodes = data.graph._nodes
        if nodes is None or data.graph._node is None:
            raise ValueError(f"SciPy {alg} requires a bound node table; call materialize_nodes() before computing.")
        result = data.graph.nodes(
            assign_columns(nodes, {output: np.asarray(distances, dtype=np.float64).reshape(-1)}),
            data.graph._node,
        )
        from graphistry.compute.engine_coercion import restore_engine
        return restore_engine(result, original_nodes, original_edges)
    if alg in {"degree_centrality", "in_degree_centrality", "out_degree_centrality"}:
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
            import scipy  # noqa: F401
        except ImportError as exc:
            raise ImportError("compute_scipy requires SciPy; install scipy or choose another graph backend.") from exc

        original_nodes, original_edges = self._nodes, self._edges
        _matrix, data = _to_scipy_with_data(self, directed, None)
        pairs = np.unique(data.pairs, axis=0)
        if not directed and len(pairs):
            pairs = np.unique(np.concatenate((pairs, pairs[:, ::-1]), axis=0), axis=0)
        matrix = csr_matrix(
            (np.ones(len(pairs), dtype=np.int64), (pairs[:, 0], pairs[:, 1])),
            shape=(len(data.row_vids), len(data.row_vids)),
        )
        if len(data.row_vids) <= 1:
            scores = np.ones(len(data.row_vids), dtype=np.float64)
        elif alg == "in_degree_centrality" and directed:
            scores = np.asarray(matrix.sum(axis=0)).reshape(-1) / (len(data.row_vids) - 1)
        elif alg == "out_degree_centrality" and directed:
            scores = np.asarray(matrix.sum(axis=1)).reshape(-1) / (len(data.row_vids) - 1)
        elif alg == "degree_centrality" and directed:
            scores = (
                np.asarray(matrix.sum(axis=0)).reshape(-1)
                + np.asarray(matrix.sum(axis=1)).reshape(-1)
            ) / (len(data.row_vids) - 1)
        else:
            scores = np.asarray(matrix.sum(axis=1)).reshape(-1) / (len(data.row_vids) - 1)
            loop_rows = np.flatnonzero(matrix.diagonal())
            scores[loop_rows] += 1.0 / (len(data.row_vids) - 1)
        output = out_col or _OUTPUT_COLUMNS[alg]
        reserved = {data.graph._node, data.graph._source, data.graph._destination}
        if output in reserved:
            raise ValueError(f"SciPy {alg} output column {output!r} cannot overwrite a node ID or edge endpoint column.")
        nodes = data.graph._nodes
        if nodes is None or data.graph._node is None:
            raise ValueError(f"SciPy {alg} requires a bound node table; call materialize_nodes() before computing.")
        result = data.graph.nodes(assign_columns(nodes, {output: np.asarray(scores, dtype=np.float64)}), data.graph._node)
        from graphistry.compute.engine_coercion import restore_engine
        return restore_engine(result, original_nodes, original_edges)
    if alg in {"eigenvector_centrality", "katz_centrality"}:
        if not isinstance(out_col, (str, type(None))) or out_col == "":
            raise ValueError(f"SciPy {alg} out_col must be a non-empty string or None.")
        if not isinstance(directed, bool):
            raise ValueError("SciPy directed must be a bool; pass True or False.")
        allowed = {"max_iter", "tol"}
        if alg == "katz_centrality":
            allowed |= {"alpha", "beta", "normalized"}
        if params is not None and set(params) - allowed:
            raise ValueError(f"unsupported SciPy {alg} parameters: {sorted(set(params) - allowed)}.")
        max_iter = 100 if params is None else params.get("max_iter", 100)
        tol = 1e-6 if params is None else params.get("tol", 1e-6)
        if not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter < 1:
            raise ValueError(f"SciPy {alg} max_iter must be a positive integer.")
        if not isinstance(tol, (int, float)) or isinstance(tol, bool) or not np.isfinite(tol) or tol <= 0:
            raise ValueError(f"SciPy {alg} tol must be a positive finite number.")
        alpha = 0.1 if params is None else params.get("alpha", 0.1)
        beta = 1.0 if params is None else params.get("beta", 1.0)
        normalized = True if params is None else params.get("normalized", True)
        if alg == "katz_centrality" and (
            not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not np.isfinite(alpha) or alpha < 0
        ):
            raise ValueError("SciPy Katz alpha must be finite and non-negative.")
        if alg == "katz_centrality" and (
            not isinstance(beta, (int, float)) or isinstance(beta, bool) or not np.isfinite(beta)
        ):
            raise ValueError("SciPy Katz beta must be finite and numeric.")
        if not isinstance(normalized, bool):
            raise ValueError("SciPy Katz normalized must be a bool.")
        try:
            from scipy.sparse import csr_matrix
            import scipy  # noqa: F401
        except ImportError as exc:
            raise ImportError("compute_scipy requires SciPy; install scipy or choose another graph backend.") from exc

        original_nodes, original_edges = self._nodes, self._edges
        adjacency, data = _to_scipy_with_data(self, directed, weights)
        raw_weights = data.weight_values
        if raw_weights is not None:
            raw_weights = np.asarray(raw_weights, dtype=np.float64)
            if not np.isfinite(raw_weights).all() or (raw_weights < 0).any():
                raise ValueError(f"SciPy {alg} weights must be finite and non-negative.")
        centrality_weights = np.asarray(adjacency.data, dtype=np.float64)
        if not np.isfinite(centrality_weights).all() or (centrality_weights < 0).any():
            raise ValueError(f"SciPy {alg} requires finite non-negative edge weights.")
        matrix = csr_matrix(adjacency.transpose())
        node_count = len(data.row_vids)
        scores = np.zeros(node_count, dtype=np.float64)
        if node_count:
            scores.fill(1.0 / np.sqrt(node_count) if alg == "eigenvector_centrality" else 1.0)
            for _ in range(max_iter):
                if alg == "eigenvector_centrality":
                    candidate = np.asarray(matrix @ scores).reshape(-1) + scores
                else:
                    candidate = float(alpha) * np.asarray(matrix @ scores).reshape(-1) + float(beta)
                if not np.isfinite(candidate).all():
                    raise ValueError(f"SciPy {alg} did not produce a finite score vector.")
                if alg == "eigenvector_centrality":
                    norm = float(np.linalg.norm(candidate))
                    if norm == 0:
                        raise ValueError(f"SciPy {alg} did not produce a non-zero score vector.")
                    candidate /= norm
                if np.linalg.norm(candidate - scores, ord=1) <= node_count * float(tol):
                    scores = candidate
                    break
                scores = candidate
            else:
                raise ValueError(f"SciPy {alg} failed to converge within {max_iter} iterations.")
        if alg == "katz_centrality" and normalized and node_count:
            norm = float(np.linalg.norm(scores))
            if norm == 0 or not np.isfinite(norm):
                raise ValueError("SciPy Katz normalization requires a finite non-zero score vector.")
            scores /= norm
        output = out_col or _OUTPUT_COLUMNS[alg]
        reserved = {data.graph._node, data.graph._source, data.graph._destination}
        if output in reserved:
            raise ValueError(f"SciPy {alg} output column {output!r} cannot overwrite an ID or endpoint column.")
        if data.graph._nodes is None or data.graph._node is None:
            raise ValueError(f"SciPy {alg} requires a bound node table; materialize nodes first.")
        result = data.graph.nodes(
            assign_columns(data.graph._nodes, {output: scores}), data.graph._node
        )
        from graphistry.compute.engine_coercion import restore_engine
        return restore_engine(result, original_nodes, original_edges)
    if alg not in {"pagerank", "personalized_pagerank"}:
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
        output = out_col or _OUTPUT_COLUMNS[alg]
        reserved = {data.graph._node, data.graph._source, data.graph._destination}
        if output in reserved:
            raise ValueError(f"SciPy {alg} output column {output!r} cannot overwrite a node ID or edge endpoint column.")
        nodes = data.graph._nodes
        if nodes is None or data.graph._node is None:
            raise ValueError("SciPy components require a bound node table; call materialize_nodes() before computing.")
        result = data.graph.nodes(assign_columns(nodes, {output: np.asarray(labels, dtype=np.int64)}), data.graph._node)
        from graphistry.compute.engine_coercion import restore_engine
        return restore_engine(result, original_nodes, original_edges)
    personalization = None
    if alg == "personalized_pagerank" and (
        params is None or "personalization" not in params
    ):
        raise ValueError("SciPy personalized_pagerank requires params.personalization.")
    if params is not None:
        supported_params = {"damping", "max_iter", "tol", "weights"}
        if alg == "personalized_pagerank":
            supported_params.add("personalization")
        unsupported = set(params) - supported_params
        if unsupported:
            raise ValueError(f"unsupported SciPy {alg} parameters: {sorted(unsupported)}.")
        param_damping = params.get("damping", damping)
        if not isinstance(param_damping, (int, float)) or isinstance(param_damping, bool):
            raise ValueError("SciPy PageRank damping must be a non-bool number; pass a value from 0 through 1.")
        damping = float(param_damping)
        param_max_iter = params.get("max_iter", max_iter)
        if not isinstance(param_max_iter, int) or isinstance(param_max_iter, bool):
            raise ValueError("SciPy PageRank max_iter must be an integer; pass a positive iteration count.")
        max_iter = param_max_iter
        param_tol = params.get("tol", tol)
        if not isinstance(param_tol, (int, float)) or isinstance(param_tol, bool):
            raise ValueError("SciPy PageRank tol must be a non-bool number; pass a positive finite tolerance.")
        tol = float(param_tol)
        param_weights = params.get("weights", weights)
        if param_weights is not None and not isinstance(param_weights, (str, list, tuple, np.ndarray, pd.Series)):
            raise ValueError("SciPy PageRank weights must be an edge-column name or one value per edge; pass weights=None for unweighted PageRank.")
        weights = param_weights
        personalization = params.get("personalization")
        if alg == "personalized_pagerank" and personalization is None:
            raise ValueError("SciPy personalized_pagerank personalization must be a non-null vector.")
        if personalization is not None and not isinstance(
            personalization, (list, tuple, np.ndarray, pd.Series)
        ):
            raise ValueError(
                "SciPy personalized PageRank personalization must be one value per node in node-row order."
            )
    if not isinstance(out_col, (str, type(None))) or out_col == "":
        raise ValueError("SciPy PageRank out_col must be a non-empty string or None; choose a separate output column name.")
    if not isinstance(directed, bool):
        raise ValueError("SciPy directed must be a bool; pass True or False.")
    if not isinstance(damping, (int, float)) or isinstance(damping, bool) or not 0 <= damping <= 1:
        raise ValueError("SciPy PageRank damping must be between 0 and 1; pass a value in that range.")
    if not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter <= 0:
        raise ValueError("SciPy PageRank max_iter must be a positive integer; increase it or use the default.")
    if not isinstance(tol, (int, float)) or isinstance(tol, bool) or not np.isfinite(tol) or tol <= 0:
        raise ValueError("SciPy PageRank tol must be positive and finite; pass a finite value greater than zero.")
    try:
        import scipy  # noqa: F401
    except ImportError as exc:
        raise ImportError("compute_scipy requires SciPy; install scipy or choose GraphBLAS, NetworKit, or igraph.") from exc

    original_nodes, original_edges = self._nodes, self._edges
    matrix, data = _to_scipy_with_data(self, directed, weights, validate_pagerank=True)
    output = resolve_output_column(out_col, _OUTPUT_COLUMNS[alg])
    guard_pagerank_output_column(data.graph, output)
    personalization_values = (
        None if personalization is None else np.asarray(personalization, dtype=np.float64)
    )
    scores = _pagerank(
        matrix,
        float(damping),
        max_iter,
        float(tol),
        directed=directed,
        personalization=personalization_values,
    )
    nodes = data.graph._nodes
    if nodes is None or data.graph._node is None:
        raise ValueError("SciPy PageRank requires a bound node table; call materialize_nodes() before computing.")
    result = data.graph.nodes(assign_columns(nodes, {output: scores}), data.graph._node)
    from graphistry.compute.engine_coercion import restore_engine
    return restore_engine(result, original_nodes, original_edges)
