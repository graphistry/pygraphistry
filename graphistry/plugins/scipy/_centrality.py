"""PageRank and sparse iterative centrality kernels."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping, Optional

import numpy as np
import pandas as pd

from graphistry._output_column import resolve_output_column
from graphistry.Engine import assign_columns
from graphistry.Plottable import Plottable
from graphistry.plugins._cpu_graph_substrate import guard_pagerank_output_column
from ._conversion import _to_scipy_with_data

if TYPE_CHECKING:
    from scipy.sparse import csr_matrix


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
        raise ValueError(
            "SciPy PageRank weights must be finite and non-negative; correct the values or pass weights=None for unweighted PageRank."
        )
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


def run_iterative_centrality(
    self: Plottable,
    alg: str,
    out_col: Optional[str],
    directed: bool,
    weights: Any,
    params: Optional[Mapping[str, Any]],
    output_columns: Mapping[str, str],
) -> Plottable:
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
        output = out_col or output_columns[alg]
        reserved = {data.graph._node, data.graph._source, data.graph._destination}
        if output in reserved:
            raise ValueError(f"SciPy {alg} output column {output!r} cannot overwrite an ID or endpoint column.")
        if data.graph._nodes is None or data.graph._node is None:
            raise ValueError(f"SciPy {alg} requires a bound node table; materialize nodes first.")
        result = data.graph.nodes(assign_columns(data.graph._nodes, {output: scores}), data.graph._node)
        from graphistry.compute.engine_coercion import restore_engine

        return restore_engine(result, original_nodes, original_edges)


def run_pagerank(
    self: Plottable,
    alg: str,
    out_col: Optional[str],
    directed: bool,
    damping: float,
    max_iter: int,
    tol: float,
    weights: Any,
    params: Optional[Mapping[str, Any]],
    output_columns: Mapping[str, str],
) -> Plottable:
    personalization = None
    if alg == "personalized_pagerank" and (params is None or "personalization" not in params):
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
            raise ValueError(
                "SciPy PageRank weights must be an edge-column name or one value per edge; pass weights=None for unweighted PageRank."
            )
        weights = param_weights
        personalization = params.get("personalization")
        if alg == "personalized_pagerank" and personalization is None:
            raise ValueError("SciPy personalized_pagerank personalization must be a non-null vector.")
        if personalization is not None and not isinstance(personalization, (list, tuple, np.ndarray, pd.Series)):
            raise ValueError("SciPy personalized PageRank personalization must be one value per node in node-row order.")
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
    output = resolve_output_column(out_col, output_columns[alg])
    guard_pagerank_output_column(data.graph, output)
    personalization_values = None if personalization is None else np.asarray(personalization, dtype=np.float64)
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


def run_degree_centrality(
    self: Plottable,
    alg: str,
    out_col: Optional[str],
    directed: bool,
    weights: Any,
    params: Optional[Mapping[str, Any]],
    output_columns: Mapping[str, str],
) -> Plottable:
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
            scores = (np.asarray(matrix.sum(axis=0)).reshape(-1) + np.asarray(matrix.sum(axis=1)).reshape(-1)) / (
                len(data.row_vids) - 1
            )
        else:
            scores = np.asarray(matrix.sum(axis=1)).reshape(-1) / (len(data.row_vids) - 1)
            loop_rows = np.flatnonzero(matrix.diagonal())
            scores[loop_rows] += 1.0 / (len(data.row_vids) - 1)
        output = out_col or output_columns[alg]
        reserved = {data.graph._node, data.graph._source, data.graph._destination}
        if output in reserved:
            raise ValueError(f"SciPy {alg} output column {output!r} cannot overwrite a node ID or edge endpoint column.")
        nodes = data.graph._nodes
        if nodes is None or data.graph._node is None:
            raise ValueError(f"SciPy {alg} requires a bound node table; call materialize_nodes() before computing.")
        result = data.graph.nodes(assign_columns(nodes, {output: np.asarray(scores, dtype=np.float64)}), data.graph._node)
        from graphistry.compute.engine_coercion import restore_engine

        return restore_engine(result, original_nodes, original_edges)
