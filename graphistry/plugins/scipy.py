"""Optional SciPy sparse graph conversion and PageRank."""

from typing import TYPE_CHECKING, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from graphistry._output_column import resolve_output_column
from graphistry.Engine import assign_columns
from graphistry.Plottable import Plottable
from graphistry.plugins._cpu_graph_substrate import (
    DenseGraphInput,
    guard_pagerank_output_column,
    prepare_dense_graph_input,
    to_csr,
    validate_pagerank_weights,
)

if TYPE_CHECKING:
    from scipy.sparse import csr_matrix

compute_algs = ("pagerank",)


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
        raise ValueError("directed must be a bool")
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


def _pagerank(
    adjacency: "csr_matrix", damping: float, max_iter: int, tol: float, directed: bool = True
) -> np.ndarray:
    matrix = adjacency.tocsr()
    n = matrix.shape[0]
    if n == 0:
        return np.asarray([], dtype=np.float64)
    weights = np.asarray(matrix.data, dtype=np.float64)
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("PageRank weights must be finite and non-negative")
    out_degree = np.asarray(matrix.sum(axis=1)).reshape(-1)
    active = out_degree > 0
    inverse = np.zeros(n, dtype=np.float64)
    inverse[active] = 1.0 / out_degree[active]
    incoming = matrix.transpose().tocsr() if directed else matrix
    rank = np.full(n, 1.0 / n, dtype=np.float64)
    for _ in range(max_iter):
        dangling_mass = float(rank[~active].sum())
        candidate = damping * (incoming @ (rank * inverse))
        candidate += (1.0 - damping + damping * dangling_mass) / n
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
    params: Optional[Mapping[str, Union[str, int, float, Sequence[float], np.ndarray, pd.Series]]] = None,
) -> Plottable:
    """Compute SciPy CSR PageRank and attach scores to the node table."""
    if alg not in compute_algs:
        raise ValueError("SciPy currently supports only alg='pagerank'")
    if params is not None:
        supported_params = {"damping", "max_iter", "tol", "weights"}
        unsupported = set(params) - supported_params
        if unsupported:
            raise ValueError(f"unsupported SciPy PageRank parameters: {sorted(unsupported)}")
        param_damping = params.get("damping", damping)
        if not isinstance(param_damping, (int, float)) or isinstance(param_damping, bool):
            raise ValueError("damping must be a real number")
        damping = float(param_damping)
        param_max_iter = params.get("max_iter", max_iter)
        if not isinstance(param_max_iter, int) or isinstance(param_max_iter, bool):
            raise ValueError("max_iter must be an integer")
        max_iter = param_max_iter
        param_tol = params.get("tol", tol)
        if not isinstance(param_tol, (int, float)) or isinstance(param_tol, bool):
            raise ValueError("tol must be a real number")
        tol = float(param_tol)
        param_weights = params.get("weights", weights)
        if param_weights is not None and not isinstance(param_weights, (str, list, tuple, np.ndarray, pd.Series)):
            raise ValueError("weights must be a column name or sequence")
        weights = param_weights
    if not isinstance(out_col, (str, type(None))) or out_col == "":
        raise ValueError("out_col must be a non-empty string or None")
    if not isinstance(directed, bool):
        raise ValueError("directed must be a bool")
    if not isinstance(damping, (int, float)) or isinstance(damping, bool) or not 0 <= damping <= 1:
        raise ValueError("damping must be between 0 and 1")
    if not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter <= 0:
        raise ValueError("max_iter must be a positive integer")
    if not isinstance(tol, (int, float)) or isinstance(tol, bool) or not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be positive and finite")
    try:
        import scipy  # noqa: F401
    except ImportError as exc:
        raise ImportError("compute_scipy requires SciPy") from exc

    original_nodes, original_edges = self._nodes, self._edges
    matrix, data = _to_scipy_with_data(self, directed, weights, validate_pagerank=True)
    output = resolve_output_column(out_col, "pagerank")
    guard_pagerank_output_column(data.graph, output)
    scores = _pagerank(matrix, float(damping), max_iter, float(tol), directed=directed)
    nodes = data.graph._nodes
    if nodes is None or data.graph._node is None:
        raise ValueError("SciPy PageRank requires a bound node table")
    result = data.graph.nodes(assign_columns(nodes, {output: scores}), data.graph._node)
    from graphistry.compute.engine_coercion import restore_engine
    return restore_engine(result, original_nodes, original_edges)
