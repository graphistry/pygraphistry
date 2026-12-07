"""Dense graph to optional SciPy sparse matrix conversion."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from graphistry.Plottable import Plottable
from graphistry.plugins._cpu_graph_substrate import (
    DenseGraphInput,
    prepare_dense_graph_input,
    validate_nonnegative_finite_weights,
)

if TYPE_CHECKING:
    from graphistry.compute.typing import ArrowConvertibleSeries, SeriesT

WeightInput = Optional[
    Union[str, Sequence[float], np.ndarray, "SeriesT", "ArrowConvertibleSeries"]
]

if TYPE_CHECKING:
    from scipy.sparse import coo_matrix, csr_matrix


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
    weights: WeightInput = None,
) -> "csr_matrix":
    """Build a SciPy CSR adjacency matrix using dense row IDs."""
    matrix, _data = _to_scipy_with_data(self, directed, weights)
    return matrix


def _to_scipy_with_data(
    self: Plottable,
    directed: bool,
    weights: WeightInput,
    *,
    validate_nonnegative_finite: bool = False,
    weight_context: str = "algorithm",
) -> Tuple["csr_matrix", DenseGraphInput]:
    if not isinstance(directed, bool):
        raise ValueError("SciPy directed must be a bool; pass True or False.")
    data = prepare_dense_graph_input(self, False, {"weights": weights}, plugin_name="SciPy")
    if validate_nonnegative_finite:
        validate_nonnegative_finite_weights(data.weight_values, context=weight_context)
    pairs = data.pairs
    values = data.weight_values
    if not directed:
        pairs = np.concatenate((pairs, pairs[:, ::-1]), axis=0)
        if values is not None:
            values = np.concatenate((values, values))
    return to_csr(pairs, len(data.row_vids), values), data
