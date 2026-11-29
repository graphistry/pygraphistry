"""Shared host-side node remapping and sparse edge builders for CPU plugins."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping, Optional, Tuple, cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

if TYPE_CHECKING:
    from numpy.typing import NDArray

from graphistry.Engine import ensure_eager_df, is_polars_df, series_to_arrow, series_to_numpy
from graphistry.Plottable import Plottable


@dataclass
class DenseGraphInput:
    """Dense row IDs and aligned edge data prepared from a Graphistry graph."""

    graph: Plottable
    row_vids: NDArray[Any]
    pairs: NDArray[Any]
    weight_values: Optional[NDArray[Any]]


def dense_endpoint_ids(
    node_series: Any,
    endpoint_series: Any,
    *,
    node_array: Optional[Any] = None,
    plugin_name: str = "igraph",
) -> NDArray[Any]:
    """Map endpoint values to dense node-row IDs, preserving Arrow-native types."""
    node_array_is_validated = node_array is not None
    try:
        if node_array is None:
            node_array = series_to_arrow(node_series)
        if not node_array_is_validated:
            if node_array.null_count:
                raise ValueError(f"{plugin_name} cannot preserve null node IDs")
            if pc.count_distinct(node_array).as_py() != len(node_array):
                raise ValueError(f"duplicate node IDs are not supported by {plugin_name}")
        endpoint_array = series_to_arrow(endpoint_series)
        if endpoint_array.null_count:
            raise ValueError(f"{plugin_name} cannot preserve null edge endpoint IDs")
        indices = pc.index_in(endpoint_array, value_set=node_array)
        if indices.null_count:
            raise ValueError("unknown endpoint IDs")
        return cast("NDArray[Any]", np.asarray(indices.to_numpy(zero_copy_only=False), dtype=np.int64))
    except (
        pa.ArrowInvalid,
        pa.ArrowNotImplementedError,
        pa.ArrowTypeError,
        TypeError,
        NotImplementedError,
        OverflowError,
    ):
        nodes = series_to_numpy(node_series)
        endpoints = series_to_numpy(endpoint_series)
        node_index = pd.Index(nodes)
        if not node_index.is_unique:
            raise ValueError(f"duplicate node IDs are not supported by {plugin_name}")
        if bool(pd.isna(nodes).any()):
            raise ValueError(f"{plugin_name} cannot preserve null node IDs")
        if bool(pd.isna(endpoints).any()):
            raise ValueError(f"{plugin_name} cannot preserve null edge endpoint IDs")
        result = node_index.get_indexer(endpoints)
        if bool((result < 0).any()):
            raise ValueError("unknown endpoint IDs")
        return cast("NDArray[Any]", np.asarray(result, dtype=np.int64))


def prepare_dense_graph_input(
    graph: Plottable,
    use_vids: bool,
    params: Mapping[str, object],
    *,
    plugin_name: str = "igraph",
) -> DenseGraphInput:
    """Materialize native Polars tables and build dense C-contiguous edge pairs."""
    working = graph.bind()
    if working._nodes is None or working._node is None:
        if is_polars_df(working._edges):
            working = working.materialize_nodes(engine="polars")
        else:
            working = working.materialize_nodes()
    nodes = ensure_eager_df(working._nodes)
    edges = ensure_eager_df(working._edges)
    if nodes is None or edges is None or working._node is None:
        raise ValueError("CPU graph plugins require bound node and edge tables")
    if nodes is not working._nodes or edges is not working._edges:
        working = working.nodes(nodes, working._node).edges(
            edges, working._source, working._destination, edge=working._edge
        )

    node_series = nodes[working._node]
    try:
        node_array = series_to_arrow(node_series)
    except (
        pa.ArrowInvalid,
        pa.ArrowNotImplementedError,
        pa.ArrowTypeError,
        TypeError,
        NotImplementedError,
        OverflowError,
    ):
        node_array = None
    if node_array is not None:
        if node_array.null_count:
            raise ValueError(f"{plugin_name} cannot preserve null node IDs")
        try:
            distinct_count = pc.count_distinct(node_array).as_py()
        except pa.ArrowNotImplementedError:
            node_array = None
        else:
            if distinct_count != len(node_array):
                raise ValueError(f"duplicate node IDs are not supported by {plugin_name}")
    node_values: Optional[NDArray[Any]]
    if node_array is None:
        node_values = series_to_numpy(node_series)
        if bool(pd.isna(node_values).any()):
            raise ValueError(f"{plugin_name} cannot preserve null node IDs")
        if not pd.Index(node_values).is_unique:
            raise ValueError(f"duplicate node IDs are not supported by {plugin_name}")
    else:
        node_values = None
    if node_array is not None:
        node_count = len(node_array)
    elif node_values is not None:
        node_count = len(node_values)
    else:
        raise ValueError("CPU graph plugins require node ID values")
    if node_count != len(nodes):
        raise ValueError("invalid node ID column")

    if use_vids:
        if node_values is None:
            node_values = series_to_numpy(node_series)
        if node_values.dtype.kind not in "iu" or node_values.dtype.kind == "b":
            raise ValueError("use_vids=True requires dense non-negative integer node IDs")
        row_vids: NDArray[Any] = node_values.astype(np.int64, copy=False)
        if len(row_vids) and (row_vids.min() != 0 or row_vids.max() != len(row_vids) - 1):
            raise ValueError("use_vids=True requires node IDs from 0 through N-1")
        src = series_to_numpy(edges[working._source])
        dst = series_to_numpy(edges[working._destination])
        if bool(pd.isna(src).any()) or bool(pd.isna(dst).any()):
            raise ValueError(f"{plugin_name} cannot preserve null edge endpoint IDs")
        try:
            src = src.astype(np.int64, copy=False)
            dst = dst.astype(np.int64, copy=False)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("use_vids=True requires dense non-negative integer endpoint IDs") from error
        if ((src < 0) | (src >= len(row_vids))).any() or ((dst < 0) | (dst >= len(row_vids))).any():
            raise ValueError("edge endpoint ID is not present in node IDs")
        pairs: NDArray[Any] = np.empty((len(src), 2), dtype=np.int64)
        pairs[:, 0], pairs[:, 1] = src, dst
    else:
        src = dense_endpoint_ids(node_series, edges[working._source], node_array=node_array, plugin_name=plugin_name)
        dst = dense_endpoint_ids(node_series, edges[working._destination], node_array=node_array, plugin_name=plugin_name)
        row_vids = np.arange(len(nodes), dtype=np.int64)
        pairs = np.empty((len(src), 2), dtype=np.int64)
        pairs[:, 0], pairs[:, 1] = src, dst

    weight_name = params.get("weights")
    weight_values = None
    if isinstance(weight_name, str):
        if weight_name not in edges.columns:
            raise ValueError(f"weight column {weight_name!r} is missing")
        weight_values = series_to_numpy(edges[weight_name])
    elif weight_name is not None:
        weight_values = cast("NDArray[Any]", np.asarray(weight_name))
        if len(weight_values) != len(edges):
            raise ValueError("weights must have one value per edge")
    return DenseGraphInput(working, row_vids, pairs, weight_values)


def edge_multiplicity(pairs: NDArray[Any]) -> Tuple[NDArray[Any], NDArray[Any]]:
    """Return unique directed edge pairs and their integer multiplicities."""
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError("edge pairs must have shape (E, 2)")
    unique, counts = np.unique(np.asarray(pairs, dtype=np.int64), axis=0, return_counts=True)
    return cast("NDArray[Any]", np.ascontiguousarray(unique)), counts.astype(np.int64, copy=False)


def simple_undirected_pairs(pairs: NDArray[Any]) -> NDArray[Any]:
    """Canonicalize endpoint order and deduplicate an undirected edge list."""
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError("edge pairs must have shape (E, 2)")
    pairs = np.asarray(pairs, dtype=np.int64)
    canonical = np.column_stack((np.minimum(pairs[:, 0], pairs[:, 1]), np.maximum(pairs[:, 0], pairs[:, 1])))
    return cast("NDArray[Any]", np.ascontiguousarray(np.unique(canonical, axis=0)))


def to_coo(pairs: NDArray[Any], node_count: int, weights: Optional[NDArray[Any]] = None) -> Any:
    """Build an optional SciPy COO adjacency matrix from dense edge pairs."""
    from scipy.sparse import coo_matrix

    values = np.ones(len(pairs), dtype=np.float64) if weights is None else np.asarray(weights)
    return coo_matrix((values, (pairs[:, 0], pairs[:, 1])), shape=(node_count, node_count))


def to_csr(pairs: NDArray[Any], node_count: int, weights: Optional[NDArray[Any]] = None) -> Any:
    """Build an optional SciPy CSR adjacency matrix from dense edge pairs."""
    return to_coo(pairs, node_count, weights).tocsr()
