"""Shared host-side node remapping and sparse edge builders for CPU plugins."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterator, Mapping, Optional, Protocol, Sequence, Tuple, TypeVar, Union

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

if TYPE_CHECKING:
    from graphistry.compute.typing import ArrowConvertibleSeries, SeriesT

    GraphSeries = Union[SeriesT, ArrowConvertibleSeries]

from graphistry.Engine import ensure_eager_df, is_polars_df, series_to_arrow, series_to_numpy
from graphistry.constants import DEFAULT_NODE_ID_COLUMN
from graphistry.Plottable import Plottable


@dataclass
class DenseGraphInput:
    """Dense row IDs and aligned edge data prepared from a Graphistry graph."""

    graph: Plottable
    row_vids: np.ndarray
    node_ids: np.ndarray
    pairs: np.ndarray
    weight_values: Optional[np.ndarray]


def guard_output_columns(
    graph: Plottable,
    out_cols: Union[str, Sequence[str]],
    *,
    context: str = "algorithm",
) -> None:
    """Reject output columns that replace a bound node ID or edge endpoint."""
    node_id = graph._node if graph._node is not None else DEFAULT_NODE_ID_COLUMN
    reserved_columns = {node_id, graph._source, graph._destination}
    output_columns = {out_cols} if isinstance(out_cols, str) else set(out_cols)
    collisions = output_columns.intersection(reserved_columns)
    if collisions:
        out_col = sorted(collisions)[0]
        raise ValueError(
            f"{context} output column {out_col!r} cannot overwrite the node ID column "
            "or an edge endpoint binding"
        )


def validate_nonnegative_finite_weights(
    weights: Optional[np.ndarray],
    *,
    context: str = "algorithm",
) -> None:
    """Validate raw non-negative finite edge weights before sparse aggregation."""
    if weights is None:
        return
    values = np.asarray(weights, dtype=np.float64)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{context} weights must be finite and non-negative")


_LeftT = TypeVar("_LeftT")
_RightT = TypeVar("_RightT")
_ItemT = TypeVar("_ItemT", covariant=True)


class _SizedIterable(Protocol[_ItemT]):
    def __len__(self) -> int: ...

    def __iter__(self) -> Iterator[_ItemT]: ...


def _zip_equal(
    left: _SizedIterable[_LeftT], right: _SizedIterable[_RightT], *, context: str
) -> Iterator[Tuple[_LeftT, _RightT]]:
    """Zip aligned outputs after checking equal lengths on Python 3.8+."""
    if len(left) != len(right):
        raise ValueError(f"{context} returned mismatched result lengths.")
    return zip(left, right)


def dense_endpoint_ids(
    node_series: "GraphSeries",
    endpoint_series: "GraphSeries",
    *,
    node_array: Optional[Union[pa.Array, pa.ChunkedArray]] = None,
    plugin_name: str = "igraph",
) -> np.ndarray:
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
        return np.asarray(indices.to_numpy(zero_copy_only=False), dtype=np.int64)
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
        return np.asarray(result, dtype=np.int64)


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
    node_values: Optional[np.ndarray]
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
    if node_values is None:
        if node_array is not None and pa.types.is_integer(node_array.type):
            node_values = np.asarray(node_array.to_numpy(zero_copy_only=False))
        else:
            node_values = series_to_numpy(node_series)
    assert node_values is not None

    row_vids: np.ndarray
    pairs: np.ndarray
    if use_vids:
        if node_values is None:
            if node_array is not None and pa.types.is_integer(node_array.type):
                node_values = np.asarray(node_array.to_numpy(zero_copy_only=False))
            else:
                node_values = series_to_numpy(node_series)
        if node_values.dtype.kind not in "iu" or node_values.dtype.kind == "b":
            raise ValueError("use_vids=True requires dense non-negative integer node IDs")
        row_vids = node_values.astype(np.int64, copy=False)
        if len(row_vids) and (row_vids.min() != 0 or row_vids.max() != len(row_vids) - 1):
            raise ValueError("use_vids=True requires node IDs from 0 through N-1")

        def _vid_endpoints(series: "GraphSeries") -> np.ndarray:
            endpoint_array = series_to_arrow(series)
            if endpoint_array.null_count:
                raise ValueError(f"{plugin_name} cannot preserve null edge endpoint IDs")
            if not pa.types.is_integer(endpoint_array.type):
                raise TypeError(
                    "Source and target IDs must be 0-based integers, "
                    f"found type {endpoint_array.type}"
                )
            return np.asarray(endpoint_array.to_numpy(zero_copy_only=False))

        src = _vid_endpoints(edges[working._source])
        dst = _vid_endpoints(edges[working._destination])
        src = src.astype(np.int64, copy=False)
        dst = dst.astype(np.int64, copy=False)
        if ((src < 0) | (src >= len(row_vids))).any() or ((dst < 0) | (dst >= len(row_vids))).any():
            raise ValueError("edge endpoint ID is not present in node IDs")
        pairs = np.empty((len(src), 2), dtype=np.int64)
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
        weight_values = np.asarray(weight_name)
        if len(weight_values) != len(edges):
            raise ValueError("weights must have one value per edge")
    return DenseGraphInput(working, row_vids, node_values, pairs, weight_values)


_MAX_KEY_WIDTH = 3_037_000_499  # isqrt(2**63 - 1): largest node count whose pair keys fit int64


def _pair_keys(pairs: np.ndarray) -> Optional[Tuple[np.ndarray, int]]:
    """One int64 per (source, target) row that sorts like the rows, or None when the ids do not fit."""
    if len(pairs) == 0 or pairs.min() < 0:
        return None
    width = int(pairs.max()) + 1
    if width > _MAX_KEY_WIDTH:
        return None
    return pairs[:, 0] * width + pairs[:, 1], width


def _pairs_from_keys(keys: np.ndarray, width: int) -> np.ndarray:
    pairs = np.empty((len(keys), 2), dtype=np.int64)
    np.floor_divide(keys, width, out=pairs[:, 0])
    np.remainder(keys, width, out=pairs[:, 1])
    return pairs


def unique_pairs(pairs: np.ndarray) -> np.ndarray:
    """``np.unique(pairs, axis=0)``, sorting one integer key per row instead of two-column records."""
    pairs = np.asarray(pairs, dtype=np.int64)
    keyed = _pair_keys(pairs)
    if keyed is None:
        return np.ascontiguousarray(np.unique(pairs, axis=0))
    return _pairs_from_keys(np.unique(keyed[0]), keyed[1])


def unique_pairs_inverse(pairs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Unique rows, and for each input row the position of its unique row."""
    pairs = np.asarray(pairs, dtype=np.int64)
    keyed = _pair_keys(pairs)
    if keyed is None:
        unique, inverse = np.unique(pairs, axis=0, return_inverse=True)
        return np.ascontiguousarray(unique), inverse.reshape(-1)
    keys, inverse = np.unique(keyed[0], return_inverse=True)
    return _pairs_from_keys(keys, keyed[1]), inverse.reshape(-1)


def edge_multiplicity(pairs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return unique directed edge pairs and their integer multiplicities."""
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError("edge pairs must have shape (E, 2)")
    pairs = np.asarray(pairs, dtype=np.int64)
    keyed = _pair_keys(pairs)
    if keyed is None:
        unique, counts = np.unique(pairs, axis=0, return_counts=True)
        return np.ascontiguousarray(unique), counts.astype(np.int64, copy=False)
    keys, counts = np.unique(keyed[0], return_counts=True)
    return _pairs_from_keys(keys, keyed[1]), counts.astype(np.int64, copy=False)


def simple_undirected_pairs(pairs: np.ndarray) -> np.ndarray:
    """Canonicalize endpoint order and deduplicate an undirected edge list."""
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError("edge pairs must have shape (E, 2)")
    pairs = np.asarray(pairs, dtype=np.int64)
    canonical = np.column_stack((np.minimum(pairs[:, 0], pairs[:, 1]), np.maximum(pairs[:, 0], pairs[:, 1])))
    return unique_pairs(canonical)
