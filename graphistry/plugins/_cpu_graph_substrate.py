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
    src_ids: np.ndarray
    dst_ids: np.ndarray
    weight_values: Optional[np.ndarray]
    _node_ids: Optional[np.ndarray] = None
    _pairs: Optional[np.ndarray] = None

    @property
    def node_ids(self) -> np.ndarray:
        if self._node_ids is None:
            nodes = self.graph._nodes
            node_col = self.graph._node
            if nodes is None or node_col is None:
                raise ValueError("CPU graph plugins require node ID values")
            self._node_ids = series_to_numpy(nodes[node_col])
        return self._node_ids

    @property
    def pairs(self) -> np.ndarray:
        """(E, 2) int64 C-contiguous row/col pairs, built lazily for non-GraphBLAS callers."""
        if self._pairs is None:
            pairs = np.empty((len(self.src_ids), 2), dtype=np.int64)
            pairs[:, 0] = self.src_ids
            pairs[:, 1] = self.dst_ids
            self._pairs = pairs
        return self._pairs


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


def _arrow_has_null_or_nan(array: Union[pa.Array, pa.ChunkedArray]) -> bool:
    if array.null_count:
        return True
    if pa.types.is_floating(array.type) and len(array):
        return bool(pc.any(pc.is_nan(array)).as_py())
    return False


def _arrow_id_type_family(arr_type: pa.DataType) -> str:
    if pa.types.is_string(arr_type) or pa.types.is_large_string(arr_type):
        return "string"
    if (
        pa.types.is_binary(arr_type)
        or pa.types.is_large_binary(arr_type)
        or pa.types.is_fixed_size_binary(arr_type)
    ):
        return "binary"
    return "other"


def _cast_arrow_id_array(
    array: Union[pa.Array, pa.ChunkedArray],
    target_type: pa.DataType,
) -> Union[pa.Array, pa.ChunkedArray]:
    try:
        return pc.cast(array, target_type)
    except pa.ArrowNotImplementedError:
        if target_type == pa.large_string():
            return pc.cast(pc.cast(array, pa.string()), pa.large_string())
        if target_type == pa.large_binary():
            return pc.cast(pc.cast(array, pa.binary()), pa.large_binary())
        raise


def _normalize_arrow_id_array(
    array: Union[pa.Array, pa.ChunkedArray],
) -> Union[pa.Array, pa.ChunkedArray]:
    """Normalize Arrow ID types that lack pc.index_in / pc.count_distinct kernels."""
    arr_type = array.type
    if pa.types.is_dictionary(arr_type):
        val_type = arr_type.value_type
        val_type_name = str(val_type)
        target_type: Optional[pa.DataType] = None
        if val_type_name == "string_view" or pa.types.is_string(val_type):
            target_type = pa.large_string()
        elif val_type_name == "binary_view" or pa.types.is_binary(val_type):
            target_type = pa.large_binary()
        if target_type is not None:
            if isinstance(array, pa.ChunkedArray):
                chunks = [
                    pc.take(_cast_arrow_id_array(chunk.dictionary, target_type), chunk.indices)
                    if isinstance(chunk, pa.DictionaryArray)
                    else _cast_arrow_id_array(chunk, target_type)
                    for chunk in array.chunks
                ]
                return pa.chunked_array(chunks, type=target_type)
            if isinstance(array, pa.DictionaryArray):
                return pc.take(_cast_arrow_id_array(array.dictionary, target_type), array.indices)
        if isinstance(array, pa.ChunkedArray):
            decoded_chunks = [
                chunk.dictionary_decode() if isinstance(chunk, pa.DictionaryArray) else chunk
                for chunk in array.chunks
            ]
            array = pa.chunked_array(decoded_chunks, type=val_type)
        elif isinstance(array, pa.DictionaryArray):
            array = array.dictionary_decode()
        arr_type = array.type
    arr_type_name = str(arr_type)
    if arr_type_name == "string_view":
        return _cast_arrow_id_array(array, pa.large_string())
    if arr_type_name == "binary_view":
        return _cast_arrow_id_array(array, pa.large_binary())
    return array


def _exact_pandas_indexer(nodes: np.ndarray, node_index: pd.Index, endpoints: np.ndarray) -> np.ndarray:
    if (nodes.dtype.kind == "f" and endpoints.dtype.kind in "iu") or (
        nodes.dtype.kind in "iu" and endpoints.dtype.kind == "f"
    ):
        return pd.Index(nodes.astype(object)).get_indexer(pd.Index(endpoints.astype(object)))
    return node_index.get_indexer(pd.Index(endpoints))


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
            node_array = _normalize_arrow_id_array(series_to_arrow(node_series))
        else:
            node_array = _normalize_arrow_id_array(node_array)
        if not node_array_is_validated:
            if _arrow_has_null_or_nan(node_array):
                raise ValueError(f"{plugin_name} cannot preserve null node IDs")
            if pc.count_distinct(node_array).as_py() != len(node_array):
                raise ValueError(f"duplicate node IDs are not supported by {plugin_name}")
        endpoint_array = _normalize_arrow_id_array(series_to_arrow(endpoint_series))
        if _arrow_has_null_or_nan(endpoint_array):
            raise ValueError(f"{plugin_name} cannot preserve null edge endpoint IDs")
        if isinstance(node_array, pa.ChunkedArray):
            node_array = node_array.combine_chunks()
        if _arrow_id_type_family(node_array.type) != _arrow_id_type_family(endpoint_array.type):
            if len(endpoint_array) > 0:
                raise ValueError("unknown endpoint IDs")
            return np.empty(0, dtype=np.int64)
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
        if bool(pd.isna(nodes).any()):
            raise ValueError(f"{plugin_name} cannot preserve null node IDs")
        node_index = pd.Index(nodes)
        if not node_index.is_unique:
            raise ValueError(f"duplicate node IDs are not supported by {plugin_name}")
        if bool(pd.isna(endpoints).any()):
            raise ValueError(f"{plugin_name} cannot preserve null edge endpoint IDs")
        result = _exact_pandas_indexer(nodes, node_index, endpoints)
        if bool((result < 0).any()):
            raise ValueError("unknown endpoint IDs")
        return np.asarray(result, dtype=np.int64)


def _dense_endpoint_ids_pair(
    node_series: "GraphSeries",
    source_series: "GraphSeries",
    destination_series: "GraphSeries",
    *,
    node_array: Optional[Union[pa.Array, pa.ChunkedArray]] = None,
    node_values: Optional[np.ndarray] = None,
    plugin_name: str = "igraph",
) -> Tuple[np.ndarray, np.ndarray]:
    """Map source and destination endpoints in one Arrow lookup, preserving dense node order."""
    node_array_is_validated = node_array is not None
    try:
        if node_array is None:
            node_array = _normalize_arrow_id_array(series_to_arrow(node_series))
        else:
            node_array = _normalize_arrow_id_array(node_array)
        if not node_array_is_validated:
            if _arrow_has_null_or_nan(node_array):
                raise ValueError(f"{plugin_name} cannot preserve null node IDs")
            if pc.count_distinct(node_array).as_py() != len(node_array):
                raise ValueError(f"duplicate node IDs are not supported by {plugin_name}")
        source_array = _normalize_arrow_id_array(series_to_arrow(source_series))
        if _arrow_has_null_or_nan(source_array):
            raise ValueError(f"{plugin_name} cannot preserve null edge endpoint IDs")
        destination_array = _normalize_arrow_id_array(series_to_arrow(destination_series))
        if _arrow_has_null_or_nan(destination_array):
            raise ValueError(f"{plugin_name} cannot preserve null edge endpoint IDs")
        if isinstance(node_array, pa.ChunkedArray):
            node_array = node_array.combine_chunks()
        node_family = _arrow_id_type_family(node_array.type)
        if source_array.type == destination_array.type:
            if len(source_array) == 0 and len(destination_array) == 0:
                return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
            if node_family != _arrow_id_type_family(source_array.type):
                raise ValueError("unknown endpoint IDs")
            source_chunks = (
                list(source_array.chunks) if isinstance(source_array, pa.ChunkedArray) else [source_array]
            )
            destination_chunks = (
                list(destination_array.chunks)
                if isinstance(destination_array, pa.ChunkedArray)
                else [destination_array]
            )
            combined = pa.chunked_array(source_chunks + destination_chunks, type=source_array.type)
            indices = pc.index_in(combined, value_set=node_array)
            if indices.null_count:
                raise ValueError("unknown endpoint IDs")
            source_size = len(source_array)
            source = np.asarray(indices.slice(0, source_size).to_numpy(zero_copy_only=False), dtype=np.int64)
            destination = np.asarray(indices.slice(source_size).to_numpy(zero_copy_only=False), dtype=np.int64)
            return source, destination
        if node_family != _arrow_id_type_family(source_array.type):
            if len(source_array) > 0:
                raise ValueError("unknown endpoint IDs")
            source = np.empty(0, dtype=np.int64)
        else:
            source_indices = pc.index_in(source_array, value_set=node_array)
            if source_indices.null_count:
                raise ValueError("unknown endpoint IDs")
            source = np.asarray(source_indices.to_numpy(zero_copy_only=False), dtype=np.int64)
        if node_family != _arrow_id_type_family(destination_array.type):
            if len(destination_array) > 0:
                raise ValueError("unknown endpoint IDs")
            destination = np.empty(0, dtype=np.int64)
        else:
            destination_indices = pc.index_in(destination_array, value_set=node_array)
            if destination_indices.null_count:
                raise ValueError("unknown endpoint IDs")
            destination = np.asarray(destination_indices.to_numpy(zero_copy_only=False), dtype=np.int64)
        return source, destination
    except (
        pa.ArrowInvalid,
        pa.ArrowNotImplementedError,
        pa.ArrowTypeError,
        TypeError,
        NotImplementedError,
        OverflowError,
    ):
        nodes = node_values if node_values is not None else series_to_numpy(node_series)
        if bool(pd.isna(nodes).any()):
            raise ValueError(f"{plugin_name} cannot preserve null node IDs")
        node_index = pd.Index(nodes)
        if not node_index.is_unique:
            raise ValueError(f"duplicate node IDs are not supported by {plugin_name}")
        source_values = series_to_numpy(source_series)
        if bool(pd.isna(source_values).any()):
            raise ValueError(f"{plugin_name} cannot preserve null edge endpoint IDs")
        destination_values = series_to_numpy(destination_series)
        if bool(pd.isna(destination_values).any()):
            raise ValueError(f"{plugin_name} cannot preserve null edge endpoint IDs")
        source = _exact_pandas_indexer(nodes, node_index, source_values)
        if bool((source < 0).any()):
            raise ValueError("unknown endpoint IDs")
        destination = _exact_pandas_indexer(nodes, node_index, destination_values)
        if bool((destination < 0).any()):
            raise ValueError("unknown endpoint IDs")
        return np.asarray(source, dtype=np.int64), np.asarray(destination, dtype=np.int64)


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
        node_array = _normalize_arrow_id_array(series_to_arrow(node_series))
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
        if _arrow_has_null_or_nan(node_array):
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
    row_vids: np.ndarray
    if use_vids:
        if node_values is None:
            if node_array is not None and pa.types.is_integer(node_array.type):
                node_values = np.asarray(node_array.to_numpy(zero_copy_only=False))
            else:
                node_values = series_to_numpy(node_series)
        assert node_values is not None
        if node_values.dtype.kind not in "iu" or node_values.dtype.kind == "b":
            raise ValueError("use_vids=True requires dense non-negative integer node IDs")
        row_vids = node_values.astype(np.int64, copy=False)
        if len(row_vids) and (row_vids.min() != 0 or row_vids.max() != len(row_vids) - 1):
            raise ValueError("use_vids=True requires node IDs from 0 through N-1")

        def _vid_endpoints(series: "GraphSeries") -> np.ndarray:
            endpoint_array = series_to_arrow(series)
            if _arrow_has_null_or_nan(endpoint_array):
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
    else:
        src, dst = _dense_endpoint_ids_pair(
            node_series,
            edges[working._source],
            edges[working._destination],
            node_array=node_array,
            node_values=node_values,
            plugin_name=plugin_name,
        )
        row_vids = np.arange(len(nodes), dtype=np.int64)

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
    src_ids = np.ascontiguousarray(src, dtype=np.int64)
    dst_ids = np.ascontiguousarray(dst, dtype=np.int64)
    return DenseGraphInput(
        graph=working,
        row_vids=row_vids,
        src_ids=src_ids,
        dst_ids=dst_ids,
        weight_values=weight_values,
        _node_ids=node_values,
    )


def edge_multiplicity(pairs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return unique directed edge pairs and their integer multiplicities."""
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError("edge pairs must have shape (E, 2)")
    unique, counts = np.unique(np.asarray(pairs, dtype=np.int64), axis=0, return_counts=True)
    return np.ascontiguousarray(unique), counts.astype(np.int64, copy=False)


def simple_undirected_pairs(pairs: np.ndarray) -> np.ndarray:
    """Canonicalize endpoint order and deduplicate an undirected edge list."""
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError("edge pairs must have shape (E, 2)")
    pairs = np.asarray(pairs, dtype=np.int64)
    canonical = np.column_stack((np.minimum(pairs[:, 0], pairs[:, 1]), np.maximum(pairs[:, 0], pairs[:, 1])))
    return np.ascontiguousarray(np.unique(canonical, axis=0))
