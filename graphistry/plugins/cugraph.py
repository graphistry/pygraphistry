from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Set, Tuple, Type, TypeVar, Union

import numpy as np
import pandas as pd
import warnings
from contextlib import contextmanager
from contextvars import ContextVar
from types import ModuleType
from typing_extensions import Concatenate, ParamSpec

from graphistry.constants import NODE
from graphistry.compute.device_order import (
    attach_ordered_node_columns,
    device_ordered_output,
    ordered_vertex_ids,
)
from graphistry.compute.typing import DataFrameT, SeriesT
from graphistry.compute.typing import NodeId
from graphistry.Engine import EngineAbstract, is_dask_cudf_df
from graphistry.Engine import is_cudf_series
from graphistry.Plottable import Plottable
from graphistry.plugins_types.cugraph_types import CuGraphKind
from graphistry.util import setup_logger

if TYPE_CHECKING:
    from pandas.api.extensions import ExtensionArray
    import cugraph

logger = setup_logger(__name__)

P = ParamSpec('P')
T = TypeVar('T')
# what a cuGraph entry point returns varies: a frame, a tuple, a graph or a distributed frame
CuGraphCall = Callable[..., Any]
CuGraphParam = Union[NodeId, None, List[NodeId], SeriesT]
CuGraphParams = Mapping[str, CuGraphParam]

_TRANSPOSED_ARC_ALGS = frozenset({'pagerank'})

#import logging
#logger.setLevel(logging.DEBUG)


# preferring igraph naming convetions over graphistry.constants
SRC_CUGRAPH = 'source'
DST_CUGRAPH = 'target'
NODE_CUGRAPH = NODE


def _component_label_max(component_values: SeriesT) -> Optional[int]:
    """Largest existing component label via a reduction on the column, without a host copy."""
    max_value = component_values.max()
    return None if pd.isna(max_value) else int(max_value)


def _allocate_singleton_component_labels_after(
    max_label: Optional[int],
    count: int,
    dtype: Union[np.dtype, Type[np.generic]],
    used_labels: Optional[Iterable[Optional[Union[int, np.integer]]]] = None,
) -> Tuple[np.dtype, Union[range, List[int]], bool]:
    """Choose integer labels for missing component nodes after the largest existing label.

    `max_label` is None when there are no existing labels. `used_labels` is only consulted when the
    int64 label space overflows; pass it when the caller has the labels on the host.
    """
    label_dtype = np.dtype(dtype)
    if count < 0:
        raise ValueError('count must be non-negative')
    first_label = 0 if max_label is None else int(max_label) + 1
    labels = range(first_label, first_label + count)
    if count == 0:
        return label_dtype, labels, False

    label_info = np.iinfo(label_dtype)
    last_label = first_label + count - 1
    if last_label <= label_info.max:
        return label_dtype, labels, False

    if label_dtype.kind == 'u' and last_label <= np.iinfo(np.uint64).max:
        return np.dtype('uint64'), labels, True
    if last_label <= np.iinfo(np.int64).max:
        return np.dtype('int64'), labels, True

    if used_labels is None:
        raise OverflowError('cuGraph component labels cannot represent additional singleton IDs')

    used = {int(label) for label in used_labels if label is not None}
    singleton_labels: List[int] = []
    next_label = 0
    while len(singleton_labels) < count:
        if next_label not in used:
            singleton_labels.append(next_label)
        next_label += 1
        if next_label > label_info.max:
            raise OverflowError('cuGraph component labels cannot represent additional singleton IDs')
    return label_dtype, singleton_labels, True


def _allocate_singleton_component_labels(
    component_labels: Iterable[Optional[Union[int, np.integer]]],
    count: int,
    dtype: Union[np.dtype, Type[np.generic]],
) -> Tuple[np.dtype, Union[range, List[int]], bool]:
    """Choose integer labels for missing component nodes without cuGraph dependencies."""
    existing_labels = [int(label) for label in component_labels if label is not None]
    return _allocate_singleton_component_labels_after(
        max(existing_labels) if existing_labels else None,
        count,
        dtype,
        used_labels=existing_labels,
    )


def _append_missing_component_nodes(
    out: DataFrameT,
    nodes: DataFrameT,
    node_col: Optional[str],
    component_col: str,
    component_labels: Optional[Iterable[Optional[Union[int, np.integer]]]],
    series_factory: Callable[..., SeriesT],
    concat_factory: Callable[..., DataFrameT],
    component_label_max: Optional[int] = None,
) -> DataFrameT:
    """Append missing nodes with distinct labels using a pandas/cuDF-compatible table API.

    Pass `component_labels` (host sequence of existing labels) or, to keep the column on the device,
    `component_labels=None` with `component_label_max` from `_component_label_max`. Raises OverflowError
    when `component_labels` is None and the next singleton labels would exceed the int64 range; pass
    `component_labels` in that case.
    """
    if node_col is None:
        raise ValueError('node column must be provided')
    missing_nodes = nodes.loc[
        ~nodes[node_col].isin(out[node_col]), [node_col]
    ].drop_duplicates(subset=[node_col])
    if not len(missing_nodes):
        return out

    if component_labels is None:
        label_dtype, singleton_labels, cast_existing = _allocate_singleton_component_labels_after(
            component_label_max, len(missing_nodes), out[component_col].dtype
        )
    else:
        label_dtype, singleton_labels, cast_existing = _allocate_singleton_component_labels(
            component_labels, len(missing_nodes), out[component_col].dtype
        )
    if cast_existing:
        out[component_col] = out[component_col].astype(label_dtype)
    missing_nodes = missing_nodes.reset_index(drop=True)
    missing_nodes[component_col] = series_factory(singleton_labels, dtype=label_dtype)
    return concat_factory([out, missing_nodes], ignore_index=True)


def df_to_gdf(df: Any):
    import cudf
    if isinstance(df, cudf.DataFrame):
        return df
    elif isinstance(df, pd.DataFrame):
        return cudf.from_pandas(df)
    else:
        raise ValueError('Unsupported data type, expected pd.DataFrame or cudf.DataFrame, got: %s', type(df))


def _unique_ids_to_set(values: Union[SeriesT, np.ndarray]) -> Set[NodeId]:
    if is_cudf_series(values):
        return set(values.to_arrow().to_pylist())
    if isinstance(values, (pd.Series, np.ndarray)):
        return set(values.tolist())
    raise TypeError(f'Unsupported unique-ID type: {type(values)}')


def _preserves_positional_orientation(
    returned_edges: DataFrameT,
    original_edges: DataFrameT,
    source: str,
    destination: str,
) -> bool:
    if len(returned_edges) != len(original_edges):
        return False

    for column in (source, destination):
        returned_values = returned_edges[column]
        original_values = original_edges[column]
        if is_cudf_series(returned_values) != is_cudf_series(original_values):
            return False
        if not returned_values.reset_index(drop=True).equals(
            original_values.reset_index(drop=True)
        ):
            return False
    return True


def _preserve_graph_edge_orientation(
    returned_edges: DataFrameT,
    original_edges: DataFrameT,
    source: str,
    destination: str,
) -> DataFrameT:
    """Restore caller edge orientation after a cuGraph graph operation.

    cuGraph may canonicalize the endpoint order in an undirected result. The
    Graphistry contract is that graph-write output preserves each original
    ``source``/``destination`` orientation, so map returned endpoint pairs back
    to the matching caller pair.
    """
    if _preserves_positional_orientation(
        returned_edges, original_edges, source, destination
    ):
        return returned_edges

    try:
        import cudf
    except ImportError:
        cudf = None

    original = (
        df_to_gdf(original_edges)
        if cudf is not None and isinstance(returned_edges, cudf.DataFrame)
        else original_edges.copy()
    )
    original = original.drop_duplicates(subset=[source, destination])

    returned_id = '__cugraph_returned_edge_id__'
    original_id = '__cugraph_original_edge_id__'
    match_source = '__cugraph_match_source__'
    match_destination = '__cugraph_match_destination__'
    while returned_id in returned_edges.columns:
        returned_id = f'_{returned_id}'
    while original_id in original.columns or original_id == returned_id:
        original_id = f'_{original_id}'
    while (
        match_source in list(returned_edges.columns) + list(original.columns)
        or match_destination in list(returned_edges.columns) + list(original.columns)
        or match_source == match_destination
    ):
        match_source = f'_{match_source}'
        match_destination = f'_{match_destination}'

    original[original_id] = range(len(original))
    orientation = original[[original_id, source, destination]].rename(
        columns={source: match_source, destination: match_destination}
    )
    orientation[source] = original[source]
    orientation[destination] = original[destination]

    returned = returned_edges.copy()
    returned[returned_id] = range(len(returned))

    forward = returned.rename(
        columns={source: match_source, destination: match_destination}
    ).merge(
        orientation,
        on=[match_source, match_destination],
    )

    reversed_returned = returned.copy()
    reversed_returned[source] = returned[destination]
    reversed_returned[destination] = returned[source]
    reverse = reversed_returned.rename(
        columns={source: match_source, destination: match_destination}
    ).merge(
        orientation,
        on=[match_source, match_destination],
    )

    concat = (
        cudf.concat
        if cudf is not None and isinstance(returned_edges, cudf.DataFrame)
        else pd.concat
    )
    matches = concat([forward, reverse], ignore_index=True).drop_duplicates(
        subset=[returned_id], keep='first'
    )
    if matches[returned_id].nunique() != len(returned):
        raise ValueError(
            'cuGraph graph-algorithm output contains an edge absent from the original graph'
        )
    matches = matches.sort_values(returned_id).reset_index(drop=True).drop(
        columns=[returned_id, original_id, match_source, match_destination]
    )
    return matches[list(returned_edges.columns)]


def _restore_graph_edge_attrs(
    returned_edges: DataFrameT,
    original_edges: DataFrameT,
    source: str,
    destination: str,
) -> DataFrameT:
    """Attach original edge attributes to graph-algorithm output without join fanout.

    cuGraph returns one row per endpoint pair.  A duplicate original pair cannot be
    assigned deterministically, so reject it instead of silently multiplying rows.
    """
    try:
        import cudf
    except ImportError:
        cudf = None
    original_columns = list(original_edges.columns)
    attr_columns = [column for column in original_columns if column not in (source, destination)]
    if not attr_columns:
        return returned_edges

    returned_columns = list(returned_edges.columns)
    overlapping = [column for column in attr_columns if column in returned_columns]
    if overlapping:
        raise ValueError(f'Returned edge columns overlap original attributes: {overlapping}')

    existing_columns = set(returned_columns) | set(original_columns)
    if original_edges.duplicated(subset=[source, destination]).any():
        raise ValueError(
            'cuGraph graph algorithms require unique (source, destination) edge pairs; '
            'drop or aggregate parallel edges before calling this method'
        )

    returned_id = '__cugraph_returned_edge_id__'
    original_id = '__cugraph_original_edge_id__'
    forward_match = '__cugraph_forward_match__'
    while (
        returned_id in existing_columns
        or original_id in existing_columns
        or returned_id == original_id
    ):
        returned_id = f'_{returned_id}'
        original_id = f'_{original_id}'
    while forward_match in existing_columns or forward_match == returned_id:
        forward_match = f'_{forward_match}'

    returned = returned_edges.copy()
    original = (
        df_to_gdf(original_edges).copy()
        if cudf is not None and isinstance(returned_edges, cudf.DataFrame)
        else original_edges.copy()
    )
    returned[returned_id] = range(len(returned))
    original[original_id] = range(len(original))

    forward = returned[[returned_id, source, destination]].merge(
        original[[original_id, source, destination, *attr_columns]],
        how='inner',
        on=[source, destination],
    )
    forward[forward_match] = True
    reversed_original = original[[original_id, source, destination, *attr_columns]].rename(
        columns={source: destination, destination: source}
    )
    reversed_matches = returned[[returned_id, source, destination]].merge(
        reversed_original,
        how='inner',
        on=[source, destination],
    )
    reversed_matches[forward_match] = False
    concat = cudf.concat if cudf is not None and isinstance(returned_edges, cudf.DataFrame) else pd.concat
    selected = concat([forward, reversed_matches]).drop_duplicates(
        subset=[returned_id, *attr_columns], keep='first'
    )
    conflicted_ids = selected.loc[
        selected.duplicated(subset=[returned_id], keep=False), returned_id
    ].unique()
    forward_rows = returned[[returned_id, source, destination]]
    reverse_rows = forward_rows.rename(columns={source: destination, destination: source})
    counterparts = forward_rows.merge(
        reverse_rows, on=[source, destination], suffixes=('_left', '_right')
    )
    counterpart_ids = counterparts.loc[
        counterparts[f'{returned_id}_left'] != counterparts[f'{returned_id}_right'],
        f'{returned_id}_left',
    ].unique()
    conflicted_id_set = _unique_ids_to_set(conflicted_ids)
    counterpart_id_set = _unique_ids_to_set(counterpart_ids)
    if conflicted_id_set - counterpart_id_set:
        raise ValueError(
            'cuGraph undirected graph algorithms return one orientation per endpoint pair; '
            'antiparallel original edges with conflicting attributes are ambiguous; '
            'normalize attributes or use a directed graph'
        )
    selected = selected.loc[
        ~selected[returned_id].isin(conflicted_id_set)
        | selected[forward_match]
    ]
    selected = selected.sort_values(returned_id)

    restored = returned.merge(
        selected[[returned_id, *attr_columns]],
        how='left',
        on=[returned_id],
    ).sort_values(returned_id).reset_index(drop=True)
    return restored.drop(columns=[returned_id])


def _restore_graph_return_edge_attrs(
    graph: Plottable,
    original_edges: Optional[DataFrameT],
    source: Optional[str],
    destination: Optional[str],
) -> Plottable:
    """Restore caller edge bindings and attributes on a returned cuGraph graph."""
    assert source is not None and destination is not None
    if original_edges is not None:
        attr_columns = [
            column for column in original_edges.columns
            if column not in (source, destination)
        ]
        if attr_columns:
            oriented_edges = _preserve_graph_edge_orientation(
                graph._edges, original_edges, source, destination
            )
            restored = _restore_graph_edge_attrs(
                oriented_edges, original_edges, source, destination
            )
            return graph.edges(restored, source, destination)
        oriented_edges = _preserve_graph_edge_orientation(
            graph._edges, original_edges, source, destination
        )
        return graph.edges(oriented_edges, source, destination)
    return graph


def from_cugraph(self,
    G,
    node_attributes: Optional[List[str]] = None,
    edge_attributes: Optional[List[str]] = None,
    load_nodes: bool = True, load_edges: bool = True,
    merge_if_existing: bool = True
) -> Plottable:
    """
    
    Take input cugraph.Graph object and load in data and bindings (source, destination, edge_weight)

    If non-empty nodes/edges, instead of returning G's topology, use existing topology and merge in G's attributes
    
    """

    import cudf, cugraph

    g = self

    ####

    if hasattr(G, 'source_columns') and G.source_columns is not None:
        s = G.source_columns
        if isinstance(s, list):
            s = s[0]
        assert isinstance(s, str), "Found G.source_columns, and expected it to be a string or a list of one string, but was: %s" % G.souurce_columns
        if self._source is not None and self._source != s:
            warnings.warn('Switching g source column name to G source column name')
    else:
        s = self._source or SRC_CUGRAPH
    src = s

    if hasattr(G, 'destination_columns') and G.destination_columns is not None:
        d = G.destination_columns
        if isinstance(d, list):
            d = d[0]
        assert isinstance(d, str), "Found G.destination_columns, and expected it to be a string or a list of one string, but was: %s" % G.destination_columns
        if self._destination is not None and self._destination != d:
            warnings.warn('Switching g destination column name to G destination column name')
    else:
        d = self._destination or DST_CUGRAPH
    dst = d

    edges_gdf = G.view_edge_list()  # src, dst

    if g._nodes is not None and load_nodes:
        raise NotImplementedError('cuGraph does not support nodes tables; set g.nodes(None) or from_cugraph(load_nodes=False)')

    if src != 'src':
        edges_gdf = edges_gdf.rename(columns={'src': src})
    if dst != 'dst':
        edges_gdf = edges_gdf.rename(columns={'dst': dst})

    if g._edges is not None and g._source is not None and g._destination is not None and merge_if_existing:

        g_indexed_df = g._edges
        if isinstance(g._edges, pd.DataFrame):
            g_indexed_df = cudf.from_pandas(g._edges)

        elif not isinstance(g._edges, cudf.DataFrame):
            was_dask = False
            try:
                import dask_cudf
                if isinstance(g._edges, dask_cudf.DataFrame):
                    was_dask = True
                    g_indexed_df = g._edges.compute()
            except ImportError:
                1

            if not was_dask:
                raise ValueError('Unsupported edge data type, expected pd/cudf.DataFrame, got: %s', type(g._edges))

        #TODO handle case where where 3 attrs and third is _edge        
        if len(g_indexed_df.columns) == 2 and (len(g_indexed_df) == len(edges_gdf)):
            #opt: skip merge: no old columns
            1
        elif ((len(edges_gdf.columns) == 2) or len(edges_gdf.columns) == 0) and (len(g._edges) == len(edges_gdf)):
            #opt: skip merge: no new columns
            edges_gdf = df_to_gdf(g._edges)
        else:
            if len(g_indexed_df) != len(edges_gdf):
                logger.warning('edge tables do not match in length; switch merge_if_existing to False or load_edges to False or add missing edges')
            g_edges_trimmed = df_to_gdf(g_indexed_df)[[x for x in g_indexed_df if x not in edges_gdf or x in [src, dst]]]
            if g._source != 'src':
                edges_gdf = edges_gdf.rename(columns={'src': src})
            if g._destination != 'dst':
                edges_gdf = edges_gdf.rename(columns={'dst': dst})
            edges_gdf = edges_gdf.merge(g_edges_trimmed, how='left', on=[src, dst])

    g = g.edges(edges_gdf, src, dst)

    return g

def _is_cudf_or_pandas_frame(frame: DataFrameT) -> bool:
    """True for the frame types the numeric BFS self-loop builder can handle (pandas or cuDF)."""
    if isinstance(frame, pd.DataFrame):
        return True
    try:
        import cudf
        return isinstance(frame, cudf.DataFrame)
    except Exception:  # a broken, mismatched or empty cuDF install holds no cuDF frames and must not raise here
        return False


def _type_holds(column: SeriesT, value: int) -> bool:
    """Whether ``value`` fits the column's integer type. Extension types refuse a misfit themselves."""
    dtype = column.dtype
    if not isinstance(dtype, np.dtype):
        dtype = dtype.numpy_dtype
    limits = np.iinfo(dtype)
    return bool(limits.min <= value <= limits.max)


def _one_value(column: SeriesT, value: int) -> "Union[np.ndarray, ExtensionArray]":
    """``value`` as the column's type, so nothing widens; only a signed id type too narrow for it is left to widen."""
    dtype = column.dtype
    if dtype.kind in "iu" and not _type_holds(column, value):
        return np.array([value])
    if isinstance(dtype, np.dtype):
        return np.array([value], dtype=dtype)
    return pd.array([value], dtype=dtype)


def _a_row_can_hold(column: SeriesT, value: int) -> bool:
    """Whether a row with ``value`` can join the column with every id intact: it fits, or a signed type widens."""
    signed = np.iinfo(np.int64)
    return _type_holds(column, value) or (column.dtype.kind == "i" and bool(signed.min <= value <= signed.max))


def _bfs_seed_values(params: CuGraphParams) -> List[CuGraphParam]:
    for key in ("start", "i_start"):
        value = params.get(key)
        if value is None:
            continue
        return [value]
    return []


def _any_equals(series: SeriesT, value: int) -> bool:
    dtype = series.dtype
    if not (isinstance(dtype, np.dtype) and dtype.kind in "iu"):
        return bool((series == value).any())
    # compared as the column's type: cuDF overflows on a Python int past int64
    return _type_holds(series, value) and bool((series == dtype.type(value)).any())


def _bfs_seed_adjustment(self: Plottable, params: CuGraphParams) -> Tuple[str, Optional[int]]:
    """Classify a scalar BFS start vertex for cuGraph's non-renumbered ``_ensure_args`` rule.

    cuGraph 25.02 ``cugraph/traversal/bfs.py::_ensure_args`` (lines 50-51, 69-83) requires the start vertex
    to appear in BOTH the edgelist source and destination columns when the Graph is not renumbered, and
    single-column int32/int64 ids are never renumbered (``number_map.renumber_and_segment``). A valid seed
    that is a source only or an isolated node-table node is therefore refused with
    ``ValueError("A provided vertex was not valid")`` and the product would pay the numeric-to-string retry.
    cuGraph 26.x accepts a source-only start vertex natively but still refuses an isolated or absent seed
    (message: ``("one or more vertices are invalid. Call the method has_vertex ", "to identify the invalid
    vertices")``); the classification below is the same for both versions.
    Returns:
      ("ok", None)        seed appears in both edgelist columns; not one integer seed; a non-integer id graph; or
                          edge id types no added row could hold the seed in (all unchanged behaviour);
      ("loop", seed)      valid vertex missing from an edge column: add a (seed, seed) self-loop;
      ("invalid", None)   not a vertex of the graph: in neither edge column nor the node table.
    """
    seeds = _bfs_seed_values(params)
    if len(seeds) != 1:
        return ("ok", None)
    if self._edges is None or self._source is None or self._destination is None:
        return ("ok", None)
    # only an integer compares with integer ids as it is: text, float and boolean starts stay with cuGraph
    if isinstance(seeds[0], bool) or not isinstance(seeds[0], (int, np.integer)):
        return ("ok", None)
    seed = int(seeds[0])
    if is_dask_cudf_df(self._edges) or not _is_cudf_or_pandas_frame(self._edges):
        return ("ok", None)
    if not (
        pd.api.types.is_integer_dtype(self._edges[self._source].dtype)
        and pd.api.types.is_integer_dtype(self._edges[self._destination].dtype)
    ):
        return ("ok", None)
    in_src = _any_equals(self._edges[self._source], seed)
    in_dst = _any_equals(self._edges[self._destination], seed)
    if in_src and in_dst:
        return ("ok", None)
    # a node table may list only some of the endpoints, so it is asked only about a seed that is on no edge
    if not (in_src or in_dst) and not (
        self._nodes is not None and self._node is not None and self._node in list(self._nodes.columns)
        and _any_equals(self._nodes[self._node], seed)
    ):
        return ("invalid", None)
    if not all(_a_row_can_hold(self._edges[c], seed) for c in (self._source, self._destination)):
        return ("ok", None)
    return ("loop", seed)


def _retry_bfs_with_numeric_seed(
    self: Plottable,
    cugraph: ModuleType,
    alg: str,
    params: CuGraphParams,
    kind: CuGraphKind,
    directed: bool,
    exc: ValueError,
) -> DataFrameT:
    """Handle a scalar integer-id BFS seed after cuGraph refused the start vertex, without string coercion.

    The gate is the exception itself: a ValueError raised by the bfs call (marked as
    CuGraphNumericRetryError inside compute_cugraph) plus a scalar seed on an integer-id graph. No message text is matched
    (cuGraph 25.02 and 26.x phrase the refusal differently), and the classification runs only on the failure
    path, so it costs nothing when the BFS succeeds. A valid source-only or isolated node-table seed gets one
    (seed, seed) self-loop and the BFS is retried on the numeric graph; for a seed that is not a vertex of the
    graph cuGraph's own exception object is re-raised, which skips the string retry; anything else re-raises what
    was caught, so the existing handling (string retry) applies. Call it outside the ``except`` block.
    """
    state, seed = _bfs_seed_adjustment(self, params)
    if state not in ('ok', 'invalid'):
        del exc
        graph = _to_cugraph_build(self, kind=kind, directed=directed, extra_self_loop=seed)
        return _call_cugraph(_cugraph_entrypoint(cugraph, alg), graph, **params)
    failed = exc
    if state == 'invalid' and isinstance(exc, CuGraphNumericRetryError):
        failed = _original_cugraph_error(exc)
    del exc
    try:
        raise failed
    finally:
        del failed


def to_cugraph(self: Plottable, 
    directed: bool = True,
    include_nodes: bool = True,
    node_attributes: Optional[List[str]] = None,
    edge_attributes: Optional[List[str]] = None,
    kind : CuGraphKind = 'Graph'
) -> "cugraph.Graph":
    """Convert current graph to a cugraph.Graph object

    To assign an edge weight, use `g.bind(edge_weight='some_col').to_cugraph()`

    Load from pandas, cudf, or dask_cudf DataFrames
    """
    return _to_cugraph_build(
        self, directed=directed, include_nodes=include_nodes, node_attributes=node_attributes,
        edge_attributes=edge_attributes, kind=kind,
    )


def _to_cugraph_build(self: Plottable, 
    directed: bool = True,
    include_nodes: bool = True,
    node_attributes: Optional[List[str]] = None,
    edge_attributes: Optional[List[str]] = None,
    kind : CuGraphKind = 'Graph',
    extra_self_loop: Optional[int] = None
) -> "cugraph.Graph":
    """Internal to_cugraph: optionally add one (seed, seed) edge so cuGraph's BFS start check accepts the seed."""

    import cudf, cugraph
    if kind == 'Graph':
        CG = cugraph.Graph
    elif kind == 'MultiGraph':
        CG = cugraph.MultiGraph
    elif kind == 'BiPartiteGraph':
        CG = cugraph.BiPartiteGraph

    G = _call_cugraph(CG, directed=directed)
    
    opts = {
        'source': self._source,
        'destination': self._destination,
    }
    if self._edge_weight is not None:
        opts['edge_attr'] = self._edge_weight

    logger.debug('opts: %s', opts)

    #cugraph seems to get confused when extra cols
    edges_df = self._edges[list(opts.values())]
    if edges_df is None:
        raise ValueError('No edges loaded')
    if extra_self_loop is not None:
        # Seed missing from the destination column: one (seed, seed) self-loop passes cuGraph's check, no BFS change
        source = self._source
        destination = self._destination
        if source is None or destination is None:
            raise ValueError('Missing source/destination bindings')
        values: Dict[str, int] = {source: extra_self_loop, destination: extra_self_loop}
        if self._edge_weight is not None:
            values[self._edge_weight] = 0
        # each value is typed first: an untyped row widens columns, and cuDF cannot build one from an int past int64
        row = {column: _one_value(edges_df[column], value) for column, value in values.items()}
        if isinstance(edges_df, cudf.DataFrame):
            edges_df = cudf.concat([edges_df, cudf.DataFrame(row)], ignore_index=True)
        elif isinstance(edges_df, pd.DataFrame):
            edges_df = pd.concat([edges_df, pd.DataFrame(row)], ignore_index=True)
    if isinstance(edges_df, cudf.DataFrame):
        _call_cugraph(G.from_cudf_edgelist, edges_df, **opts)
    elif isinstance(edges_df, pd.DataFrame):
        _call_cugraph(G.from_pandas_edgelist, edges_df, **opts)
    else:
        was_dask = False
        try:
            import dask_cudf
            if isinstance(edges_df, dask_cudf.DataFrame):
                was_dask = True
                _call_cugraph(G.from_dask_cudf_edgelist, edges_df, **opts)
        except ImportError:
            1
        if not was_dask:
            raise ValueError('Unsupported edge data type, expected pd/cudf.DataFrame, got: %s', type(edges_df))

    if self._node is not None and self._nodes is not None:
        nodes_gdf = self._nodes if isinstance(self._nodes, cudf.DataFrame) else cudf.from_pandas(self._nodes)
        _call_cugraph(G.add_nodes_from, nodes_gdf[self._node])

    return G


def to_cugraph_simple_graph(
    self: Plottable,
    directed: bool = True,
    kind: CuGraphKind = 'Graph',
    multiplicity: str = 'weight',
    self_loops: str = 'preserve',
    check_inputs: bool = True,
    include_nodes: bool = True,
) -> 'cugraph.Graph':
    """Build a simple graph with edge multiplicities; keep Dask edge ingestion distributed."""
    import cudf
    import cugraph

    if kind != 'Graph':
        raise ValueError('Simple graph conversion requires kind="Graph"')
    if check_inputs and multiplicity not in ('weight', 'drop'):
        raise ValueError('multiplicity must be "weight" or "drop"')
    if check_inputs and self_loops not in ('preserve', 'single', 'drop'):
        raise ValueError('self_loops must be "preserve", "single", or "drop"')

    source, destination = self._source, self._destination
    edge_columns = self._edges[[source, destination]]
    is_dask = is_dask_cudf_df(edge_columns)
    edges = edge_columns if is_dask else df_to_gdf(edge_columns)
    if not directed:
        low, high = '__graphistry_simple_low__', '__graphistry_simple_high__'
        while low in edges.columns or high in edges.columns:
            low += '_'
            high += '_'
        edges = edges.assign(**{
            low: edges[source].where(edges[source] <= edges[destination], edges[destination]),
            high: edges[destination].where(edges[source] <= edges[destination], edges[source]),
        })[[low, high]].rename(columns={low: source, high: destination})
    if self_loops == 'drop':
        edges = edges[edges[source] != edges[destination]]

    if multiplicity == 'weight':
        weight = '__graphistry_simple_multiplicity__'
        while weight in edges.columns:
            weight += '_'
        pairs = edges.groupby([source, destination]).size().rename(weight).reset_index()
    else:
        pairs = edges.drop_duplicates(subset=[source, destination])
        weight = None
    if weight is not None and self_loops == 'single':
        pairs = pairs.assign(**{
            weight: pairs[weight].where(pairs[source] != pairs[destination], 1),
        })

    G = cugraph.Graph(directed=directed)
    add_edgelist = G.from_dask_cudf_edgelist if is_dask else G.from_cudf_edgelist
    if is_dask and include_nodes and self._node is not None and self._nodes is not None:
        # Dask Graphs represent isolates as zero-weight loops; add_nodes_from is unavailable.
        if weight is None:
            raise ValueError(
                "distributed cuGraph isolated nodes require multiplicity='weight'"
            )
        import dask.dataframe as dd
        import dask_cudf

        nodes = self._nodes[[self._node]]
        if is_dask_cudf_df(nodes):
            nodes = nodes.compute()
        elif isinstance(nodes, pd.DataFrame):
            nodes = cudf.from_pandas(nodes)
        endpoints = dd.concat(
            [edges[source], edges[destination]], interleave_partitions=True
        ).drop_duplicates().compute()
        isolated = nodes[~nodes[self._node].isin(endpoints)]
        if len(isolated):
            isolated_edges = cudf.DataFrame({
                source: isolated[self._node],
                destination: isolated[self._node],
                weight: 0,
            })
            pairs = dd.concat(
                [pairs, dask_cudf.from_cudf(isolated_edges, npartitions=1)],
                interleave_partitions=True,
            )
    elif not is_dask and include_nodes and self._node is not None and self._nodes is not None and weight is not None:
        nodes = self._nodes
        if is_dask_cudf_df(nodes):
            nodes = nodes.compute()
        if isinstance(nodes, pd.DataFrame):
            nodes = cudf.from_pandas(nodes)
        endpoints = cudf.concat(
            [pairs[source], pairs[destination]], ignore_index=True
        ).drop_duplicates()
        isolated = nodes[~nodes[self._node].isin(endpoints)]
        if len(isolated):
            isolated_edges = cudf.DataFrame({
                source: isolated[self._node],
                destination: isolated[self._node],
                weight: 0,
            })
            pairs = cudf.concat([pairs, isolated_edges], ignore_index=True)
    add_edgelist(
        pairs,
        source=source,
        destination=destination,
        store_transposed=True,
        **({'edge_attr': weight} if weight is not None else {}),
    )
    if not is_dask and include_nodes and self._node is not None and self._nodes is not None:
        if weight is None:
            nodes = self._nodes
            if is_dask_cudf_df(nodes):
                nodes = nodes.compute()
            if isinstance(nodes, pd.DataFrame):
                nodes = cudf.from_pandas(nodes)
            G.add_nodes_from(nodes[self._node])
    return G


def to_cugraph_arc_graph(
    self: Plottable,
    directed: bool = True,
    kind: CuGraphKind = 'Graph',
) -> 'cugraph.Graph':
    """Build transposed weighted arcs with duplicate counts folded."""
    import cudf
    import cugraph

    source, destination = self._source, self._destination
    if source is None or destination is None:
        raise ValueError('Arc graph construction requires source and destination columns')
    weight = self._edge_weight
    # Weighted PageRank must build the transpose itself to preserve bound weights.
    store_transposed = weight is None
    edge_columns = [source, destination] + ([weight] if weight is not None else [])
    edge_rows = self._edges[edge_columns]
    is_dask = is_dask_cudf_df(edge_rows)
    edges = edge_rows if is_dask else df_to_gdf(edge_rows)
    if weight is None:
        weight = '__graphistry_arc_weight__'
        while weight in edges.columns:
            weight += '_'
        edges = edges.assign(**{weight: 1})
    if not directed:
        # Mirror each undirected edge into both directed arcs, including loops.
        reverse = edges.assign(**{
            source: edges[destination],
            destination: edges[source],
        })
        if is_dask:
            import dask.dataframe as dd

            edges = dd.concat([edges, reverse], interleave_partitions=True)
        else:
            edges = cudf.concat([edges, reverse], ignore_index=True)
    edges = edges.groupby([source, destination])[weight].sum().reset_index()

    if self._node is not None and self._nodes is not None:
        nodes = self._nodes[[self._node]]
        if is_dask_cudf_df(nodes):
            nodes = nodes.compute()
        elif isinstance(nodes, pd.DataFrame):
            nodes = cudf.from_pandas(nodes)

        if is_dask:
            import dask.dataframe as dd
            import dask_cudf

            endpoints = dd.concat(
                [edges[source], edges[destination]], interleave_partitions=True
            ).drop_duplicates().compute()
        else:
            endpoints = cudf.concat(
                [edges[source], edges[destination]], ignore_index=True
            ).drop_duplicates()
        isolated = nodes[~nodes[self._node].isin(endpoints)]
        if len(isolated):
            isolated_edges = cudf.DataFrame({
                source: isolated[self._node],
                destination: isolated[self._node],
                weight: 0,
            })
            if is_dask:
                import dask.dataframe as dd
                import dask_cudf

                edges = dd.concat(
                    [edges, dask_cudf.from_cudf(isolated_edges, npartitions=1)],
                    interleave_partitions=True,
                )
            else:
                edges = cudf.concat([edges, isolated_edges], ignore_index=True)

    if kind not in ('Graph', 'MultiGraph'):
        raise ValueError('Arc graph construction requires kind="Graph" or "MultiGraph"')
    G = _call_cugraph(cugraph.Graph, directed=True)
    if is_dask:
        _call_cugraph(
            G.from_dask_cudf_edgelist,
            edges, source=source, destination=destination,
            edge_attr=weight, store_transposed=store_transposed,
        )
    else:
        _call_cugraph(
            G.from_cudf_edgelist,
            edges, source=source, destination=destination,
            edge_attr=weight, store_transposed=store_transposed,
        )
    return G


#'vertex' +
node_compute_algs_to_attr : Dict[str, Union[str, List[str]]] = {
    'betweenness_centrality': 'betweenness_centrality',
    #'degree_centrality': 'degree_centrality',
    'katz_centrality': 'katz_centrality',
    'ecg': 'partition',
    'leiden': 'partition',
    'louvain': 'partition',
    'spectralBalancedCutClustering': 'cluster',
    'spectralModularityMaximizationClustering': 'cluster',
    'connected_components': 'labels',
    'strongly_connected_components': 'labels',
    'core_number': 'core_number',
    #'k_core': 'values',
    'hits': ['hubs', 'authorities'],
    'pagerank': 'pagerank',
    #random_walks
    'bfs': ['distance', 'predecessor'],
    'bfs_edges': ['distance', 'predecessor'],
    'sssp': ['distance', 'predecessor'],
    'shortest_path': ['distance', 'predecessor'],
    'shortest_path_length': 'distance',
}

#'src'/'dst' or 'source'/'destination' +
edge_compute_algs_to_attr: Dict[str, str] = {
    'batched_ego_graphs': 'unknown',
    'edge_betweenness_centrality': 'betweenness_centrality',
    'jaccard': 'jaccard_coeff',
    'jaccard_w': 'jaccard_coeff',
    'overlap': 'overlap_coeff',
    'overlap_coefficient': 'overlap_coefficient',
    'overlap_w': 'overlap_coeff',
    'sorensen': 'sorensen_coeff',
    'sorensen_coefficient': 'sorensen_coeff',
    'sorensen_w': 'sorensen_coeff',

}

# Weighted variants removed in cugraph 24.04; remap to base algorithm with use_weight=True
_W_FALLBACKS = {'jaccard_w': 'jaccard', 'overlap_w': 'overlap', 'sorensen_w': 'sorensen'}

graph_compute_algs = [
    'ego_graph',
    #'k_truss',  # not implemented in CUDA 11.4 for 22.04
    'k_core',
    #'ktruss_subgraph',  # not implemented in CUDA 11.4 for 22.04
    #'subgraph',  # unclear why not working
    'minimum_spanning_tree'
]

compute_algs: List[str] = list(node_compute_algs_to_attr.keys()) + list(edge_compute_algs_to_attr.keys()) + graph_compute_algs

def _solve_or_retry_bfs_seed(
    self: Plottable,
    cugraph: ModuleType,
    alg: str,
    G: "cugraph.Graph",
    params: CuGraphParams,
    kind: CuGraphKind,
    directed: bool,
    caller_supplied_G: bool,
) -> DataFrameT:
    """The node algorithm's result; a BFS start cuGraph refused on our own graph is retried on numeric ids."""
    try:
        return _call_cugraph(_cugraph_entrypoint(cugraph, alg), G, **params)
    except ValueError as exc:
        if alg != 'bfs' or caller_supplied_G:
            raise
        refused = exc
    # outside the except block, so that an error of the retry does not chain onto the refusal
    try:
        return _retry_bfs_with_numeric_seed(self, cugraph, alg, params, kind, directed, refused)
    finally:
        del refused


def compute_cugraph_core(
    self: Plottable,
    alg: str, out_col: Optional[str] = None, params: dict = {},
    kind : CuGraphKind = 'Graph', directed = True,
    G: Optional[Any] = None
) -> Plottable:
    """Run cugraph algorithm on graph. For algorithm parameters, see cuGraph docs.

    :param alg: algorithm name
    :type alg: str

    :param out_col: node table output column name, defaults to alg param
    :type out_col: Optional[str]

    :param params: algorithm parameters passed to cuGraph as kwargs
    :type params: dict

    :param kind: kind of cugraph to use
    :type kind: CuGraphKind

    :param directed: whether graph is directed
    :type directed: bool

    :param G: cugraph graph to use; if None, use self
    :type G: Optional[cugraph.Graph]

    :return: Plottable
    :rtype: Plottable

    **Example: Pass params to cugraph**
        ::

            edges = pd.DataFrame({'s': ['a','b','c','d'], 'd': ['c','c','e','e']})
            g = graphistry.edges(edges, 's', 'd')
            g2 = g.compute_cugraph('betweenness_centrality', params={'k': 2})
            assert 'betweenness_centrality' in g2._nodes.columns

    **Example: Pagerank**
        ::

            edges = pd.DataFrame({'s': ['a','b','c','d'], 'd': ['c','c','e','e']})
            g = graphistry.edges(edges, 's', 'd')
            g2 = g.compute_cugraph('pagerank')
            assert 'pagerank' in g2._nodes.columns

    **Example: Personalized Pagerank**
        ::
            edges = pd.DataFrame({'s': ['a','b','c','d'], 'd': ['c','c','e','e']})
            g = graphistry.edges(edges, 's', 'd')
            g2 = g.compute_cugraph('pagerank', params={'personalization': cudf.DataFrame({'vertex': ['a'], 'values': [1]})})
            assert 'pagerank' in g2._nodes.columns

    **Example: Katz centrality with rename**
        ::

            edges = pd.DataFrame({'s': ['a','b','c','d'], 'd': ['c','c','e','e']})
            g = graphistry.edges(edges, 's', 'd')
            g2 = g.compute_cugraph('katz_centrality', out_col='katz_centrality_renamed')
            assert 'katz_centrality_renamed' in g2._nodes.columns

    """

    import cugraph

    if alg in _W_FALLBACKS and not hasattr(cugraph, alg):
        logger.debug('Falling back from removed %s to %s with use_weight=True', alg, _W_FALLBACKS[alg])
        alg = _W_FALLBACKS[alg]
        params = {**params, 'use_weight': params.get('use_weight', True)}
        params.pop('weights', None)

    params = dict(params)

    caller_supplied_G = G is not None
    if G is None:
        if (
            alg in _TRANSPOSED_ARC_ALGS
            and kind != 'BiPartiteGraph'
        ):
            G = to_cugraph_arc_graph(self, directed=directed, kind=kind)
        else:
            G = to_cugraph(self, kind=kind, directed=directed)

    if alg in node_compute_algs_to_attr:
        if G.is_multi_gpu():
            distributed = _find_cugraph_entrypoint(cugraph, f'dask.{alg}')
            if distributed is None:
                raise NotImplementedError(
                    f"distributed cuGraph does not support {alg} through this plugin"
                )
            out = _call_cugraph(distributed, G, **params)
        else:
            out = _solve_or_retry_bfs_seed(self, cugraph, alg, G, params, kind, directed, caller_supplied_G)
        if isinstance(out, tuple):
            out = out[0]
        if G.is_multi_gpu():
            out = out.compute()
        if G.is_multi_gpu() and self._nodes is None:
            import cudf

            node_id = self._node or 'id'
            g = self.nodes(cudf.DataFrame({node_id: out['vertex']}), node_id)
        else:
            g = self.materialize_nodes(engine=EngineAbstract.CUDF)
        if g._node != 'vertex':
            out = out.rename(columns={'vertex': g._node})
        expected_cols = node_compute_algs_to_attr[alg]
        if not isinstance(expected_cols, list):
            expected_cols = [expected_cols]
        if out_col is None:
            out_col = alg
        out = out.rename(columns={expected_cols[0]: out_col})            
        if alg in ('connected_components', 'strongly_connected_components'):
            import cudf
            component_col = out_col
            component_label_max = _component_label_max(out[component_col])
            try:
                out = _append_missing_component_nodes(
                    out, g._nodes, g._node, component_col, None,
                    cudf.Series, cudf.concat, component_label_max=component_label_max,
                )
            except OverflowError:
                component_labels = out[component_col].to_pandas().dropna().tolist()
                out = _append_missing_component_nodes(
                    out, g._nodes, g._node, component_col, component_labels,
                    cudf.Series, cudf.concat,
                )
        node_col = g._node
        nodes_base = g._nodes[[x for x in g._nodes.columns if x not in out.columns or x == node_col]]
        nodes_gdf = None
        if (
            node_col is not None
            and is_cudf_series(nodes_base[node_col])
            and len(out) == len(nodes_base)
            and ordered_vertex_ids(nodes_base[node_col])
        ):
            if ordered_vertex_ids(out[node_col]):
                nodes_gdf = attach_ordered_node_columns(nodes_base, out, node_col)
            else:
                ordered = device_ordered_output(out, node_col)
                if ordered is not None:
                    nodes_gdf = attach_ordered_node_columns(nodes_base, ordered, node_col)
        if nodes_gdf is None:
            nodes_gdf = nodes_base.merge(out, how='left', on=node_col)
        return g.nodes(nodes_gdf)
    elif alg in edge_compute_algs_to_attr:
        out = _call_cugraph(_cugraph_entrypoint(cugraph, alg), G, **params)
        if isinstance(out, tuple):
            out = out[0]
        if 'source' in out.columns:
            out = out.rename(columns={'source': 'src', 'destination': 'dst'})
        g = self
        if g._source != 'src':
            out = out.rename(columns={'src': g._source})
        if g._destination != 'dst':
            out = out.rename(columns={'dst': g._destination})
        expected_cols = edge_compute_algs_to_attr[alg]
        if not isinstance(expected_cols, list):
            expected_cols = [expected_cols]
        if out_col is not None:
            if len(expected_cols) > 1:
                raise ValueError('Multiple columns returned, but out_col (singleton) was specified')
            out = out.rename(columns={expected_cols[0]: out_col})
        edges_gdf = (g
            ._edges[[x for x in g._edges if x not in out.columns or x in [g._source, g._destination]]]
            .merge(out, how='left', on=[g._source, g._destination])
        )
        return g.edges(edges_gdf)
    elif alg in graph_compute_algs:
        out = _call_cugraph(_cugraph_entrypoint(cugraph, alg), G, **params)
        if isinstance(out, tuple):
            out = out[0]
        if out_col is not None:
            raise ValueError('Graph returned, but out_col was specified')
        if out.source_columns == 'src' and out.destination_columns == 'dst':
            out.source_columns = self._source
            out.destination_columns = self._destination
        res = from_cugraph(self, out, load_nodes=False, merge_if_existing=False)
        return _restore_graph_return_edge_attrs(res, self._edges, self._source, self._destination)

    raise ValueError('Unsupported algorithm: %s', alg)


class CuGraphNumericRetryError(ValueError):
    """A ValueError raised inside a cuGraph call (graph build or algorithm).

    Only this error is eligible for the numeric-id string-coercion retry; ValueErrors raised by our own
    post-processing (write-back, merge, conversions, dense-id checks, isolate completion) are plain
    ValueError and propagate unchanged.
    """


# set only while compute_cugraph or layout_cugraph runs: the callers that can retry and that unwrap the marker
_RETRY_SCOPE: ContextVar[bool] = ContextVar('graphistry_cugraph_retry_scope', default=False)


@contextmanager
def _numeric_retry_scope() -> Iterator[None]:
    token = _RETRY_SCOPE.set(True)
    try:
        yield
    finally:
        _RETRY_SCOPE.reset(token)


def _call_cugraph(fn: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
    """Run a cuGraph call. Inside a retrying caller, mark its ValueError as raised by cuGraph itself.

    Anywhere else (``to_cugraph``, the other builders, the ``*_core`` functions) the library's error passes as it is.
    """
    try:
        return fn(*args, **kwargs)
    except ValueError as exc:
        if not _RETRY_SCOPE.get():
            raise
        raise CuGraphNumericRetryError(str(exc)) from exc


def _find_cugraph_entrypoint(module: ModuleType, path: str) -> Optional[CuGraphCall]:
    """The function at ``path`` below the cuGraph module (``pagerank``, ``dask.pagerank``), or None."""
    found: Union[ModuleType, CuGraphCall, None] = module
    for name in path.split('.'):
        found = getattr(found, name, None)  # hygiene-ok: dynamic-attr -- cuGraph functions are selected by registry name
    return found if callable(found) else None


def _cugraph_entrypoint(module: ModuleType, name: str) -> CuGraphCall:
    """The cuGraph function registered as ``name``; raises AttributeError, like a plain lookup, when absent."""
    entrypoint = _find_cugraph_entrypoint(module, name)
    if entrypoint is None:
        raise AttributeError(f"module 'cugraph' has no attribute {name!r}")
    return entrypoint


def _original_cugraph_error(exc: CuGraphNumericRetryError) -> ValueError:
    """The ValueError the cuGraph call itself raised (the chained cause), re-raised at the public boundary."""
    cause = exc.__cause__
    return cause if isinstance(cause, ValueError) else exc


def _is_retryable_cugraph_call(self: Plottable) -> bool:
    """
    Whether can retry with Plottable cudf numeric graph indexes coerced to strings
    """
    if self._edges is None:
        return False
    try:
        import cudf
        from cudf.api.types import is_numeric_dtype
        return (
            isinstance(self._edges, cudf.DataFrame)
            and (self._source is not None)
            and (self._source in self._edges.columns)
            and is_numeric_dtype(self._edges[self._source])
        )
    except Exception:  # a missing, broken or mismatched cuDF holds no cuDF frames and must not raise from this check
        return False


def _edge_id_dtype(self: Plottable) -> Optional[np.dtype]:
    """The dtype that holds the ids of both edge endpoint columns, or None when text node ids cannot be cast to one."""
    source, destination = self._source, self._destination
    if self._edges is None or source is None or destination is None or destination not in self._edges.columns:
        return None
    dtypes = [self._edges[source].dtype, self._edges[destination].dtype]
    if any(pd.api.types.is_bool_dtype(d) or not pd.api.types.is_numeric_dtype(d) for d in dtypes):
        return None
    common = np.result_type(*dtypes)
    if common.kind == 'f' and all(d.kind != 'f' for d in dtypes):
        return None  # uint64 with int64 meets only in float64, which cannot tell large ids apart
    return common

def _node_ids_are_text_over_numeric_edges(self: Plottable) -> bool:
    """Numeric edge endpoints against a text node id column, so results cannot be merged onto the nodes as they are.

    Reads dtypes only; no column is scanned.
    """
    # the node table is looked at first: nothing needs cuDF unless there are text node ids
    if self._nodes is None or self._node is None or self._node not in self._nodes.columns:
        return False
    ids = self._nodes[self._node]
    kept = ids.dtype.categories.dtype if ids.dtype.name == 'category' else ids.dtype
    if not pd.api.types.is_string_dtype(kept):  # object or a pandas string dtype
        return False
    return _is_retryable_cugraph_call(self) and _edge_id_dtype(self) is not None


# what a text node id may look like: a whole number, or a decimal spelling of one ("10.0", "1e1")
_NUMBER_TEXT = r'^[+-]?(([0-9]+(\.[0-9]*)?)|(\.[0-9]+))([eE][+-]?[0-9]+)?$'
_INTEGER_TEXT = r'^[+-]?[0-9]+$'


def _text_ids_as_numbers(ids: SeriesT, dtype: np.dtype, column: str) -> SeriesT:
    """Text node ids as ``dtype`` values, matched to the edge ids by number; a null stays null.

    Raises for a value that cannot be such an id, before anything is solved. Text-to-integer casts do not check
    for overflow on the GPU, so the range is checked on the digits.
    """
    present = ids.notna()
    text = ids.astype(str).where(present, '0')

    def require(ok: SeriesT) -> None:
        if not ok.all():
            raise ValueError(
                f"node id column {column!r} holds {text[~ok].iloc[0]!r}, which is not an id of the edge id type "
                f"{dtype}; the edge endpoints are numbers, so give the nodes matching numeric ids")

    require(text.str.match(_NUMBER_TEXT) & ~text.str.contains('\n', regex=False))  # '$' also matches before one
    if pd.api.types.is_float_dtype(dtype):
        numbers = text.astype(dtype)
        require(~numbers.isin([np.inf, -np.inf]))  # text too large for the type turns into infinity
    else:
        written = text
        integral = written.str.match(_INTEGER_TEXT)
        if not integral.all():
            decimals = written.where(~integral, '0').astype('float64')
            require((decimals % 1 == 0) & (decimals.abs() < 2 ** 53))  # from 2**53 a float64 no longer tells ids apart
            written = written.where(integral, decimals.astype('int64').astype(str))
        negative = written.str.startswith('-')
        digits = written.str.lstrip('+-').str.lstrip('0')
        digits = digits.where(digits != '', '0')
        limits = np.iinfo(dtype)
        size = digits.str.len()
        lowest, highest = str(-int(limits.min)), str(int(limits.max))
        below = (size < len(lowest)) | ((size == len(lowest)) & (digits <= lowest))
        above = (size < len(highest)) | ((size == len(highest)) & (digits <= highest))
        require(below.where(negative, above))
        numbers = digits.where(~negative | (digits == '0'), '-' + digits).astype(dtype)
    if present.all():
        return numbers
    if isinstance(numbers, pd.Series) and numbers.dtype.kind in 'iu':
        # pandas would turn int64 with a null into float64, which merges neighbouring ids above 2**53
        nullable = numbers.dtype.name.replace('uint', 'UInt') if numbers.dtype.kind == 'u' else numbers.dtype.name.replace('int', 'Int')
        return numbers.astype(nullable).where(present, pd.NA)
    return numbers.where(present, None)


def _with_node_ids_as_edge_ids(self: Plottable) -> Plottable:
    """``self`` with its text node ids cast to the edge id dtype; edges are left as they are."""
    node, dtype = self._node, _edge_id_dtype(self)
    assert self._nodes is not None and node is not None and dtype is not None
    ids = _text_ids_as_numbers(self._nodes[node], dtype, node)
    return self.nodes(self._nodes.assign(**{node: ids}))


def _coerce_and_retry_cugraph(
    self: Plottable, core_fn: Callable[Concatenate[Plottable, P], Plottable], *args: P.args, **kwargs: P.kwargs
) -> Plottable:
    """Run the core function on edge and node ids cast to text, then restore the edge id dtype."""
    assert _is_retryable_cugraph_call(self), "Check _is_retryable_cugraph_call before calling this function"
    assert self._source is not None
    assert self._destination is not None

    edge_string_columns: Dict[str, Any] = {
        self._source: self._edges[self._source].astype(str),
        self._destination: self._edges[self._destination].astype(str),
    }
    g2 = self.edges(self._edges.assign(**edge_string_columns))
    if g2._nodes is not None and g2._node is not None and g2._node in g2._nodes.columns:
        assert g2._node is not None
        node_string_columns: Dict[str, Any] = {
            g2._node: g2._nodes[g2._node].astype(str)
        }
        g2 = g2.nodes(g2._nodes.assign(**node_string_columns))
    # each edge column returns to its own type; node ids to the one that holds both, as one type's cast would wrap on cuDF
    source_dtype, destination_dtype = self._edges[self._source].dtype, self._edges[self._destination].dtype
    common = _edge_id_dtype(self)
    node_dtype = source_dtype if common is None else common
    g_computed = core_fn(g2, *args, **kwargs)
    # revert to original dtype; built on the computed graph, which carries the bindings a layout added
    source, destination = g_computed._source, g_computed._destination
    assert source is not None and destination is not None
    g_out = g_computed.edges(g_computed._edges.assign(
        **{source: g_computed._edges[source].astype(source_dtype),
           destination: g_computed._edges[destination].astype(destination_dtype)}
    ))
    if g_computed._nodes is not None:
        node = g_computed._node
        assert node is not None
        g_out = g_out.nodes(g_computed._nodes.assign(**{node: g_computed._nodes[node].astype(node_dtype)}))
    return g_out


def compute_cugraph(
    self: Plottable,
    alg: str, out_col: Optional[str] = None, params: dict = {},
    kind : CuGraphKind = 'Graph', directed = True,
    G: Optional[Any] = None
) -> Plottable:
    # a node result is merged onto the node table: give text node ids the edge ids' type before solving
    if alg in node_compute_algs_to_attr and _node_ids_are_text_over_numeric_edges(self):
        self = _with_node_ids_as_edge_ids(self)
    with _numeric_retry_scope():
        try:
            return compute_cugraph_core(self, alg, out_col, params, kind, directed, G)
        except CuGraphNumericRetryError as e:
            failed = _original_cugraph_error(e)
        if _is_retryable_cugraph_call(self):
            logger.warning('cuGraph failed with numeric ids (%s); coercing to strings and retrying', str(failed))
            try:
                return _coerce_and_retry_cugraph(self, compute_cugraph_core, alg, out_col, params, kind, directed, G)
            except ValueError as e2:
                logger.error('Failed to run cugraph algorithm even with numeric->string coercion: %s', e2, exc_info=True)
            except Exception as other:
                raise other from failed
    # raised outside the handlers so no context or cycle is added: the graphs built above are freed with the error
    try:
        raise failed
    finally:
        del failed


compute_cugraph.__doc__ = compute_cugraph_core.__doc__


layout_algs: List[str] = [
    'force_atlas2'
]

def layout_cugraph_core(
    self: Plottable,
    layout: str = 'force_atlas2', params: dict = {},
    kind : CuGraphKind = 'Graph', directed = True,
    G: Optional[Any] = None,
    bind_position: bool = True,
    x_out_col: str = 'x',
    y_out_col: str = 'y',
    play: Optional[int] = 0,
) -> Plottable:
    """Layout the grpah using a cuGraph algorithm. For a list of layouts, see cugraph documentation (currently just force_atlas2).

    :param layout: Name of an cugraph layout method like `force_atlas2`
    :type layout: str

    :param params: Any named parameters to pass to the underlying cugraph method
    :type params: dict

    :param kind: The kind of cugraph Graph
    :type kind: CuGraphKind

    :param directed: During the to_cugraph conversion, whether to be directed. (default True)
    :type directed: bool

    :param G: The cugraph graph (G) to layout. If None, the current graph is used.
    :type G: Optional[Any]

    :param bind_position: Whether to call bind(point_x=, point_y=) (default True)
    :type bind_position: bool

    :param x_out_col: Attribute to write x position to. (default 'x')
    :type x_out_col: str

    :param y_out_col: Attribute to write x position to. (default 'y')
    :type y_out_col: str

    :param play: If defined, set settings(url_params={'play': play}). (default 0)
    :type play: Optional[str]

    :returns: Plotter
    :rtype: Plotter

    **Example: ForceAtlas2 layout**
        ::

            import graphistry, pandas as pd
            edges = pd.DataFrame({'s': ['a','b','c','d'], 'd': ['b','c','d','e']})
            g = graphistry.edges(edges, 's', 'd')
            g.layout_cugraph().plot()

    **Example: Change which column names are generated**
        ::

            import graphistry, pandas as pd
            edges = pd.DataFrame({'s': ['a','b','c','d'], 'd': ['b','c','d','e']})
            g = graphistry.edges(edges, 's', 'd')
            g2 = g.layout_cugraph('force_atlas2', x_out_col='my_x', y_out_col='my_y')
            assert 'my_x' in g2._nodes
            assert g2._point_x == 'my_x'
            g2.plot()

    **Example: Pass parameters to layout methods**
        ::
        
            import graphistry, pandas as pd
            edges = pd.DataFrame({'s': ['a','b','c','d'], 'd': ['b','c','d','e']})
            g = graphistry.edges(edges, 's', 'd')
            g2 = g.layout_cugraph('forceatlas_2', params={'lin_log_mode': True, 'prevent_overlapping': True})
            g2.plot()
    """
   
    import cugraph

    g = self.materialize_nodes(engine=EngineAbstract.CUDF)

    if layout not in layout_algs:
        raise ValueError('Unsupported algorithm: %s', layout)

    if G is None:
        G = to_cugraph(self, kind=kind, directed=directed)

    out = _call_cugraph(_cugraph_entrypoint(cugraph, layout), G, **params)
    if 'source' in out.columns:
        out = out.rename(columns={'source': 'src', 'destination': 'dst'})

    if g._node != 'vertex':
        out = out.rename(columns={'vertex': g._node})

    nodes_gdf = (g
        ._nodes[[x for x in g._nodes if x not in out.columns or x == g._node]]
        .merge(out, how='left', on=g._node)
    )

    g2 = g.nodes(nodes_gdf.assign(**{x_out_col: nodes_gdf['x'], y_out_col: nodes_gdf['y']}))
    if bind_position:
        g2 = g2.bind(point_x=x_out_col, point_y=y_out_col)
    if play is not None:
        g2 = g2.layout_settings(play=play)
    return g2


def layout_cugraph(
    self: Plottable,
    layout: str = 'force_atlas2', params: dict = {},
    kind : CuGraphKind = 'Graph', directed = True,
    G: Optional[Any] = None,
    bind_position: bool = True,
    x_out_col: str = 'x',
    y_out_col: str = 'y',
    play: Optional[int] = 0,
) -> Plottable:
    if _node_ids_are_text_over_numeric_edges(self):  # positions are merged onto the node table
        self = _with_node_ids_as_edge_ids(self)
    with _numeric_retry_scope():
        try:
            return layout_cugraph_core(self, layout, params, kind, directed, G, bind_position, x_out_col, y_out_col, play)
        except CuGraphNumericRetryError as e:
            failed = _original_cugraph_error(e)
        if _is_retryable_cugraph_call(self):
            logger.warning('cuGraph failed with numeric ids (%s); coercing to strings and retrying', str(failed))
            try:
                return _coerce_and_retry_cugraph(self, layout_cugraph_core, layout, params, kind, directed, G, bind_position, x_out_col, y_out_col, play)
            except ValueError as e2:
                logger.error('Failed to run cugraph layout even with numeric->string coercion: %s', e2, exc_info=True)
            except Exception as other:
                raise other from failed
    # raised outside the handlers so no context or cycle is added: the graphs built above are freed with the error
    try:
        raise failed
    finally:
        del failed


layout_cugraph.__doc__ = layout_cugraph_core.__doc__
