import pandas as pd
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union
from graphistry.constants import NODE
from graphistry.Engine import Engine, EngineAbstract, is_polars_df, is_polars_series, resolve_engine
from graphistry.Plottable import Plottable
from graphistry.util import setup_logger
logger = setup_logger(__name__)

if TYPE_CHECKING:
    import igraph
    import numpy as np
    import pyarrow as pa
    from pandas.api.extensions import ExtensionDtype
    from graphistry.compute.typing import DataFrameT, SeriesT


def ensure_pandas(df: Any) -> pd.DataFrame:
    """Convert to pandas if not already (e.g. cuDF). No-op for pandas.

    Delegates to :func:`graphistry.compute.engine_coercion.ensure_pandas`.
    Defined here to avoid a circular import at module load time.
    """
    from graphistry.compute.engine_coercion import ensure_pandas as _impl
    return _impl(df)


def restore_engine(g: Plottable, original_nodes: Any, original_edges: Any) -> Plottable:
    """Convert result DataFrames back to the original engine if needed.

    Delegates to :func:`graphistry.compute.engine_coercion.restore_engine`.
    Defined here to avoid a circular import at module load time.
    """
    from graphistry.compute.engine_coercion import restore_engine as _impl
    return _impl(g, original_nodes, original_edges)


def _restore_igraph_large_nullable_ints(
    df: pd.DataFrame, attributes: Union["igraph.VertexSeq", "igraph.EdgeSeq"],
    renamed_attributes: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """Keep exact nullable integers across igraph's pandas DataFrame export."""
    repairs = {}
    for name in attributes.attributes():
        target = renamed_attributes.get(name, name) if renamed_attributes is not None else name
        if target not in df or not (
            pd.api.types.is_float_dtype(df[target].dtype) or pd.api.types.is_object_dtype(df[target].dtype)
        ):
            continue
        if not df[target].isna().any():
            continue
        values = attributes[name]
        non_null = [value for value in values if value is not None and value is not pd.NA]
        if not non_null or len(non_null) == len(values):
            continue
        if not all(isinstance(value, int) and not isinstance(value, bool) for value in non_null):
            continue
        if not any(abs(value) > 2**53 for value in non_null):
            continue
        dtype = "UInt64" if max(non_null) > 2**63 - 1 else object
        repairs[target] = pd.Series([None if value is pd.NA else value for value in values], index=df.index, dtype=dtype)
    return df.assign(**repairs) if repairs else df


def _pandas_dtype(df: Optional["DataFrameT"], col: str) -> Optional[Union["np.dtype", "ExtensionDtype"]]:
    """Pandas dtype of df[col] for any dataframe engine, or None when the column is absent."""
    if df is None or col not in df.columns:
        return None
    return ensure_pandas(df[[col]].head(0))[col].dtype


# preferring igraph naming convetions over graphistry.constants
SRC_IGRAPH = 'source'
DST_IGRAPH = 'target'
NODE_IGRAPH = NODE
RENAMED_NAME_ATTR = 'graphistry.renamed_name_attr'

def from_igraph(self,
    ig: Any,
    node_attributes: Optional[List[str]] = None,
    edge_attributes: Optional[List[str]] = None,
    load_nodes: bool = True, load_edges: bool = True,
    merge_if_existing: bool = True
) -> Plottable:
    """
    Convert igraph object into Plotter

    If base g has _node, _source, _destination definitions, use them

    When merge_if_existing with preexisting nodes/edges df and shapes match ig, combine attributes

    For merge_if_existing to work with edges, must set g._edge and have corresponding edge index attribute in igraph.Graph 

    :param ig: Source igraph object
    :type ig: igraph

    :param node_attributes: Subset of node attributes to load; None means all (default)
    :type node_attributes: Optional[List[str]]

    :param edge_attributes: Subset of edge attributes to load; None means all (default)
    :type edge_attributes: Optional[List[str]]

    :param load_nodes: Whether to load nodes dataframe (default True)
    :type load_nodes: bool

    :param load_edges: Whether to load edges dataframe (default True)
    :type load_edges: bool

    :param merge_if_existing: Whether to merge with existing node/edge dataframes (default True)
    :param merge_if_existing: bool

    :returns: Plotter

    **Example: Convert from igraph, including all node/edge properties**
        ::

            import graphistry, pandas as pd
            edges = pd.DataFrame({'s': ['a', 'b', 'c', 'd'], 'd': ['b', 'c', 'd', 'e'], 'v': [101, 102, 103, 104]})
            g = graphistry.edges(edges, 's', 'd').materialize_nodes().get_degrees()
            assert 'degree' in g._nodes.columns
            g2 = g.from_igraph(g.to_igraph())
            assert len(g2._nodes.columns) == len(g._nodes.columns)

    **Example: Enrich from igraph, but only load in 1 node attribute**
        ::

            import graphistry, pandas as pd
            edges = pd.DataFrame({'s': ['a', 'b', 'c', 'd'], 'd': ['b', 'c', 'd', 'e'], 'v': [101, 102, 103, 104]})
            g = graphistry.edges(edges, 's', 'd').materialize_nodes().get_degree()
            assert 'degree' in g._nodes
            ig = g.to_igraph(include_nodes=False)
            assert 'degree' not in ig.vs
            ig.vs['pagerank'] = ig.pagerank()
            g2 = g.from_igraph(ig, load_edges=False, node_attributes=[g._node, 'pagerank'])
            assert 'pagerank' in g2._nodes
            asssert 'degree' in g2._nodes

    """

    g = self.bind()

    #Compute nodes: need indexing for edges

    node_col = g._node or NODE
    
    ig_vs_df = _restore_igraph_large_nullable_ints(ig.get_vertex_dataframe(), ig.vs)
    nodes_df = ig_vs_df
    renamed_name_attr = ig[RENAMED_NAME_ATTR] if RENAMED_NAME_ATTR in ig.attributes() else None


    if load_nodes:

        if node_col not in nodes_df:
            #TODO if no g._nodes but 'name' in nodes_df, still use?
            if ('name' in nodes_df) and (renamed_name_attr in nodes_df):
                nodes_df = nodes_df.rename(columns={'name': node_col})
                # igraph widens int IDs and turns category IDs into strings
                node_dtype = _pandas_dtype(self._nodes, node_col)
                if node_dtype is not None:
                    nodes_df[node_col] = nodes_df[node_col].astype(node_dtype)
            elif (
                ('name' in nodes_df) and
                (g._nodes is not None and g._node is not None) and
                (g._nodes[g._node].dtype.name == nodes_df['name'].dtype.name)
            ):
                nodes_df = nodes_df.rename(columns={'name': node_col})
            elif ('name' in nodes_df) and (g._nodes is None):
                nodes_df = nodes_df.rename(columns={'name': node_col})
            else:
                nodes_df = nodes_df.reset_index().rename(columns={nodes_df.index.name: node_col})

        if renamed_name_attr in nodes_df and 'name' not in nodes_df:
            nodes_df = nodes_df.rename(columns={renamed_name_attr: 'name'})
            name_dtype = _pandas_dtype(self._nodes, 'name')
            if name_dtype is not None:
                nodes_df['name'] = nodes_df['name'].astype(name_dtype)

        # igraph exports an empty graph's columns as float64
        if renamed_name_attr is not None and len(nodes_df) == 0 and g._nodes is not None:
            original_dtypes = ensure_pandas(g._nodes.head(0)).dtypes
            nodes_df = nodes_df.astype({c: original_dtypes[c] for c in nodes_df.columns if c in original_dtypes})

        if node_attributes is not None:
            nodes_df = nodes_df[ node_attributes ]

        if g._nodes is not None and merge_if_existing:
            if g._node is None:
                raise ValueError('Non-None g._nodes and merge_if_existing=True, yet no g._node is defined')
            if len(g._nodes) != len(nodes_df):
                logger.warning('node tables do not match in length; switch merge_if_existing to False or load_nodes to False or add missing nodes')

            g_nodes_trimmed = g._nodes[[x for x in g._nodes if x not in nodes_df or x == g._node]]
            merged = nodes_df.merge(ensure_pandas(g_nodes_trimmed), how='left', on=g._node)
            # pandas < 2.1 moves the key column last when the left frame is empty
            nodes_df = merged[list(nodes_df.columns) + [c for c in merged.columns if c not in nodes_df.columns]]

        nodes_df = nodes_df.reset_index(drop=True)
        g = g.nodes(nodes_df, node_col)

    # #####

    if load_edges:

        # #####

        #TODO: Reuse for g.nodes(nodes_df) as well?

        if len(ig_vs_df.columns) == 0:
            node_id_col = None
        elif node_col in ig_vs_df:
            node_id_col = node_col
        elif renamed_name_attr is not None and 'name' in ig_vs_df:
            node_id_col = 'name'
        #User to_igraph() with numeric IDs may swizzle id mappings (ex: sparse numeric) so try to un-swizzle
        #FIXME: how to handle dense edge case's swizzling?
        elif g._node is not None and g._nodes[g._node].dtype.name == ig_vs_df.reset_index()['vertex ID'].dtype.name:
            node_id_col = None
            #FIXME: This seems quite error prone... what if any fields already exist?
            for c in ['name', 'id', 'idx', NODE]:
                if c in ig_vs_df.columns:
                    if g._nodes[g._node].min() == ig_vs_df[c].min() and g._nodes[g._node].max() == ig_vs_df[c].max():
                        if g._nodes[g._node].sort_values().equals(ig_vs_df[c].sort_values()):
                            node_id_col = c
                            break
            if node_id_col is None:
                logger.debug('lacks matching sortable dimension, likely passed integers-as-vids, continue without remapping')
        elif 'name' in ig_vs_df:
            node_id_col = 'name'
        else:
            raise ValueError('Could not determine graphistry node ID column to match igraph nodes on')

        if node_id_col is None:
            ig_index_to_node_id_df = None
        else:
            ig_index_to_node_id_df = ig_vs_df[[node_id_col]].reset_index().rename(columns={'vertex ID': 'ig_index'})

        # #####

        src_col = g._source or SRC_IGRAPH
        dst_col = g._destination or DST_IGRAPH
        from graphistry.compute.util import generate_safe_column_name_from
        edges_df = ig.get_edge_dataframe()
        renamed_attrs: Dict[str, str] = {}
        occupied_names = set(edges_df.columns) | {src_col, dst_col}

        # igraph edge attributes named 'source' or 'target' collide with the
        # endpoint columns from get_edge_dataframe(); endpoints come first,
        # rename later occurrences so attributes stay accessible.
        if edges_df.columns.duplicated().any():
            counts: dict = {}
            new_cols = []
            for c in edges_df.columns:
                n = counts.get(c, 0) + 1
                counts[c] = n
                new_name = c
                if n > 1:
                    new_name = generate_safe_column_name_from(c, occupied_names, prefix='__attr_', start=n)
                    occupied_names.add(new_name)
                    renamed_attrs[c] = new_name
                new_cols.append(new_name)
            edges_df.columns = new_cols
            logger.warning(
                'igraph edge attribute names collide with endpoint columns; '
                'renamed duplicate columns to __attr_<name>_<n>__'
            )

        final_binding_collisions = [
            attr_name
            for attr_name in ig.es.attributes()
            if attr_name not in renamed_attrs and attr_name in {src_col, dst_col}
        ]
        for attr_name in ig.es.attributes():
            if attr_name in renamed_attrs or attr_name not in {src_col, dst_col}:
                continue
            fallback_name = generate_safe_column_name_from(attr_name, occupied_names, prefix='__attr_', start=2)
            occupied_names.add(fallback_name)
            renamed_attrs[attr_name] = fallback_name
            edges_df = edges_df.rename(columns={attr_name: fallback_name})
        if final_binding_collisions:
            logger.warning(
                'igraph edge attribute names collide with final endpoint bindings; '
                'renamed attributes to __attr_<name>_<n>__'
            )
        edges_df = _restore_igraph_large_nullable_ints(edges_df, ig.es, renamed_attrs)

        if len(edges_df) == 0 and g._nodes is not None and g._node in g._nodes:
            # igraph exports an empty edge list's endpoints as float64
            node_id_dtype = _pandas_dtype(g._nodes, g._node)
            edges_df = edges_df.astype({'source': node_id_dtype, 'target': node_id_dtype})
        elif ig_index_to_node_id_df is not None:
            edges_df['source'] = edges_df[['source']].merge(
                ig_index_to_node_id_df.rename(columns={'ig_index': 'source'}),
                how='left',
                on='source'
            )[node_id_col]
            edges_df['target'] = edges_df[['target']].merge(
                ig_index_to_node_id_df.rename(columns={'ig_index': 'target'}),
                how='left',
                on='target'
            )[node_id_col]

        if renamed_name_attr is not None:
            for ig_col, col in [('source', src_col), ('target', dst_col)]:
                endpoint_dtype = _pandas_dtype(self._edges, col)
                if endpoint_dtype is not None:
                    edges_df[ig_col] = edges_df[ig_col].astype(endpoint_dtype)

        endpoint_cols_after_rename = {src_col, dst_col}
        restored_attrs = {
            renamed_name: original_name
            for original_name, renamed_name in renamed_attrs.items()
            if original_name not in endpoint_cols_after_rename
        }
        edges_df = edges_df.rename(columns={
            'source': src_col,
            'target': dst_col,
            **restored_attrs
        })

        if edge_attributes is not None:
            edges_df = edges_df[ edge_attributes ]

        if g._edges is not None and merge_if_existing:

            g_indexed = g

            if g._edge is None:
                g_indexed = g.edges(
                    g._edges.reset_index().rename(columns={g._edges.index.name or 'index': '__edge_index__'}),
                    g._source, g._destination, '__edge_index__'
                )
                logger.warning('edge index g._edge not set so using edge index as ID; set g._edge via g.edges(), or change merge_if_existing to False')

            if g_indexed._edge not in edges_df:
                logger.warning('edge index g._edge %s missing as attribute in ig; using ig edge order for IDs', g_indexed._edge)
                edges_df = edges_df.reset_index().rename(columns={edges_df.index.name or 'index': g_indexed._edge})

            if len(g_indexed._edges.columns) == 3 and (len(g_indexed._edges) == len(edges_df)):
                #opt: skip merge: no old columns
                pass
            elif ((len(edges_df.columns) == 3) or len(edges_df.columns) == 0) and (len(g._edges) == len(edges_df)):
                #opt: skip merge: no new columns
                edges_df = g._edges
            else:
                if len(g._edges) != len(edges_df):
                    logger.warning('edge tables do not match in length; switch merge_if_existing to False or load_edges to False or add missing edges')
                g_edges_trimmed = g_indexed._edges[[x for x in g_indexed._edges if x not in edges_df or x == g_indexed._edge]]
                edges_df = edges_df.merge(ensure_pandas(g_edges_trimmed), how='left', on=g_indexed._edge)

            if g._edge is None:
                edges_df = edges_df[[x for x in edges_df if x != g_indexed._edge]]

        g = g.edges(edges_df, src_col, dst_col)

    return g


def to_igraph(
    self: Plottable, 
    directed: bool = True,
    include_nodes: bool = True,
    node_attributes: Optional[List[str]] = None,
    edge_attributes: Optional[List[str]] = None,
    use_vids: bool = False
) -> Any:
    """Convert current item to igraph Graph . See examples in from_igraph.

    igraph is a CPU-only library. cuDF DataFrames are automatically converted to pandas before
    being passed to igraph. For a GPU-native alternative, see :meth:`to_cugraph`.

    igraph reserves the vertex attribute ``name`` for node IDs. A node attribute called ``name``,
    other than the node ID column, is stored under a generated name such as ``__attr_name_2__``,
    and the graph attribute ``graphistry.renamed_name_attr`` records that name so
    :meth:`from_igraph` can restore the column. This does not apply when ``use_vids=True``.

    :param directed: Whether to create a directed graph (default True)
    :type directed: bool

    :param include_nodes: Whether to ingest the nodes table, if it exists (default True)
    :type include_nodes: bool

    :param node_attributes: Which node attributes to load, None means all (default None)
    :type node_attributes: Optional[List[str]]

    :param edge_attributes: Which edge attributes to load, None means all (default None)
    :type edge_attributes: Optional[List[str]]

    :param use_vids: Whether to interpret IDs as igraph vertex IDs, which must be non-negative integers (default False)
    :type use_vids: bool

    """
    import igraph

    g = self.bind()
    if not include_nodes and self._nodes is not None:
        g._node = None
        g._nodes = None

    #otherwise, if no nodes, ig adds extra column 'name' to vertices
    g = g.materialize_nodes()

    #igraph expects src/dst first
    edge_attrs = g._edges.columns if edge_attributes is None else edge_attributes
    edge_attrs = [x for x in edge_attrs if x not in [g._source, g._destination]]
    edges_df = ensure_pandas(g._edges[[g._source, g._destination] + edge_attrs])
    if edges_df[[g._source, g._destination]].isna().any().any():
        raise ValueError("igraph cannot preserve null edge endpoint IDs")

    #igraph expects node first
    node_attrs = g._nodes if node_attributes is None else node_attributes
    node_attrs = [x for x in node_attrs if x != g._node]
    nodes_df = ensure_pandas(g._nodes[[g._node] + node_attrs])
    if nodes_df[g._node].isna().any():
        raise ValueError("igraph cannot preserve null node IDs")

    # igraph reserves 'name' for node IDs; from_igraph restores the original column
    renamed_name_attr = None
    if not use_vids and 'name' in node_attrs:
        from graphistry.compute.util import generate_safe_column_name_from
        renamed_name_attr = generate_safe_column_name_from('name', nodes_df.columns, prefix='__attr_', start=2)
        nodes_df = nodes_df.rename(columns={'name': renamed_name_attr})
        logger.debug('igraph node attribute name collides with node IDs; renamed it to %s', renamed_name_attr)

    ig = igraph.Graph.DataFrame(
        edges_df, directed=directed, vertices=nodes_df, use_vids=use_vids
    )
    if renamed_name_attr is not None:
        ig[RENAMED_NAME_ATTR] = renamed_name_attr
    return ig


def _eager_algorithm_frame(frame: "DataFrameT") -> "DataFrameT":
    """Collect Polars LazyFrames without converting their columns to pandas."""
    if is_polars_df(frame):
        import polars as pl
        if isinstance(frame, pl.LazyFrame):
            return frame.collect()
    return frame


def _arrow_array(series: "SeriesT") -> Union["pa.Array", "pa.ChunkedArray"]:
    """Get a combined Arrow array from a pandas/Polars/Arrow column."""
    import pyarrow as pa

    if isinstance(series, (pa.Array, pa.ChunkedArray)):
        values = series
    elif is_polars_series(series):
        values = series.to_arrow()
    else:
        values = pa.array(series, from_pandas=True)
    return values.combine_chunks() if isinstance(values, pa.ChunkedArray) else values


def _column_numpy(series: "SeriesT") -> "np.ndarray":
    if isinstance(series, pd.Series) or is_polars_series(series):
        try:
            return series.to_numpy(allow_copy=True)
        except TypeError:
            return series.to_numpy()
    return series


def _dense_endpoint_ids(node_series: "SeriesT", endpoint_series: "SeriesT") -> "np.ndarray":
    """Map one endpoint column to dense IDs, with a pandas fallback for exotic IDs."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc

    try:
        node_array = _arrow_array(node_series)
        endpoint_array = _arrow_array(endpoint_series)
        if endpoint_array.null_count:
            raise ValueError("igraph cannot preserve null edge endpoint IDs")
        if node_array.null_count:
            raise ValueError("igraph cannot preserve null node IDs")
        if pc.count_distinct(node_array).as_py() != len(node_array):
            raise ValueError("duplicate node IDs")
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
        # Use pandas lookup for object IDs Arrow cannot represent.
        nodes = _column_numpy(node_series)
        endpoints = _column_numpy(endpoint_series)
        node_index = pd.Index(nodes)
        if not node_index.is_unique:
            raise ValueError("duplicate node IDs")
        if bool(pd.isna(nodes).any()):
            raise ValueError("null node IDs")
        if bool(pd.isna(endpoints).any()):
            raise ValueError("null edge endpoint IDs")
        result = node_index.get_indexer(endpoints)
        if bool((result < 0).any()):
            raise ValueError("unknown endpoint IDs")
        return np.asarray(result, dtype=np.int64)


def _igraph_graph_for_algorithm(
    g: Plottable, directed: bool, use_vids: bool, params: Mapping[str, object], *, build_graph: bool = True
) -> Tuple[Optional["igraph.Graph"], Plottable, "np.ndarray", "np.ndarray", Optional["np.ndarray"]]:
    """Build dense edge inputs, optionally construct igraph, and retain row -> VID order."""
    import numpy as np

    working = g.bind()
    if working._nodes is None or working._node is None:
        if is_polars_df(working._edges):
            working = working.materialize_nodes(engine="polars")
        else:
            working = working.materialize_nodes()
    nodes = _eager_algorithm_frame(working._nodes)
    edges = _eager_algorithm_frame(working._edges)
    if nodes is None or edges is None or working._node is None:
        raise ValueError("igraph algorithms require bound node and edge tables")
    if nodes is not working._nodes or edges is not working._edges:
        working = working.nodes(nodes, working._node).edges(
            edges, working._source, working._destination, edge=working._edge
        )
    node_series = nodes[working._node]
    node_values = np.asarray(_column_numpy(node_series))
    if len(node_values) != len(nodes):
        raise ValueError("invalid node ID column")
    if bool(pd.isna(node_values).any()):
        raise ValueError("igraph cannot preserve null node IDs")
    if not pd.Index(node_values).is_unique:
        raise ValueError("duplicate node IDs are not supported by igraph")

    if use_vids:
        if node_values.dtype.kind not in "iu" or node_values.dtype.kind == "b":
            raise ValueError("use_vids=True requires dense non-negative integer node IDs")
        row_vids = node_values.astype(np.int64, copy=False)
        if len(row_vids) and (row_vids.min() != 0 or row_vids.max() != len(row_vids) - 1):
            raise ValueError("use_vids=True requires node IDs from 0 through N-1")
        if len(np.unique(row_vids)) != len(row_vids):
            raise ValueError("use_vids=True requires unique node IDs")
        src = np.asarray(_column_numpy(edges[working._source]))
        dst = np.asarray(_column_numpy(edges[working._destination]))
        if bool(pd.isna(src).any()) or bool(pd.isna(dst).any()):
            raise ValueError("igraph cannot preserve null edge endpoint IDs")
        try:
            src = src.astype(np.int64, copy=False)
            dst = dst.astype(np.int64, copy=False)
        except (TypeError, ValueError, OverflowError) as e:
            raise ValueError("use_vids=True requires dense non-negative integer endpoint IDs") from e
        if ((src < 0) | (src >= len(row_vids))).any() or ((dst < 0) | (dst >= len(row_vids))).any():
            raise ValueError("edge endpoint ID is not present in node IDs")
        pairs = np.empty((len(src), 2), dtype=np.int64)
        pairs[:, 0], pairs[:, 1] = src, dst
    else:
        src = _dense_endpoint_ids(node_series, edges[working._source])
        dst = _dense_endpoint_ids(node_series, edges[working._destination])
        row_vids = np.arange(len(node_values), dtype=np.int64)
        pairs = np.empty((len(src), 2), dtype=np.int64)
        pairs[:, 0], pairs[:, 1] = src, dst

    weight_name = params.get("weights")
    weight_values = None
    if isinstance(weight_name, str):
        if weight_name not in edges.columns:
            raise ValueError(f"weight column {weight_name!r} is missing")
        weight_values = _column_numpy(edges[weight_name])
    elif weight_name is not None:
        weight_values = np.asarray(weight_name)
        if len(weight_values) != len(edges):
            raise ValueError("PageRank weights must have one value per edge")
    ig = None
    if build_graph:
        import igraph
        ig = igraph.Graph(n=len(node_values), edges=pairs, directed=directed)
    if ig is not None and isinstance(weight_name, str):
        assert weight_values is not None
        ig.es[weight_name] = weight_values.tolist()
    if ig is not None:
        for param_name in ("layers", "types"):
            attr_name = params.get(param_name)
            if isinstance(attr_name, str) and attr_name in nodes.columns:
                ig.vs[attr_name] = _column_numpy(nodes[attr_name]).tolist()
    return ig, working, row_vids, pairs, weight_values


def _attach_igraph_node_columns(g: Plottable, columns: Dict[str, Sequence[object]]) -> Plottable:
    nodes = _eager_algorithm_frame(g._nodes)
    if isinstance(nodes, pd.DataFrame):
        updated = nodes.assign(**{name: list(values) for name, values in columns.items()})
    elif is_polars_df(nodes):
        import polars as pl
        updated = nodes.with_columns([pl.Series(name, values) for name, values in columns.items()])
    else:
        raise TypeError(f"unsupported node frame for igraph result: {type(nodes)}")
    return g.nodes(updated, g._node)


def _attach_igraph_node_values(g: Plottable, values: Sequence[object], out_col: str) -> Plottable:
    return _attach_igraph_node_columns(g, {out_col: values})


def _scipy_pagerank(
    pairs: "np.ndarray",
    weights: Optional["np.ndarray"],
    n: int,
    params: Mapping[str, object],
    graph_directed: bool,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> Optional["np.ndarray"]:
    """Optional SciPy CSR power iteration for the default PRPACK-style PageRank contract."""
    import numpy as np

    supported = {"weights", "damping", "directed", "implementation"}
    if set(params) - supported or params.get("implementation", "prpack") != "prpack":
        return None
    try:
        from scipy.sparse import coo_matrix
    except ImportError:
        return None
    if n == 0:
        return np.asarray([], dtype=np.float64)
    source = pairs[:, 0]
    target = pairs[:, 1]
    try:
        values = np.ones(len(pairs), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return None
    if not np.isfinite(values).all() or (values < 0).any():
        return None
    if not graph_directed or not bool(params.get("directed", True)):
        rows = np.concatenate((source, target))
        cols = np.concatenate((target, source))
        values = np.concatenate((values, values))
    else:
        rows, cols = source, target
    adjacency = coo_matrix((values, (rows, cols)), shape=(n, n), dtype=np.float64).tocsr()
    incoming = adjacency.transpose().tocsr()
    out_degree = np.asarray(adjacency.sum(axis=1)).reshape(-1)
    non_dangling = out_degree > 0
    inverse = np.zeros(n, dtype=np.float64)
    inverse[non_dangling] = 1.0 / out_degree[non_dangling]
    damping_value = params.get("damping", 0.85)
    if not isinstance(damping_value, (int, float)):
        return None
    damping = float(damping_value)
    rank = np.full(n, 1.0 / n, dtype=np.float64)
    for _ in range(max_iter):
        dangling = float(rank[~non_dangling].sum())
        candidate = damping * (incoming @ (rank * inverse))
        candidate += (1.0 - damping + damping * dangling) / n
        if np.abs(candidate - rank).sum() <= tol:
            return candidate
        rank = candidate
    return rank


def _graphblas_pagerank(
    pairs: "np.ndarray",
    weights: Optional["np.ndarray"],
    n: int,
    directed: bool,
    damping: float,
    max_iter: int,
    tol: float,
) -> Optional["np.ndarray"]:
    """Run weighted PageRank over a GraphBLAS adjacency matrix when inputs are supported."""
    import numpy as np

    try:
        import graphblas as gb  # type: ignore[import-not-found]
    except ImportError:
        return None
    if n == 0:
        return np.asarray([], dtype=np.float64)

    values = np.ones(len(pairs), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    if values.shape != (len(pairs),) or not np.isfinite(values).all() or (values < 0).any():
        return None
    sources = pairs[:, 0]
    targets = pairs[:, 1]
    if not directed:
        sources, targets = np.concatenate((sources, targets)), np.concatenate((targets, sources))
        values = np.concatenate((values, values))

    try:
        adjacency = gb.Matrix.from_coo(
            sources,
            targets,
            values,
            nrows=n,
            ncols=n,
            dtype=gb.dtypes.FP64,
            dup_op=gb.binary.plus,
        )
        incoming = adjacency.T.new() if directed else adjacency
        out_degree = np.bincount(sources, weights=values, minlength=n)
        non_dangling = np.flatnonzero(out_degree)
        dangling = np.flatnonzero(out_degree == 0)
        dangling_mask = gb.Vector.from_coo(
            dangling,
            np.ones(len(dangling)),
            size=n,
            dtype=gb.dtypes.FP64,
        )
        inverse = gb.Vector.from_coo(
            non_dangling,
            1.0 / out_degree[non_dangling],
            size=n,
            dtype=gb.dtypes.FP64,
        )
        indices = np.arange(n)
        rank = gb.Vector.from_coo(
            indices,
            np.full(n, 1.0 / n),
            size=n,
            dtype=gb.dtypes.FP64,
        )
        uniform = gb.Vector.from_coo(
            indices,
            np.full(n, 1.0 / n),
            size=n,
            dtype=gb.dtypes.FP64,
        )
        weighted_rank = gb.Vector(gb.dtypes.FP64, n)
        candidate = gb.Vector(gb.dtypes.FP64, n)
        teleport = gb.Vector(gb.dtypes.FP64, n)
        delta = gb.Vector(gb.dtypes.FP64, n)
        abs_delta = gb.Vector(gb.dtypes.FP64, n)
        dangling_sum = gb.Scalar(gb.dtypes.FP64)
        delta_norm = gb.Scalar(gb.dtypes.FP64)
        for _ in range(max_iter):
            if len(dangling):
                dangling_sum << rank.ewise_mult(dangling_mask, gb.binary.times).reduce(gb.monoid.plus)  # pyright: ignore[reportUnusedExpression]
                dangling_value = dangling_sum.value
                dangling_mass = 0.0 if dangling_value is None else float(dangling_value)
            else:
                dangling_mass = 0.0
            teleport_mass = 1.0 - damping + damping * dangling_mass
            weighted_rank << rank * inverse  # pyright: ignore[reportUnusedExpression]
            candidate << incoming.mxv(weighted_rank, op=gb.semiring.plus_times)  # pyright: ignore[reportUnusedExpression]
            candidate << damping * candidate  # pyright: ignore[reportUnusedExpression]
            teleport << teleport_mass * uniform  # pyright: ignore[reportUnusedExpression]
            candidate << candidate + teleport  # pyright: ignore[reportUnusedExpression]
            delta << candidate - rank  # pyright: ignore[reportUnusedExpression]
            abs_delta << delta.apply(gb.unary.abs)  # pyright: ignore[reportUnusedExpression]
            delta_norm << abs_delta.reduce(gb.monoid.plus)  # pyright: ignore[reportUnusedExpression]
            if float(delta_norm.value or 0.0) <= tol:
                rank << candidate  # pyright: ignore[reportUnusedExpression]
                break
            rank << candidate  # pyright: ignore[reportUnusedExpression]
        return np.asarray(rank.to_dense(fill_value=0.0), dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return None


def _attach_pagerank_result(
    working: Plottable, values: "np.ndarray", row_vids: Iterable[int], out_col: str,
    original_nodes: Optional["DataFrameT"], original_edges: Optional["DataFrameT"],
) -> Plottable:
    row_values = [values[int(vid)] for vid in row_vids]
    result = _attach_igraph_node_values(working, row_values, out_col)
    return restore_engine(result, original_nodes, original_edges)


def _cugraph_pagerank_input(
    g: Plottable,
    weights: Optional[Union[str, Sequence[float], "np.ndarray", pd.Series]],
) -> Plottable:
    if weights is None:
        return g
    if isinstance(weights, str):
        if g._edges is None or weights not in g._edges.columns:
            raise ValueError(f"PageRank weight column {weights!r} is missing")
        return g.bind(edge_weight=weights)
    try:
        weight_count = len(weights)
    except TypeError as exc:
        raise ValueError("PageRank weights must be a column name or a per-edge sequence") from exc
    if g._edges is None or weight_count != len(g._edges):
        raise ValueError("PageRank weights must have one value per edge")

    weight_col = "__graphistry_compute_pagerank_weights__"
    while weight_col in g._edges.columns:
        weight_col += "_"
    if isinstance(g._edges, pd.DataFrame):
        edges = g._edges.assign(**{weight_col: list(weights)})
    elif is_polars_df(g._edges):
        import polars as pl
        edges = g._edges.with_columns(pl.Series(weight_col, weights))
    else:
        try:
            import cudf
        except ImportError as exc:
            raise ValueError("Array PageRank weights are unsupported for this frame engine") from exc
        if isinstance(g._edges, cudf.DataFrame):
            edges = g._edges.assign(**{weight_col: cudf.Series(weights)})
        else:
            raise ValueError("Array PageRank weights are unsupported for this frame engine")
    return g.edges(edges, g._source, g._destination, edge=g._edge).bind(edge_weight=weight_col)


def compute_pagerank(
    self: Plottable,
    out_col: str = "pagerank",
    directed: bool = True,
    damping: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-6,
    weights: Optional[Union[str, Sequence[float], "np.ndarray", pd.Series]] = None,
    backend: str = "auto",
) -> Plottable:
    """Compute PageRank with a backend-neutral output column.

    CPU ``auto`` prefers SciPy CSR and falls back to igraph. cuDF inputs use
    cuGraph. ``compute_igraph('pagerank')`` remains strictly igraph-backed.
    """
    if not isinstance(out_col, str) or not out_col:
        raise ValueError("out_col must be a non-empty string")
    if not isinstance(directed, bool):
        raise ValueError("directed must be a bool")
    import math
    if not isinstance(damping, (int, float)) or isinstance(damping, bool):
        raise ValueError("damping must be between 0 and 1")
    try:
        damping_value = float(damping)
    except OverflowError as exc:
        raise ValueError("damping must be between 0 and 1") from exc
    if not 0.0 <= damping_value <= 1.0:
        raise ValueError("damping must be between 0 and 1")
    if not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter <= 0:
        raise ValueError("max_iter must be a positive integer")
    if not isinstance(tol, (int, float)) or isinstance(tol, bool):
        raise ValueError("tol must be positive and finite")
    try:
        tol_value = float(tol)
    except OverflowError as exc:
        raise ValueError("tol must be positive and finite") from exc
    if not math.isfinite(tol_value) or tol_value <= 0.0:
        raise ValueError("tol must be positive and finite")
    backends = {"auto", "graphblas", "scipy", "igraph", "cugraph"}
    if backend not in backends:
        raise ValueError(f"backend must be one of {sorted(backends)}, got {backend!r}")

    resolved_engine = resolve_engine(EngineAbstract.AUTO, self)
    effective_weights = weights if weights is not None else self._edge_weight
    if backend == "auto" and resolved_engine == Engine.CUDF:
        backend = "cugraph"
    elif backend == "auto":
        backend = "auto-cpu"

    if backend == "cugraph":
        try:
            import cugraph  # noqa: F401
        except ImportError as exc:
            raise ImportError("backend='cugraph' requires RAPIDS cuGraph and cuDF") from exc
        cugraph_graph = _cugraph_pagerank_input(self, effective_weights)
        return cugraph_graph.compute_cugraph(
            "pagerank",
            out_col=out_col,
            directed=directed,
            params={"alpha": damping_value, "max_iter": max_iter, "tol": tol_value},
        )

    if backend == "graphblas":
        try:
            from importlib import import_module
            import_module("graphblas")
        except ImportError as exc:
            raise ImportError("backend='graphblas' requires python-graphblas") from exc

    params = {"weights": effective_weights, "damping": damping_value}
    _, working, row_vids, pairs, weight_values = _igraph_graph_for_algorithm(
        self, directed=directed, use_vids=False, params=params, build_graph=False
    )
    if backend in {"auto-cpu", "graphblas"}:
        scores = _graphblas_pagerank(
            pairs, weight_values, len(working._nodes), directed, float(damping), max_iter, float(tol)
        )
        if scores is not None:
            return _attach_pagerank_result(
                working, scores, row_vids, out_col, self._nodes, self._edges
            )
        if backend == "graphblas":
            raise ValueError("GraphBLAS PageRank cannot handle these weights; use backend='igraph'")

    if backend in {"auto-cpu", "scipy"}:
        scores = _scipy_pagerank(
            pairs, weight_values, len(working._nodes), {"damping": damping_value}, directed,
            max_iter=max_iter, tol=tol_value,
        )
        if scores is not None:
            return _attach_pagerank_result(
                working, scores, row_vids, out_col, self._nodes, self._edges
            )
        if backend == "scipy":
            try:
                import scipy  # noqa: F401
            except ImportError as exc:
                raise ImportError("backend='scipy' requires SciPy") from exc
            raise ValueError("SciPy PageRank cannot handle these weights; use backend='igraph'")

    if backend == "scipy":
        raise ValueError("SciPy PageRank cannot handle these weights; use backend='igraph'")
    if backend in {"igraph", "auto-cpu"}:
        try:
            import igraph
        except ImportError as exc:
            raise ImportError("backend='igraph' requires python-igraph") from exc
        igraph_params = {"weights": effective_weights, "damping": damping_value}
        if max_iter != 100 or tol_value != 1e-6:
            arpack_options = igraph.ARPACKOptions()
            arpack_options.maxiter = max_iter
            arpack_options.tol = tol_value
            igraph_params.update(implementation="arpack", arpack_options=arpack_options)
        return self.compute_igraph(
            "pagerank", out_col=out_col, directed=directed, params=igraph_params
        )
    raise AssertionError(f"Unhandled PageRank backend: {backend}")


def _call_igraph_method(
    graph: "igraph.Graph", method_name: str, params: Mapping[str, object]
) -> Union[List[object], "igraph.Graph", "igraph.clustering.VertexClustering", "igraph.clustering.VertexDendrogram"]:
    from operator import methodcaller

    return methodcaller(method_name, **params)(graph)


compute_algs: List[str] = [
    'articulation_points',
    'authority_score',
    'betweenness',
    'bibcoupling',
    #'biconnected_components',
    #'bipartite_projection',
    'harmonic_centrality',
    'closeness',
    'clusters',
    'cocitation',
    'community_edge_betweenness',
    'community_fastgreedy',
    'community_infomap',
    'community_label_propagation',
    #'community_leading_eigenvector_naive',  # in docs but not in code?
    'community_leading_eigenvector',
    'community_leiden',
    'community_multilevel',
    'community_optimal_modularity',
    'community_spinglass',
    'community_walktrap',
    'constraint',
    'coreness',
    'gomory_hu_tree',
    'harmonic_centrality',
    'hub_score',
    'eccentricity',
    'eigenvector_centrality',
    'k_core',
    #'modularity',
    'pagerank',
    'personalized_pagerank',
    'spanning_tree'
]

def compute_igraph(
    self: Plottable,
    alg: str,
    out_col: Optional[str] = None,
    directed: Optional[bool] = None,
    use_vids=False,
    params: dict = {},
    stringify_rich_types=True
) -> Plottable:
    """Enrich or replace graph using igraph methods

    igraph is a CPU-only library. cuDF DataFrames are automatically converted to pandas
    before calling igraph, and the result is converted back. Polars frames (eager or lazy)
    also run on pandas and come back as eager Polars frames with their identifier dtypes.
    For a GPU-native alternative, see :meth:`compute_cugraph`.

    :param alg: Name of an igraph.Graph method like `pagerank`
    :type alg: str

    :param out_col: For algorithms that generate a node attribute column, `out_col` is the desired output column name. When `None`, use the algorithm's name. (default None)
    :type out_col: Optional[str]

    :param directed: During the to_igraph conversion, whether to be directed. If None, try directed and then undirected. (default None)
    :type directed: Optional[bool]

    :param use_vids: During the to_igraph conversion, whether to interpret IDs as igraph vertex IDs (non-negative integers) or arbitrary values (False, default)
    :type use_vids: bool

    :param params: Any named parameters to pass to the underlying igraph method
    :type params: dict

    :param stringify_rich_types: When rich types like igraph.Graph are returned, which may be problematic for downstream rendering, coerce them to strings
    :type stringify_rich_types: bool 

    :returns: Plotter
    :rtype: Plotter

    **Example: Pagerank**
        ::

            import graphistry, pandas as pd
            edges = pd.DataFrame({'s': ['a','b','c','d'], 'd': ['c','c','e','e']})
            g = graphistry.edges(edges, 's', 'd').materialize_nodes()
            g2 = g.compute_igraph('pagerank')
            assert 'pagerank' in g2._nodes.columns

    **Example: Pagerank with custom name**
        ::

            import graphistry, pandas as pd
            edges = pd.DataFrame({'s': ['a','b','c','d'], 'd': ['c','c','e','e']})
            g = graphistry.edges(edges, 's', 'd').materialize_nodes()
            g2 = g.compute_igraph('pagerank', out_col='my_pr')
            assert 'my_pr' in g2._nodes.columns

    **Example: Pagerank on an undirected**
        ::

            import graphistry, pandas as pd
            edges = pd.DataFrame({'s': ['a','b','c','d'], 'd': ['c','c','e','e']})
            g = graphistry.edges(edges, 's', 'd').materialize_nodes()
            g2 = g.compute_igraph('pagerank', directed=False)
            assert 'pagerank' in g2._nodes.columns

    **Example: Pagerank with custom parameters**
        ::

                import graphistry, pandas as pd
                edges = pd.DataFrame({'s': ['a','b','c','d'], 'd': ['c','c','e','e']})
                g = graphistry.edges(edges, 's', 'd').materialize_nodes()
                g2 = g.compute_igraph('pagerank', params={'damping': 0.85})
                assert 'pagerank' in g2._nodes.columns

    **Example: Personalized Pagerank**
        ::

            import graphistry, pandas as pd
            edges = pd.DataFrame({'s': ['a','b','c','d'], 'd': ['c','c','e','e']})
            g = graphistry.edges(edges, 's', 'd').materialize_nodes()
            g2 = g.compute_igraph('personalized_pagerank')
            assert 'personalized_pagerank' in g2._nodes.columns

    """

    import igraph

    if alg not in compute_algs:
        raise ValueError(f'Unexpected parameter alg "{alg}" does not correspond to a known igraph graph.*() algorithm like "pagerank"')

    if out_col is None:
        out_col = alg

    original_nodes = self._nodes
    original_edges = self._edges

    graph_result_methods = {"spanning_tree", "gomory_hu_tree"}
    if alg in graph_result_methods:
        ig = self.to_igraph(directed=True if directed is None else directed, use_vids=use_vids)
        try:
            out = _call_igraph_method(ig, alg, params)
        except NotImplementedError:
            if directed is not None:
                raise
            ig = self.to_igraph(directed=False, use_vids=use_vids)
            out = _call_igraph_method(ig, alg, params)
        return restore_engine(from_igraph(self, out), original_nodes, original_edges)

    try:
        ig, working, row_vids, pairs, weight_values = _igraph_graph_for_algorithm(
            self, directed=True if directed is None else directed, use_vids=use_vids, params=params
        )
        assert ig is not None
        out = _call_igraph_method(ig, alg, params)
    except NotImplementedError:
        if directed is not None:
            raise
        ig, working, row_vids, pairs, weight_values = _igraph_graph_for_algorithm(self, directed=False, use_vids=use_vids, params=params)
        assert ig is not None
        out = _call_igraph_method(ig, alg, params)

    if isinstance(out, igraph.Graph):
        # Preserve graph attributes for graph-returning methods.
        full_ig = self.to_igraph(directed=True if directed is None else directed, use_vids=use_vids)
        full_out = _call_igraph_method(full_ig, alg, params)
        return restore_engine(from_igraph(self, full_out), original_nodes, original_edges)

    if isinstance(out, igraph.clustering.VertexClustering):
        result_values = out.membership
    elif isinstance(out, igraph.clustering.VertexDendrogram):
        result_values = out.as_clustering().membership
    elif isinstance(out, list) and working._nodes is None:
        raise ValueError("No g._nodes table found; use .bind(), .nodes(), .materialize_nodes()")
    elif alg == 'articulation_points':
        if not isinstance(out, list):
            raise RuntimeError(f'Unexpected articulation point output type "{type(out)}"')
        result_values = [0] * len(ig.vs)
        for i in out:
            if not isinstance(i, int):
                raise RuntimeError(f'Unexpected articulation point value type "{type(i)}"')
            result_values[i] = 1
    elif isinstance(out, list) and len(out) == len(working._nodes):
        if stringify_rich_types and len(out) > 0 and all((isinstance(c, igraph.Graph) for c in out)):
            result_values = [str(c) for c in out]
        else:
            result_values = out
    else:
        xtra = f" (element 0 type: {type(out[0])})" if isinstance(out, list) and out else ""
        raise RuntimeError(f'Unexpected output type "{type(out)}"{xtra}; should be VertexClustering, VertexDendrogram, Graph, or list_<|V|>')

    # Map explicit dense VIDs or default row-order VIDs back to node rows.
    result_in_row_order = [result_values[int(vid)] for vid in row_vids]
    enriched = _attach_igraph_node_values(working, result_in_row_order, out_col)
    return restore_engine(enriched, original_nodes, original_edges)


layout_algs: List[str] = [
    'auto', 'automatic',
    'bipartite',
    'circle', 'circular',
    #'connected_components',
    'dh', 'davidson_harel',
    'drl',
    'drl_3d',
    'fr', 'fruchterman_reingold',
    'fr_3d', 'fr3d', 'fruchterman_reingold_3d',
    'grid',
    'grid_3d',
    'graphopt',
    'kk', 'kamada_kawai',
    'kk_3d', 'kk3d', 'kamada_kawai_3d',
    'lgl', 'large', 'large_graph',
    'mds',
    'random', 'random_3d',
    'rt', 'tree', 'reingold_tilford',
    'rt_circular', 'reingold_tilford_circular',
    'sphere', 'spherical', 'circle_3d', 'circular_3d',
    'star',
    'sugiyama',
    #'umap'
]

def layout_igraph(
    self: Plottable,
    layout: str,
    directed: Optional[bool] = None,
    use_vids: bool = False,
    bind_position: bool = True,
    x_out_col: str = 'x',
    y_out_col: str = 'y',
    play: Optional[int] = 0,
    params: dict = {}
) -> Plottable:
    """Compute graph layout using igraph algorithm. For a list of layouts, see layout_algs or igraph documentation.

    igraph is a CPU-only library. cuDF DataFrames are automatically converted to pandas
    before calling igraph, and the result is converted back. For a GPU-native alternative,
    see :meth:`layout_cugraph`.

    :param layout: Name of an igraph.Graph.layout method like `sugiyama`
    :type layout: str

    :param directed: During the to_igraph conversion, whether to be directed. If None, try directed and then undirected. (default None)
    :type directed: Optional[bool]

    :param use_vids: Whether to use igraph vertex ids (non-negative integers) or arbitary node ids (False, default)
    :type use_vids: bool

    :param bind_position: Whether to call bind(point_x=, point_y=) (default True)
    :type bind_position: bool

    :param x_out_col: Attribute to write x position to. (default 'x')
    :type x_out_col: str

    :param y_out_col: Attribute to write x position to. (default 'y')
    :type y_out_col: str

    :param play: If defined, set settings(url_params={'play': play}). (default 0)
    :type play: Optional[str]

    :param params: Any named parameters to pass to the underlying igraph method
    :type params: dict

    :returns: Plotter
    :rtype: Plotter

    **Example: Sugiyama layout**
        ::

            import graphistry, pandas as pd
            edges = pd.DataFrame({'s': ['a','b','c','d'], 'd': ['b','c','d','e']})
            g = graphistry.edges(edges, 's', 'd')
            g2 = g.layout_igraph('sugiyama')
            assert 'x' in g2._nodes
            g2.plot()

    **Example: Change which column names are generated**
        ::

            import graphistry, pandas as pd
            edges = pd.DataFrame({'s': ['a','b','c','d'], 'd': ['b','c','d','e']})
            g = graphistry.edges(edges, 's', 'd')
            g2 = g.layout_igraph('sugiyama', x_out_col='my_x', y_out_col='my_y')
            assert 'my_x' in g2._nodes
            assert g2._point_x == 'my_x'
            g2.plot()

    **Example: Pass parameters to layout methods - Sort nodes by degree**
        ::
        
            import graphistry, pandas as pd
            edges = pd.DataFrame({'s': ['a','b','c','d'], 'd': ['b','c','d','e']})
            g = graphistry.edges(edges, 's', 'd')
            g2 = g.get_degrees()
            assert 'degree' in g._nodes.columns
            g3 = g.layout_igraph('sugiyama', params={'layers': 'degree'})
            g3.plot()
    """

    original_nodes = self._nodes
    original_edges = self._edges

    try:
        ig, working, row_vids, pairs, weight_values = _igraph_graph_for_algorithm(
            self, directed=True if directed is None else directed, use_vids=use_vids, params=params
        )
        assert ig is not None
        coordinates = ig.layout(layout, **params).coords
    except NotImplementedError:
        if directed is not None:
            raise
        ig, working, row_vids, pairs, weight_values = _igraph_graph_for_algorithm(self, directed=False, use_vids=use_vids, params=params)
        assert ig is not None
        coordinates = ig.layout(layout, **params).coords

    coordinates = [coordinates[int(vid)] for vid in row_vids]
    x_values = [point[0] for point in coordinates]
    y_values = [point[1] for point in coordinates]
    g2 = _attach_igraph_node_columns(working, {x_out_col: x_values, y_out_col: y_values})
    if bind_position:
        g2 = g2.bind(point_x=x_out_col, point_y=y_out_col)
    if play is not None:
        g2 = g2.layout_settings(play=play)
    return restore_engine(g2, original_nodes, original_edges)
