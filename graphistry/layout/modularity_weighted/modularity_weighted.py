from typing import Any, Dict, Literal, Optional
import pandas as pd

from graphistry.compute.typing import DataFrameT, SeriesT
from graphistry.Engine import Engine, EngineAbstract, resolve_input_engine, safe_merge
from graphistry.Plottable import Plottable


def _endpoint_communities(endpoints: SeriesT, lookup: DataFrameT, side: str) -> SeriesT:
    nodes = lookup['node']
    kinds = {endpoints.dtype.kind, nodes.dtype.kind}
    signed = nodes if nodes.dtype.kind == 'i' else endpoints
    if (
        kinds == {'i', 'u'}
        and nodes.dtype in ('int64', 'uint64') and endpoints.dtype in ('int64', 'uint64')
        and len(signed) > 0 and signed.min() >= 0
    ):
        # Every nonnegative int64 fits in uint64, including IDs above float64 precision.
        if isinstance(endpoints, pd.Series) and isinstance(nodes, pd.Series):
            positions = pd.Index(nodes.to_numpy(dtype='uint64')).get_indexer(endpoints.to_numpy(dtype='uint64'))
        else:
            return _uint64_endpoint_communities(endpoints, lookup, side)
    elif len(kinds) == 2 and kinds <= {'i', 'u', 'f'}:
        # Mixed signed/unsigned or integer/float joins can round IDs above 2**53.
        node_keys = nodes.tolist() if isinstance(nodes, pd.Series) else nodes.to_arrow().to_pylist()
        edge_keys = endpoints.tolist() if isinstance(endpoints, pd.Series) else endpoints.to_arrow().to_pylist()
        positions = pd.Index(node_keys, dtype=object).get_indexer(pd.Index(edge_keys, dtype=object))
    elif isinstance(endpoints, pd.Series):
        positions = pd.Index(nodes).get_indexer(endpoints)
    else:
        return _gpu_endpoint_communities(endpoints, lookup, side)
    if (positions < 0).any():
        key = endpoints.iloc[positions.argmin()]
        raise ValueError(f'modularity_weighted_layout: {side} endpoint {key!r} is missing from nodes')
    labels = lookup['community'].iloc[positions]
    labels.index = endpoints.index
    return labels


def _uint64_endpoint_communities(endpoints: SeriesT, lookup: DataFrameT, side: str) -> SeriesT:
    """Join nonnegative int64/uint64 keys as uint64 on the frame's own engine, without a host copy."""
    keys = endpoints.astype('uint64')
    return _gpu_endpoint_communities(
        keys, lookup.assign(node=lookup['node'].astype('uint64')), side
    )


def _gpu_endpoint_communities(endpoints: SeriesT, lookup: DataFrameT, side: str) -> SeriesT:
    keys = endpoints.reset_index(drop=True).to_frame('endpoint').reset_index()
    matched = safe_merge(keys, lookup, left_on='endpoint', right_on='node', how='left')
    missing = matched['node'].isna()
    if missing.any():
        key = matched['endpoint'][missing].iloc[0]
        raise ValueError(f'modularity_weighted_layout: {side} endpoint {key!r} is missing from nodes')
    if len(matched) != len(endpoints):
        raise ValueError(f'modularity_weighted_layout: ambiguous {side} endpoint')
    # cuDF joins may reorder rows, and the original edge index can contain duplicates.
    matched = matched.sort_values('index')
    labels = matched['community']
    labels.index = endpoints.index
    return labels


def modularity_weighted_layout(
  g: Plottable,
  community_col: Optional[str] = None,
  community_alg: Optional[str] = None,
  community_params: Optional[Dict[str, Any]] = None,
  same_community_weight: float = 2.0,
  cross_community_weight: float = 0.3,
  edge_influence: float = 2.0,
  engine: EngineAbstract = EngineAbstract.AUTO
) -> Plottable:
    """

    Compute a modularity-weighted layout, where edges are weighted based on whether they connect nodes in the same community or different communities.

    Computes the community if not provided, including with GPU acceleration, using Louvain

    :param g: input graph
    :param community_col: column in nodes with community labels
    :param community_alg: community detection algorithm, e.g., 'louvain' or 'community_multilevel'
    :param community_params: parameters for community detection algorithm
    :param same_community_weight: weight for edges connecting nodes in the same community
    :param cross_community_weight: weight for edges connecting nodes in different communities
    :param edge_influence: influence of edge weights on layout
    :param engine: graph engine, e.g., 'pandas', 'cudf', 'auto'. CPU uses igraph algorithms, and GPU, cugraph
    :return: graph with layout settings and updated ``weight`` and ``same_community`` edge columns
    :raises ValueError: if node IDs are null or duplicated, an endpoint is missing from the nodes,
        or an output column would overwrite an endpoint or edge ID
 
    **Example: Basic**

        ::

            g = g.modularity_weighted_layout()
            g.plot()

    **Example: Use existing community labels**
    
            ::
    
                assert 'my_community' in g._nodes.columns
                g = g.modularity_weighted_layout(community_col='my_community')
                g.plot()

    **Example: Use GPU-accelerated Louvain algorithm**

        ::

            g = g.modularity_weighted_layout(community_alg='louvain', engine='cudf')
            g = g.modularity_weighted_layout(community_alg='community_multilevel', engine='pandas')

                
    **Example: Use custom layout settings**

        ::

            g = g.modularity_weighted_layout(
                community_col='community',
                same_community_weight=2.0,
                cross_community_weight=0.3,
                edge_influence=2.0
            )
            g.plot()

    """
    assert g._edges is not None, 'Expected edges to be set'
    for output in ('weight', 'same_community'):
        if output in (g._source, g._destination, g._edge):
            raise ValueError(f'{output!r} cannot overwrite an edge endpoint or edge ID')
    if community_col is None:
        g = g.materialize_nodes()
        engine_concrete = resolve_input_engine(engine, g)
        if community_alg is None:
            if engine_concrete == Engine.PANDAS:
                community_alg = 'community_multilevel'
            else:
                community_alg = 'louvain'
            if community_params is None:
                community_params = {'directed': False}
        community_params = community_params or {}
        if engine_concrete == Engine.PANDAS:
            g = g.compute_igraph(community_alg, **community_params)
        elif engine_concrete == Engine.CUDF:
            import cudf
            if not isinstance(g._edges, cudf.DataFrame):
                assert isinstance(g._edges, pd.DataFrame), f'Expected edges to be cudf or pandas, got: {type(g._edges)}'
                g = g.edges(cudf.DataFrame(g._edges))
            g = g.compute_cugraph(community_alg, **community_params)
        else:
            raise ValueError(f'Unsupported engine: {engine}')
        community_col = community_alg
    else:
        assert community_col in g._nodes, f'Expected community column {community_col} in nodes, only available are {g._nodes.columns}'

    g = g.layout_settings(edge_influence=edge_influence)

    node_ids = g._nodes[g._node]
    if not node_ids.is_unique or node_ids.isna().any():
        raise ValueError('modularity_weighted_layout requires unique node IDs without nulls')
    lookup = node_ids.reset_index(drop=True).to_frame('node').assign(
        community=g._nodes[community_col].reset_index(drop=True)
    )
    source = _endpoint_communities(g._edges[g._source], lookup, 'source')
    destination = _endpoint_communities(g._edges[g._destination], lookup, 'destination')
    same_community = source == destination
    edges = g._edges.assign(
        weight=same_community.map({
            True: same_community_weight,
            False: cross_community_weight
        }),
        same_community=same_community
    )
    return g.edges(edges).bind(edge_weight='weight')
