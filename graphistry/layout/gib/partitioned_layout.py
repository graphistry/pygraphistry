from typing import Any, Callable, Dict, Optional, Set, Union
import numpy as np, pandas as pd
from timeit import default_timer as timer

from graphistry.Engine import Engine, df_concat, df_cons
from graphistry.Plottable import Plottable
from graphistry.util import setup_logger

from .layout_bulk import layout_bulk_mode
from .layout_non_bulk import layout_non_bulk_mode


logger = setup_logger(__name__)


def _reserve_column(columns: Set[str], preferred: str) -> str:
    name = preferred
    if name in columns:
        name = f'_gib_{preferred}'
        suffix = 1
        while name in columns:
            name = f'_gib_{preferred}_{suffix}'
            suffix += 1
    columns.add(name)
    return name


#TODO layout engine may be diff from base engine!
def partitioned_layout(
    self: Plottable,
    partition_offsets: Dict[str, Dict[int, float]],
    layout_alg: Optional[Union[str, Callable[[Plottable], Plottable]]] = None,
    layout_params: Optional[Dict[str, Any]] = None,
    partition_key='partition',
    bulk_mode: bool = True,
    engine: Engine = Engine.PANDAS,
) -> Plottable:
    """    
    :param partition_offsets: {'dx', 'dy', 'x', 'y'} => <partition> => float
    :type partition_offsets: Dict[str, Dict[int, float]]
    :param layout_alg: Layout algorithm used to position nodes within each partition. When
        None, the default depends on ``bulk_mode``: under ``bulk_mode=True`` (the default)
        both CPU and GPU use fa2_layout; under ``bulk_mode=False`` CPU uses igraph ``fr``
        and GPU uses cugraph ``force_atlas2``.
    :type layout_alg: Optional[Union[str, Callable[[Plottable], Plottable]]]
    :param layout_params: Parameters for the layout algorithm
    :type layout_params: Optional[Dict[str, Any]]
    :param partition_key: Name of the existing node column holding the partition id; must
        already be present on the node table. Defaults to the literal ``'partition'``.
    :type partition_key: str
    :param bulk_mode: Whether to apply layout in bulk mode
    :type bulk_mode: bool
    :param engine: The engine being used (Pandas or CUDF)
    :type engine: Engine

    :return: The resulting Plottable object with positioned nodes
    """
    start = timer()

    node_partitions = []
    # edgeless_partitions = None

    used_columns = set(self._nodes.columns)
    degree = _reserve_column(used_columns, 'degree')
    degree_in = _reserve_column(used_columns, 'degree_in')
    degree_out = _reserve_column(used_columns, 'degree_out')
    id_count = _reserve_column(used_columns, 'id_count')
    degree_max = _reserve_column(used_columns, 'degree_max')
    g_degrees = self.get_degrees(col=degree, degree_in=degree_in, degree_out=degree_out)

    # | partition , id_count, degree_max |
    node_splits_info = (
        g_degrees._nodes[[self._node, degree, partition_key]]
        .groupby(partition_key).agg({
            g_degrees._node: 'count',
            degree: 'max'
        })
        .rename(columns={g_degrees._node: id_count, degree: degree_max})
        .reset_index()
    )

    singleton_nodes = (
        node_splits_info[node_splits_info[id_count] == 1][[partition_key]]
        .merge(g_degrees._nodes, on=partition_key, how='left')
    )
    remaining = node_splits_info[node_splits_info[id_count] > 1]

    pair_nodes = (
        node_splits_info[node_splits_info[id_count] == 2][[partition_key]]
        .merge(g_degrees._nodes, on=partition_key, how='left')
    )
    pre_n = len(remaining)
    remaining = remaining[remaining[id_count] > 2]
    logger.debug('pruned pairs: %s -> %s', pre_n, len(remaining))

    #incomplete: misses groups that have only out-of-group edges!
    edgeless_nodes = (
        remaining[remaining[degree_max] == 0][[partition_key]]
        .merge(g_degrees._nodes, on=partition_key, how='left')
    )
    remaining = remaining[remaining[degree_max] > 0]

    #nodes = g_degrees
    nodes = g_degrees._nodes.merge(
        node_splits_info[[partition_key, id_count, degree_max]],
        on=partition_key,
        how='left'
    )
    end_stats = timer()
    logger.debug('partition stats: %s s', end_stats - start)

    self_selfless = self.edges(
        self._edges[
            self._edges[self._source] != self._edges[self._destination]
        ]
    )

    if engine == Engine.CUDF and self_selfless._edge_weight is None:
        self_selfless = (
            self_selfless.edges(
                self_selfless._edges.assign(weight=1.)
            ).bind(edge_weight='weight')
        )

    if bulk_mode:
        combined_nodes = layout_bulk_mode(self, nodes, partition_key, layout_alg, layout_params, engine)
        node_partitions.append(combined_nodes)
    else:
        node_partitions, s_layout, s_keep, s_layout_by_size = layout_non_bulk_mode(
            self, node_partitions, remaining, partition_key, layout_alg, layout_params, engine, self_selfless
        )

    end_communities = timer()  # Define end_communities here to track layout time
    logger.debug('part_layout time: %s s', end_communities - start)

    # small-partition fallbacks only apply to non-bulk mode; bulk already positions every node
    if not bulk_mode and len(singleton_nodes) > 0:
        logger.debug('# SINGLETONS: %s', len(singleton_nodes))
        start_sing = timer()
        singletons = singleton_nodes.assign(
            x=0.5,
            y=0.5,
            type='singleton'
        )
        node_partitions.append(singletons)
        end_sing = timer()
        logger.debug('singleton groups (%s): %s s', len(singletons), end_sing - start_sing)

    if not bulk_mode and len(pair_nodes) > 0:
        logger.debug('# PAIRS: %s', len(pair_nodes))
        start_pair = timer()
        pair_positions = pair_nodes.groupby(partition_key).cumcount()
        pairs = pair_nodes.assign(
            x = 0.33 + (pair_positions % 2) * 0.33,
            y = 0.33 + (pair_positions % 2) * 0.33
        )
        node_partitions.append(pairs)
        end_pair = timer()
        logger.debug('pairs groups (%s): %s s', len(pairs), end_pair - start_pair)

    #FIXME: how to make safe?
    if not bulk_mode and len(edgeless_nodes) > 0:
        logger.debug('# EDGELESS: %s', len(edgeless_nodes))
        start_e = timer()
        edgeless = edgeless_nodes
        # FIXME: Sorted grid vs random
        if engine == Engine.PANDAS:
            edgeless['x'] = pd.Series(np.random.default_rng().uniform(0., 1., size=len(edgeless)), dtype='float32')
            edgeless['y'] = pd.Series(np.random.default_rng().uniform(0., 1., size=len(edgeless)), dtype='float32')
        elif engine == Engine.CUDF:
            import cudf, cupy as cp
            edgeless['x'] = cudf.Series(cp.random.rand(len(edgeless), dtype=cp.float32))
            edgeless['y'] = cudf.Series(cp.random.rand(len(edgeless), dtype=cp.float32))
        else:
            raise ValueError('Unknown engine, expected Pandas or CuDF')
        edgeless['type'] = 'singleton'
        node_partitions.append(edgeless)
        end_e = timer()
        logger.debug('edgeless-community (%s): %s s', len(edgeless), end_e - start_e)

    combined_nodes = df_concat(engine)(node_partitions, ignore_index=True, sort=False)
    # FA unnconnected nodes, though circle would autoplace
    for axis in ['x', 'y']:
        na_count = combined_nodes[axis].isna().sum()
        if na_count > 0:
            logger.debug('filling layout-returned NAs as random: %s %ss', na_count, axis)
            fill = df_cons(engine)({
                axis: np.random.default_rng().uniform(0., 1., size=len(combined_nodes)).astype('float32')
            })[axis]
            combined_nodes[axis] = combined_nodes[axis].fillna(fill)

    groups = combined_nodes.groupby(partition_key)
    x_min = groups['x'].transform('min')
    y_min = groups['y'].transform('min')
    dx = (groups['x'].transform('max') - x_min).clip(lower=1)
    dy = (groups['y'].transform('max') - y_min).clip(lower=1)
    normalized_nodes = combined_nodes.copy()
    normalized_nodes['x'] = (combined_nodes['x'] - x_min) / dx
    normalized_nodes['y'] = (combined_nodes['y'] - y_min) / dy
    g_locally_positioned = self.nodes(normalized_nodes)

    # Vectorized global transform: merge treemap offsets once
    # Join only the partition key so user columns cannot collide with offsets.
    offset_columns = {partition_key}
    offset_names = {
        col: _reserve_column(offset_columns, f'o{col}')
        for col in ('x', 'y', 'dx', 'dy')
    }
    offsets_df = df_cons(engine)(partition_offsets)  # index=partition_id, cols: x y dx dy
    offsets_df = offsets_df.rename(columns=offset_names)
    local_nodes = g_locally_positioned._nodes
    local_with_offsets = local_nodes[[partition_key]].merge(
        offsets_df[list(offset_names.values())],
        left_on=partition_key,
        right_index=True,
        how='left',
    )
    global_nodes = local_nodes.copy()
    global_nodes['x'] = local_nodes['x'] * local_with_offsets[offset_names['dx']] + local_with_offsets[offset_names['x']]
    global_nodes['y'] = local_nodes['y'] * local_with_offsets[offset_names['dy']] + local_with_offsets[offset_names['y']]
    global_nodes['y'] = -global_nodes['y']
    temporary_degrees = [
        name for name, default in ((degree, 'degree'), (degree_in, 'degree_in'), (degree_out, 'degree_out'))
        if name != default and name in global_nodes.columns
    ]
    if temporary_degrees:
        global_nodes = global_nodes.drop(columns=temporary_degrees)
    g_globally_positioned = g_locally_positioned.nodes(global_nodes)
    g_globally_positioned._edge_weight = self._edge_weight
    end = timer()
    logger.debug('part_layout postproc: %s s', end - end_communities)
    logger.debug('partitioned_layout total: %s s', end - start)
    return g_globally_positioned
