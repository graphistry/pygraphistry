import math
from typing import Dict, List, Optional

from graphistry.Engine import Engine, is_cudf_series
from graphistry.compute.typing import SeriesT
from graphistry.Plottable import Plottable
from graphistry.util import setup_logger
logger = setup_logger(__name__)


def exact_partition_ids(keys: SeriesT) -> List[int]:
    """Partition ids as Python values, without rounding nullable integers through float"""
    if is_cudf_series(keys):
        keys = keys.to_pandas(nullable=keys.dtype.kind in 'iu')
    return keys.tolist()


def treemap(
    self: Plottable,
    x=0,
    y=0,
    w: Optional[float] = None,
    h: Optional[float] = None,
    partition_key='partition',
    engine: Engine = Engine.PANDAS
) -> Dict[str, Dict[int, float]]:
    """
    Group nodes by partition key and compute treemap cell positions
    Output dictionary format is prop_name -> partition id -> prop_value
    """
    from graphistry.layout.gib._squarify import normalize_sizes, squarify as squarify_rects
    from timeit import default_timer as timer
    start = timer()
    
    w = w or h
    h = h or w
    if w is None or h is None:
        w = math.sqrt(30 * len(self._nodes))
        h = w

    partitions_sorted_df = (
        self._nodes
            .groupby(partition_key, dropna=False).agg({self._node: 'count'})
            .sort_values(by=self._node, ascending=False)
    ).reset_index()

    sorted_box_sizes: List[int] = partitions_sorted_df[self._node].to_numpy().tolist()
    normalized: List[float] = normalize_sizes(sorted_box_sizes, w, h)
    # [ {'x', 'y', 'dx', 'dy'} ]
    rects: List[dict] = squarify_rects(normalized, x, y, w, h)

    props = ['x', 'y', 'dx', 'dy']
    # one object per id, so a NaN id is the same key in every prop dict
    partition_ids = exact_partition_ids(partitions_sorted_df[partition_key])
    propname_to_partition_to_prop = {
        prop: {p: rects[i][prop] for i, p in enumerate(partition_ids)}
        for prop in props
    }
    # propname_to_partition_to_prop.keys(), 'x ->', propname_to_partition_to_prop['x']

    end = timer()
    logger.debug('treemap: %s s', end - start)
    return propname_to_partition_to_prop
