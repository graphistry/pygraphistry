"""``(a {id})-[:T]->(b)-[:T]->(c) RETURN DISTINCT c.id ORDER BY it LIMIT k`` on a resident typed adjacency.

Same rows as the general path; any other query shape or graph state declines (``None``)."""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple, TypeVar, Union

import numpy as np

from graphistry.Engine import Engine
from graphistry.Plottable import Plottable
from graphistry.compute.ast import ASTCall, ASTEdge, ASTNode, ASTObject, serialize_binding_ops
from graphistry.compute.gfql.call.support import OrderKey, SelectItem
from graphistry.compute.gfql.index.api import (
    _record_indexed_traversal, get_index_policy, get_registry, record_fast_path_decision,
)
from graphistry.compute.gfql.index.bindings import (
    _hops_may_share_edges, _integer_index, _membership_seed_ids, _policy_is_active,
)
from graphistry.compute.gfql.index.cost import cost_gate_frac
from graphistry.compute.gfql.index.lookup import lookup_degree
from graphistry.compute.gfql.index.ordered_distinct import ordered_distinct_targets
from graphistry.compute.gfql.index.registry import (
    EDGE_OUT_ADJ, NODE_ID, AdjacencyIndex, NodeIdIndex, PartitionValue,
)
from graphistry.utils.json import JSONVal

from .bindings_select import rewrap_projected_polars

if TYPE_CHECKING:
    import polars as pl
    from graphistry.compute.typing import DataFrameT

MAX_SEEDS = 100_000
MAX_LIMIT = 10_000
_SUFFIX = ("rows", "select", "distinct", "order_by", "limit")
_FilterValue = TypeVar("_FilterValue")


@dataclass(frozen=True)
class _Shape:
    seed_filter: object
    edge_column: str
    edge_value: PartitionValue
    output: str
    limit: object
    items: List[SelectItem]


def _pair(value: Union[SelectItem, OrderKey]) -> Optional[Tuple[JSONVal, JSONVal]]:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return value[0], value[1]
    return None


def _unfiltered_node(op: ASTObject) -> bool:
    return isinstance(op, ASTNode) and op.query is None and not op.filter_dict


def _forward_typed_hop(op: ASTObject) -> Optional[Tuple[str, PartitionValue]]:
    if not (isinstance(op, ASTEdge) and op.is_simple_single_hop() and op.direction == "forward"):
        return None
    if any(value is not None for value in (
        op.source_node_match, op.destination_node_match,
        op.source_node_query, op.destination_node_query, op.edge_query,
    )):
        return None
    if op.prune_to_endpoints or op.include_zero_hop_seed or not op.edge_match or len(op.edge_match) != 1:
        return None
    column, value = next(iter(op.edge_match.items()))
    if not isinstance(column, str) or not isinstance(value, (str, int)) or isinstance(value, bool):
        return None
    return column, value


def _match_shape(middle: Sequence[ASTObject], suffix: Sequence[ASTObject], node_id: str) -> Optional[_Shape]:
    """The pattern and suffix this route answers; None is a different query, so nothing is recorded."""
    calls = [op for op in suffix if isinstance(op, ASTCall)]
    if len(middle) != 5 or len(suffix) != 5 or len(calls) != 5 or tuple(c.function for c in calls) != _SUFFIX:
        return None
    rows, select, distinct, order_by, limit = (call.params for call in calls)
    if set(rows) - {"table", "binding_ops", "attach_prop_columns"} or rows.get("table", "nodes") != "nodes":
        return None
    binding_ops = rows.get("binding_ops")
    if binding_ops is None:
        if all(op._name is None for op in middle):
            return None
    elif binding_ops != serialize_binding_ops(list(middle)):
        return None
    a, e1, b, e2, c = middle
    if not (isinstance(a, ASTNode) and a.query is None and a.filter_dict and set(a.filter_dict) == {node_id}):
        return None
    if not (_unfiltered_node(b) and _unfiltered_node(c)):
        return None
    first, second = _forward_typed_hop(e1), _forward_typed_hop(e2)
    if first is None or second is None or first != second or type(first[1]) is not type(second[1]):
        return None
    if set(select) != {"items"} or distinct or set(order_by) != {"keys"} or set(limit) != {"value"}:
        return None
    items, keys = select["items"], order_by["keys"]
    if not (isinstance(items, list) and len(items) == 1 and isinstance(keys, list) and len(keys) == 1):
        return None
    item, key = _pair(items[0]), _pair(keys[0])
    if item is None or key is None or c._name is None:
        return None
    output, expression = item
    if not isinstance(output, str) or expression != f"{c._name}.{node_id}" or key != (output, "asc"):
        return None
    return _Shape(a.filter_dict[node_id], first[0], first[1], output, limit["value"], items)


def _seed_ids(value: _FilterValue) -> Optional[List[int]]:
    """Integral ids of an equality or ``IN`` filter on the node id, else None."""
    if isinstance(value, Integral) and not isinstance(value, bool):
        return [int(value)]
    return _membership_seed_ids(value)


def _answer(
    g: Plottable, middle: Sequence[ASTObject], shape: _Shape, node_id: str,
    start_nodes: "Optional[DataFrameT]",
) -> "Tuple[Optional[pl.DataFrame], str]":
    """``(result table or None, reason)``."""
    import polars as pl

    if start_nodes is not None:
        return None, "start_nodes"
    if _policy_is_active():
        return None, "policy_active"
    policy = get_index_policy(g)
    if policy == "off":
        return None, "index_policy_off"
    seeds = _seed_ids(shape.seed_filter)
    if seeds is None or not 0 < len(seeds) <= MAX_SEEDS:
        return None, "seeds"
    limit = shape.limit
    if not isinstance(limit, int) or isinstance(limit, bool) or not 0 < limit <= MAX_LIMIT:
        return None, "limit"
    nodes, edges, src, dst = g._nodes, g._edges, g._source, g._destination
    if not isinstance(nodes, pl.DataFrame) or not isinstance(edges, pl.DataFrame) or src is None or dst is None:
        return None, "frames"
    names = [op._name for op in middle if op._name is not None]
    node_names = {op._name for op in middle[::2]}
    edge_names = {op._name for op in middle[1::2]}
    if (len(names) != len(set(names)) or set(names) & (set(nodes.columns) | set(edges.columns))
            or node_id in node_names or edge_names & {src, dst}):
        return None, "alias_column"
    registry = get_registry(g)
    node_index = registry.get_valid(NODE_ID, nodes, (node_id,), Engine.POLARS)
    typed = registry.get_typed_adjacency_valid(
        shape.edge_column, shape.edge_value, EDGE_OUT_ADJ, edges, src, dst, Engine.POLARS)
    if not isinstance(node_index, NodeIdIndex) or typed is None:
        return None, "index_missing"
    adjacency: AdjacencyIndex = typed
    dtype = nodes.schema[node_id]
    # _integer_index(node_index) also declines a node table with null ids
    if (dtype not in (pl.Int32, pl.Int64) or edges.schema[src] != dtype or edges.schema[dst] != dtype
            or not _integer_index(node_index) or not _integer_index(adjacency)):
        return None, "unsupported_dtype"

    ordinary = registry.get_valid(EDGE_OUT_ADJ, edges, (src, dst), Engine.POLARS)
    n_keys = max(adjacency.n_keys, ordinary.n_keys if isinstance(ordinary, AdjacencyIndex) else 0)
    key_limit = cost_gate_frac(Engine.POLARS, default=0.04) * n_keys
    gather_limit = cost_gate_frac(Engine.POLARS, default=0.06) * edges.height
    hops: List[Dict[str, object]] = []

    def admits(frontier: np.ndarray) -> bool:
        gather = lookup_degree(adjacency, frontier, np)
        hops.append({"hop": len(hops) + 1, "frontier_n": int(frontier.size), "gather_estimate": int(gather)})
        return policy == "force" or (frontier.size < key_limit and gather < gather_limit)

    key_dtype = node_index.keys_sorted.dtype
    bounds = np.iinfo(key_dtype)
    ids = np.asarray([seed for seed in seeds if bounds.min <= seed <= bounds.max], dtype=key_dtype)
    found = ordered_distinct_targets(
        adjacency, node_index.keys_sorted, ids, limit,
        share_edges=_hops_may_share_edges(middle), admits=admits)
    if found is None:
        return None, "cost_frontier"
    if not found.size:
        # a leading OPTIONAL MATCH has the same ops and owes a null row here; the general path supplies it
        return None, "empty_result"
    _record_indexed_traversal(
        seam="connected_bindings", engine=Engine.POLARS, served=True, reason="served",
        hop_count=2, public_seed_scan=False, hop_details=hops)
    return pl.DataFrame({shape.output: pl.Series(shape.output, found, dtype=dtype)}), "served"


def try_two_hop_distinct_polars(
    g: Plottable, middle: Sequence[ASTObject], suffix: Sequence[ASTObject],
    start_nodes: "Optional[DataFrameT]",
) -> Optional[Plottable]:
    """The finished result of the ordered-distinct two-hop, or None to take the general path."""
    from graphistry.compute.gfql.lazy import ExecutionTarget, active_target

    node_id = g._node
    if node_id is None or active_target() == ExecutionTarget.GPU:
        return None
    shape = _match_shape(middle, suffix, node_id)
    if shape is None:
        return None
    table, reason = _answer(g, middle, shape, node_id, start_nodes)
    record_fast_path_decision(
        path="connected_distinct_collapse", served=table is not None, reason=reason, engine="polars")
    if table is None:
        return None
    return rewrap_projected_polars(g, middle, table, shape.items)
