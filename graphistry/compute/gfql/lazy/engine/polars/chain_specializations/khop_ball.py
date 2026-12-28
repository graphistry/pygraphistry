"""Seeded two-hop neighbourhood on Polars CPU.

Serves ``[n({<node id>: is_in(seeds)}), e_undirected(hops=2), n()]`` with nothing named. The kept edge rows are those
with an end among the seeds or their neighbours; the kept node rows are their ends. Rows and columns are returned
unchanged, in input order. Any other request returns None, before any frame is filtered, and takes the general chain.
"""
from typing import TYPE_CHECKING, Optional, Sequence

from graphistry.Plottable import Plottable
from graphistry.compute.ast import ASTEdge, ASTNode, ASTObject
from graphistry.compute.predicates.is_in import IsIn

if TYPE_CHECKING:
    import polars as pl
    from graphistry.compute.typing import DataFrameT


def _admitted_seed_step(ops: Sequence[ASTObject]) -> Optional[ASTNode]:
    """The seed matcher when the request has the served shape."""
    if len(ops) != 3:
        return None
    first, edge, last = ops
    if not (isinstance(first, ASTNode) and isinstance(edge, ASTEdge) and isinstance(last, ASTNode)):
        return None
    if first._name is not None or edge._name is not None or last._name is not None:
        return None
    if first.query is not None or last.query is not None or last.filter_dict:
        return None
    if edge.direction != "undirected" or type(edge.hops) is not int or edge.hops != 2:
        return None
    if edge.to_fixed_point or edge.label_seeds or edge.include_zero_hop_seed or edge.prune_to_endpoints:
        return None
    if edge.relationship_scope or edge.edge_match or edge.source_node_match or edge.destination_node_match:
        return None
    if (edge.min_hops is not None or edge.max_hops is not None or edge.output_min_hops is not None
            or edge.output_max_hops is not None or edge.label_node_hops is not None or edge.label_edge_hops is not None):
        return None
    if edge.edge_query is not None or edge.source_node_query is not None or edge.destination_node_query is not None:
        return None
    return first


def try_khop_ball(g: Plottable, ops: Sequence[ASTObject], start_nodes: Optional["DataFrameT"] = None) -> Optional[Plottable]:
    """The two-hop neighbourhood of seed ids, or None to use the general chain."""
    import polars as pl

    from graphistry.compute.gfql.index import get_index_policy, get_registry
    from graphistry.compute.gfql.index.api import record_fast_path_decision
    from graphistry.compute.gfql.lazy import ExecutionTarget, active_target

    from graphistry.compute.gfql.lazy.engine.polars.chain import _exec
    from graphistry.compute.gfql.lazy.engine.polars.membership import is_in_ids

    first = _admitted_seed_step(ops)
    if first is None or start_nodes is not None or active_target() == ExecutionTarget.GPU:
        return None
    if not get_registry(g).is_empty() or get_index_policy(g) == "force":
        return None  # a resident index owns its own route and trace
    node, src, dst, nodes, edges = g._node, g._source, g._destination, g._nodes, g._edges
    if node is None or src is None or dst is None or g._edge is not None:
        return None  # with a bound edge id the general chain selects edges by that id
    if src == dst or node in (src, dst):
        return None
    filters = first.filter_dict or {}
    if set(filters) != {node} or not isinstance(filters[node], IsIn):
        return None
    if not isinstance(nodes, pl.DataFrame) or not isinstance(edges, pl.DataFrame):
        return None
    if node not in nodes.columns or src not in edges.columns or dst not in edges.columns:
        return None
    if "__gfql_edge_index__" in edges.columns:
        return None  # Preserve the general chain's reserved-column check.
    dtype = nodes.schema[node]
    if not dtype.is_integer() or edges.schema[src] != dtype or edges.schema[dst] != dtype:
        return None
    ids = nodes.get_column(node)
    if ids.null_count() or ids.n_unique() != nodes.height:
        return None

    def touching(frontier: "pl.Series") -> "pl.DataFrame":
        return edges.filter(is_in_ids(pl.col(src), frontier) | is_in_ids(pl.col(dst), frontier))

    def ends_of(frame: "pl.DataFrame") -> "pl.Series":
        return pl.concat([frame.get_column(src), frame.get_column(dst).alias(src)]).unique()

    def known(values: "pl.Series") -> "pl.Series":
        return values.to_frame("id").filter(is_in_ids(pl.col("id"), ids)).to_series()

    seeds = _exec(first, g, None, None)._nodes.get_column(node).unique()
    near = pl.concat([seeds, known(ends_of(touching(seeds))).alias(seeds.name)]).unique()
    kept = touching(near)
    ends = ends_of(kept)
    if ends.null_count() or ends.len() != known(ends).len():  # rows naming a missing or null node
        kept = kept.filter(is_in_ids(pl.col(src), ids) & is_in_ids(pl.col(dst), ids))
        ends = ends_of(kept)
    record_fast_path_decision(path="two_hop_ball", served=True, reason="seeded undirected two-hop", engine="polars")
    return g.nodes(nodes.filter(is_in_ids(pl.col(node), ends)), node).edges(kept, src, dst)
