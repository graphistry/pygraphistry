"""Shape admission for the polars chain specializations: the plain single-hop branches and
the seeded lane. The dispatcher and the tests consult the same predicates."""

from typing import Literal, Optional, Sequence, Tuple

from graphistry.compute.typing import DataFrameT

from graphistry.compute.ast import ASTObject, ASTNode, ASTEdge


PolarsPlainSingleHopShape = Literal["seeded-index", "skip-combine", "undirected-seeded"]


def _plain_node(op: ASTObject) -> bool:
    return isinstance(op, ASTNode) and op._name is None and op.query is None


def _plain_edge(op: ASTObject) -> bool:
    return (isinstance(op, ASTEdge) and op.is_simple_single_hop()
            and op.edge_match is None and op.source_node_match is None
            and op.destination_node_match is None and op._name is None
            and op.source_node_query is None and op.destination_node_query is None
            and op.edge_query is None and not op.include_zero_hop_seed and not op.prune_to_endpoints)


def polars_plain_single_hop_admits(ops: Sequence[ASTObject], start_nodes: Optional[DataFrameT]) -> Optional[PolarsPlainSingleHopShape]:
    """The polars chain's plain single-hop branch for ``ops``.

    ``"seeded-index"`` consults the resident-index hop first (seed filter, directed).
    A simple destination node filter is also an index candidate: the indexed hop can
    apply it as a node segment or canonical residual predicate. ``"skip-combine"``
    serves the remaining plain single hops without forward/backward/combine. The narrow
    ``"undirected-seeded"`` shape is a named chain with one filtered first node and an
    unfiltered last node, served by one single-pass undirected edge scan. ``None`` means the
    full chain runs.
    """
    if start_nodes is not None or len(ops) != 3:
        return None
    n0, e1, n2 = ops
    if not (_plain_node(n0) and _plain_edge(e1) and _plain_node(n2)):
        if not (
            isinstance(n0, ASTNode) and n0.query is None and bool(n0.filter_dict) and n0._name is not None
            and isinstance(e1, ASTEdge) and e1.is_simple_single_hop() and e1.direction == "undirected"
            and e1._name is not None and e1.edge_match is None
            and e1.source_node_match is None and e1.destination_node_match is None
            and e1.source_node_query is None and e1.destination_node_query is None and e1.edge_query is None
            and not e1.include_zero_hop_seed and not e1.prune_to_endpoints
            and isinstance(n2, ASTNode) and n2.query is None and not n2.filter_dict and n2._name is not None
        ):
            return None
        return "undirected-seeded"
    assert isinstance(n0, ASTNode) and isinstance(e1, ASTEdge) and isinstance(n2, ASTNode)
    directed = e1.direction in ("forward", "reverse")
    if n0.filter_dict and directed:
        from graphistry.compute.gfql.index.traverse import is_simple_equality_node_match
        if not n2.filter_dict or is_simple_equality_node_match(n2.filter_dict):
            return "seeded-index"
    unconstrained = not n0.filter_dict and not n2.filter_dict
    return "skip-combine" if (unconstrained or directed) else None


def polars_single_node_admits(ops: Sequence[ASTObject], start_nodes: Optional[DataFrameT]) -> bool:
    """Admit one node operation without a query, with or without start nodes."""
    if len(ops) != 1:
        return False
    n0 = ops[0]
    return isinstance(n0, ASTNode) and n0.query is None


def polars_seeded_lane_admits(
    ops: Sequence[ASTObject], directions: Tuple[str, ...] = ("forward", "reverse"),
) -> bool:
    """Whether the polars seeded lane's shape gate admits ``ops``: a 3-op directed simple
    single hop whose seed node carries a filter, with no node queries, endpoint matches,
    endpoint or edge queries, zero-hop seed or endpoint pruning. The dispatcher calls this
    first; the frame conditions (polars frames, matching id dtypes, valid resident indexes,
    scalar or integral-membership seeds, scalar residuals, no colliding aliases) are decided by the body and can still decline
    an admitted shape."""
    if len(ops) != 3:
        return False
    n0, e1, n2 = ops
    if not (isinstance(n0, ASTNode) and isinstance(n2, ASTNode) and isinstance(e1, ASTEdge)):
        return False
    return not (n0.query is not None or n2.query is not None or not n0.filter_dict
                or not e1.is_simple_single_hop() or e1.direction not in directions
                or e1.source_node_match is not None or e1.destination_node_match is not None
                or e1.source_node_query is not None or e1.destination_node_query is not None
                or e1.edge_query is not None or e1.include_zero_hop_seed or e1.prune_to_endpoints)
