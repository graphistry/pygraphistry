"""Property reads of a node after ``WITH node, <aggregate>``, when the row holds its text and its hidden id."""
from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Set, Tuple

from graphistry.compute.gfql.expr_parser import (
    ExprNode,
    GFQLExprParseError,
    Identifier,
    ListComprehension,
    PropertyAccessExpr,
    QuantifierExpr,
    iter_expr_children,
)
from graphistry.compute.gfql.same_path_types import NODE_IDENTITY_COLUMN, entity_id_column
from .row_pipeline import _active_node_id, _active_table, _collection_join, _parser, _rewrap

if TYPE_CHECKING:
    import polars as pl
    from graphistry.compute.ast import ASTCall
    from graphistry.Plottable import Plottable


def _reads_in(node: ExprNode, aliases: Set[str]) -> Set[Tuple[str, str]]:
    """The ``(alias, property)`` pairs ``node`` reads from ``aliases``; a loop variable hides an alias of its name."""
    if isinstance(node, PropertyAccessExpr) and isinstance(node.value, Identifier):
        return {(node.value.name, node.property)} if node.value.name in aliases else set()
    reads: Set[Tuple[str, str]] = set()
    for child in iter_expr_children(node):
        if isinstance(node, (ListComprehension, QuantifierExpr)) and child is not node.source:
            reads |= _reads_in(child, aliases - {node.var})
        else:
            reads |= _reads_in(child, aliases)
    return reads


def _property_reads(op: ASTCall, aliases: Set[str]) -> List[Tuple[str, str]]:
    """The ``(alias, property)`` pairs that a projection, ``where_rows`` or ``order_by`` reads from ``aliases``."""
    if op.function == "where_rows":
        exprs = [op.params.get("expr")]
    elif op.function == "order_by":
        exprs = [key[0] for key in op.params.get("keys", [])]
    else:
        exprs = [item if isinstance(item, str) else item[1] for item in op.params.get("items", [])]
    parse = _parser()
    reads: Set[Tuple[str, str]] = set()
    for expr in exprs:
        if parse is None or not isinstance(expr, str):
            continue
        try:
            reads |= _reads_in(parse(expr), aliases)
        except GFQLExprParseError:
            continue
    return sorted(reads)


def attach_grouped_node_properties(g: Plottable, op: ASTCall) -> Optional[Plottable]:
    """``g`` with an ``alias.property`` column for each grouped-node property that ``op`` reads. None when the
    node id does not settle the value: a null id, or nodes with one id that disagree."""
    import polars as pl
    from graphistry.compute.gfql.lazy import collect
    from graphistry.compute.gfql.row.pipeline import RowPipelineMixin

    table, base, node_id = _active_table(g), g._gfql_rows_base_graph, _active_node_id(g)
    nodes = None if base is None else base._nodes
    if not isinstance(table, pl.DataFrame) or not isinstance(nodes, pl.DataFrame) or node_id not in nodes.columns:
        return g
    present = set(table.columns)
    aliases = {name for name, dtype in table.schema.items() if dtype == pl.String and entity_id_column(name) in present}
    reads = [read for read in (_property_reads(op, aliases) if aliases else []) if ".".join(read) not in present]
    lookups: Dict[str, List[pl.Expr]] = {}
    for alias, prop in reads:
        name, carried_id = f"{alias}.{prop}", entity_id_column(alias)
        if prop in (node_id, NODE_IDENTITY_COLUMN):
            table = table.with_columns(pl.col(carried_id).alias(name))
        elif prop not in nodes.columns:
            RowPipelineMixin._gfql_report_absent_property(name)
            table = table.with_columns(pl.lit(None).alias(name))
        else:
            lookups.setdefault(carried_id, []).append(pl.col(prop).alias(name))
    for carried_id, properties in lookups.items():
        lookup = nodes.lazy().select(pl.col(node_id).alias(carried_id), *properties)
        values = collect(lookup.join(table.lazy().select(carried_id), on=carried_id, how="semi").unique())
        if table[carried_id].null_count() or values[carried_id].n_unique() != values.height:
            return None
        table = collect(_collection_join(table.lazy(), values.lazy(), [carried_id], "left"))
    return _rewrap(g, table) if reads else g


def drop_attached(g: Optional[Plottable], before: Plottable, outputs: Sequence[str] = ()) -> Optional[Plottable]:
    """``g``, a step's result, with only the columns the table had ``before`` and the step's own ``outputs``."""
    if g is None:
        return None
    columns = list(dict.fromkeys([*_active_table(before).columns, *outputs]))
    table = _active_table(g)
    return g if len(columns) == len(table.columns) else _rewrap(g, table.select(columns))
