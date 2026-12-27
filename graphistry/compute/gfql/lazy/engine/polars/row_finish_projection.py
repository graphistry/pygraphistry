"""Which binding-row columns the ops after ``rows()`` can read, so the collect can return only those."""
from __future__ import annotations

from typing import TYPE_CHECKING, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set

from graphistry.compute.ast import ASTCall
from graphistry.utils.json import JSONVal
from graphistry.compute.gfql.expr_parser import (
    BinaryOp, ExprNode, GFQLExprParseError, Identifier, IsNullOp, Literal, PropertyAccessExpr, UnaryOp, parse_expr,
)
from graphistry.compute.gfql.language_defs import GFQL_BOOLEAN_BINARY_OPS, GFQL_COMPARISON_BINARY_OP_NAMES

if TYPE_CHECKING:
    import polars as pl

    from graphistry.Plottable import Plottable
    from graphistry.compute.ast import ASTObject

_PREDICATE_OPS: FrozenSet[str] = GFQL_BOOLEAN_BINARY_OPS | GFQL_COMPARISON_BINARY_OP_NAMES
_READ_PARAMS: Dict[str, FrozenSet[str]] = {
    "where_rows": frozenset({"expr"}),
    "with_": frozenset({"items", "extend"}),
    "group_by": frozenset({"keys", "aggregations"}),
}
#: ops that only see the grouped table
_AFTER_GROUP: FrozenSet[str] = frozenset({"select", "return_", "with_", "order_by", "skip", "limit", "distinct"})


def _parse(text: str) -> Optional[ExprNode]:
    try:
        return parse_expr(text)
    except GFQLExprParseError:
        return None


def _property(node: Optional[ExprNode]) -> Optional[str]:
    if (isinstance(node, PropertyAccessExpr) and isinstance(node.value, Identifier) and not node.value.quoted
            and "." not in node.value.name and "." not in node.property):  # a dot would name two readings
        return f"{node.value.name}.{node.property}"
    return None


def _predicate_reads(node: Optional[ExprNode]) -> Optional[Set[str]]:
    """The properties of a predicate built only from comparisons, boolean ops, null tests and literals."""
    if isinstance(node, Literal):
        return set()
    name = _property(node)
    if name is not None:
        return {name}
    if isinstance(node, IsNullOp):
        return _predicate_reads(node.value)
    if isinstance(node, UnaryOp) and node.op == "not":
        return _predicate_reads(node.operand)
    if isinstance(node, BinaryOp) and node.op in _PREDICATE_OPS:
        left, right = _predicate_reads(node.left), _predicate_reads(node.right)
        return None if left is None or right is None else left | right
    return None


def _params(calls: "Sequence[ASTObject]", at: int, function: str) -> Optional[Mapping[str, JSONVal]]:
    """``calls[at]``'s params when it is ``function`` and carries nothing this module does not read."""
    call = calls[at] if at < len(calls) else None
    if not isinstance(call, ASTCall) or call.function != function:
        return None
    if any(value is not None and name not in _READ_PARAMS[function] for name, value in call.params.items()):
        return None
    return call.params


def projection_columns(
    calls: "Sequence[ASTObject]", g: "Plottable", ops: "Sequence[ASTObject]", schema: "Mapping[str, pl.DataType]",
) -> Optional[List[str]]:
    """Columns of ``schema``, in order, that ``calls`` (the ops after ``rows()``) can read, or None to keep all.

    Accepted: ``where_rows*``, one optional ``with_`` of properties and constants, a ``group_by`` of
    ``count_distinct``, then ops over the grouped table. The caller must not use this when a hook can see the rows."""
    import polars as pl

    from .row_pipeline import _binding_rows_graph, _is_reserved_row_column, _lower_row_predicate

    bound_names = [op._name for op in ops if isinstance(op._name, str)]
    aliases = set(bound_names)
    if len(aliases) != len(bound_names):
        return None
    needed: Set[str] = set()

    def column(name: Optional[str]) -> bool:
        if (name is None or name not in schema or name.split(".", 1)[0] not in aliases
                or _is_reserved_row_column(name)
                or (name.startswith("^") and name.endswith("$"))  # Polars selects such a name as a pattern
                or schema[name].is_nested()):
            return False
        needed.add(name)
        return True

    def property_column(text: str) -> bool:
        # Exact column lookup precedes expression parsing in the row engine.
        return text == _property(_parse(text)) and column(text)

    at = 0
    predicates: List[str] = []
    while (where := _params(calls, at, "where_rows")) is not None:
        expr = where.get("expr")
        if not isinstance(expr, str):
            return None
        predicates.append(expr)
        at += 1

    defined: Set[str] = set()
    closed = False
    projected = _params(calls, at, "with_")
    if projected is not None:
        items = projected.get("items")
        if not isinstance(items, list) or not items:
            return None
        for item in items:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                return None
            alias, expr = item
            if (not isinstance(alias, str) or alias in defined or alias in schema or alias in aliases
                    or alias == "*" or (alias.startswith("^") and alias.endswith("$"))
                    or alias.startswith("__gfql")):
                return None
            if isinstance(expr, str):
                if not property_column(expr):
                    return None
            elif expr is not None and not isinstance(expr, (bool, int, float)):
                return None
            defined.add(alias)
        closed = not projected.get("extend")
        at += 1

    def read(value: JSONVal) -> bool:
        if not isinstance(value, str):
            return False
        if value in defined:
            return True
        return not closed and property_column(value)

    grouped = _params(calls, at, "group_by")
    if grouped is None:
        return None
    keys, aggregations = grouped.get("keys"), grouped.get("aggregations")
    if not isinstance(keys, list) or not keys or not isinstance(aggregations, list) or not aggregations:
        return None
    if not all(read(key) for key in keys):
        return None
    for spec in aggregations:
        if not isinstance(spec, (list, tuple)) or len(spec) != 3 or spec[1] != "count_distinct" or not read(spec[2]):
            return None
    if any(not isinstance(call, ASTCall) or call.function not in _AFTER_GROUP for call in calls[at + 1:]):
        return None

    if predicates:
        empty = pl.DataFrame(schema=dict(schema))
        bound = _binding_rows_graph(g, ops, empty)
        for expr in predicates:
            reads = _predicate_reads(_parse(expr))
            if reads is None or not all(column(name) for name in reads):
                return None
            lowered = _lower_row_predicate(bound, empty, expr, data_known=False)
            if lowered is None or set(lowered.meta.root_names()) != reads:
                return None

    return [name for name in schema if name in needed] or None
