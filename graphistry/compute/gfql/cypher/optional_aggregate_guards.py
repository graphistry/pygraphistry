"""Aggregate shapes the general Cypher lowering cannot null-extend after OPTIONAL MATCH."""
from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional, Sequence, Set, Tuple

from graphistry.compute.gfql.cypher.ast import CypherQuery, MatchClause, NodePattern, RelationshipPattern
from graphistry.compute.gfql.expr_parser import (
    BinaryOp,
    ExprNode,
    FunctionCall,
    GFQLExprParseError,
    Identifier,
    Literal,
    PropertyAccessExpr,
    UnaryOp,
    parse_expr,
)
from graphistry.compute.gfql.language_defs import GFQL_ARITHMETIC_BINARY_OPS, GFQL_COMPARISON_BINARY_OP_NAMES

if TYPE_CHECKING:
    from graphistry.compute.gfql.cypher.lowering import _AggregateSpec, _PostAggregateExprPlan


_NULL_IN_NULL_OUT_BINARY_OPS = GFQL_ARITHMETIC_BINARY_OPS | GFQL_COMPARISON_BINARY_OP_NAMES
_NULL_IN_NULL_OUT_FUNCTIONS = frozenset({"abs", "toboolean", "tofloat", "tointeger", "tostring"})


def _clause_aliases(clauses: Sequence[MatchClause]) -> Set[str]:
    return {
        element.variable
        for clause in clauses
        for pattern in clause.patterns
        for element in pattern
        if isinstance(element, (NodePattern, RelationshipPattern)) and element.variable is not None
    }


def _aliases_null_on_the_null_row(query: CypherQuery) -> Set[str]:
    return _clause_aliases(query.matches[-1:]) - _clause_aliases(query.matches[:-1])


def _is_null_on_the_null_row(node: ExprNode, null_aliases: Set[str]) -> bool:
    if isinstance(node, Identifier):
        return node.name in null_aliases
    if isinstance(node, Literal):
        return node.value is None
    if isinstance(node, PropertyAccessExpr):
        return _is_null_on_the_null_row(node.value, null_aliases)
    if isinstance(node, UnaryOp):
        return _is_null_on_the_null_row(node.operand, null_aliases)
    if isinstance(node, BinaryOp):
        return node.op in _NULL_IN_NULL_OUT_BINARY_OPS and (
            _is_null_on_the_null_row(node.left, null_aliases) or _is_null_on_the_null_row(node.right, null_aliases)
        )
    if isinstance(node, FunctionCall):
        return node.name in _NULL_IN_NULL_OUT_FUNCTIONS and any(
            _is_null_on_the_null_row(arg, null_aliases) for arg in node.args
        )
    return False


def _aggregate_input_survives_dropping_the_null_row(expr_text: str, null_aliases: Set[str]) -> bool:
    try:
        return _is_null_on_the_null_row(parse_expr(expr_text), null_aliases)
    except GFQLExprParseError:
        return False


def aggregate_shape_needs_null_extension_this_lowering_lacks(
    item_aggregate_specs: Sequence[Optional["_AggregateSpec"]],
    item_post_aggregate_plans: Sequence[Optional[Tuple[List["_AggregateSpec"], "_PostAggregateExprPlan"]]],
    *,
    query: CypherQuery,
) -> bool:
    """Grouped shapes, ``count(*)``, or an aggregate input that is not null on the null-extended row."""
    has_group_keys = any(
        spec is None and plan_entry is None
        for spec, plan_entry in zip(item_aggregate_specs, item_post_aggregate_plans)
    )
    all_aggregate_specs = [spec for spec in item_aggregate_specs if spec is not None] + [
        inner_spec
        for plan_entry in item_post_aggregate_plans
        if plan_entry is not None
        for inner_spec in plan_entry[0]
    ]
    has_count_star = any(
        spec.func == "count" and spec.expr_text is None and not spec.distinct
        for spec in all_aggregate_specs
    )
    if has_group_keys or has_count_star:
        return True
    if not query.matches[-1].optional:
        return False
    null_aliases = _aliases_null_on_the_null_row(query)
    return any(
        spec.expr_text is not None
        and not _aggregate_input_survives_dropping_the_null_row(spec.expr_text, null_aliases)
        for spec in all_aggregate_specs
    )
