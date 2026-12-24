"""Aggregate shapes the general Cypher lowering cannot null-extend after OPTIONAL MATCH."""
from __future__ import annotations

from typing import TYPE_CHECKING, Callable, List, Optional, Sequence, Set, Tuple

from graphistry.compute.gfql.cypher.ast import CypherQuery, MatchClause, NodePattern, RelationshipPattern
from graphistry.compute.gfql.expr_parser import (
    BinaryOp,
    CaseWhen,
    ExprNode,
    FunctionCall,
    GFQLExprParseError,
    Identifier,
    ListLiteral,
    Literal,
    PropertyAccessExpr,
    SliceExpr,
    SubscriptExpr,
    UnaryOp,
    parse_expr,
)
from graphistry.compute.gfql.identifiers import (
    is_shortest_path_hops_column,
    render_cypher_identifier,
    shortest_path_hops_column,
)
from graphistry.compute.gfql.language_defs import (
    GFQL_ARITHMETIC_BINARY_OPS,
    GFQL_COMPARISON_BINARY_OP_NAMES,
    GFQL_STRING_PREDICATE_OPS,
)

if TYPE_CHECKING:
    from graphistry.compute.gfql.cypher.lowering import _AggregateSpec, _PostAggregateExprPlan


_NULL_IN_NULL_OUT_BINARY_OPS = (
    GFQL_ARITHMETIC_BINARY_OPS | GFQL_COMPARISON_BINARY_OP_NAMES | GFQL_STRING_PREDICATE_OPS | frozenset({"xor"})
)
_NULL_FIRST_ARGUMENT_NULL_OUT_FUNCTIONS = frozenset({
    "abs", "ceil", "ceiling", "floor", "head", "keys", "labels", "lower", "properties", "reverse", "round", "sign",
    "size", "sqrt", "substring", "tail", "toboolean", "tofloat", "tointeger", "tolower", "tostring", "toupper", "upper",
})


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


def _earlier_optional_clause_can_lose_a_seed(query: CypherQuery) -> bool:
    return any(
        clause.optional
        and _clause_aliases([clause]) <= _clause_aliases(query.matches[:index])
        and (
            clause.where is not None
            or any(
                isinstance(element, NodePattern) and bool(element.labels or element.properties)
                for pattern in clause.patterns
                for element in pattern
            )
        )
        for index, clause in enumerate(query.matches[:-1])
    )


def _where_on_more_than_one_clause(query: CypherQuery) -> bool:
    return sum(clause.where is not None for clause in query.matches) > 1


def _is_null_on_the_null_row(node: ExprNode, null_aliases: Set[str]) -> bool:
    """True when ``node`` is certainly null once every alias (or path hop column) in ``null_aliases`` is null."""
    if isinstance(node, Identifier):
        return node.name in null_aliases
    if isinstance(node, Literal):
        return node.value is None
    if isinstance(node, PropertyAccessExpr) and is_shortest_path_hops_column(node.property) and node.property in null_aliases:
        return True
    if isinstance(node, (PropertyAccessExpr, SubscriptExpr, SliceExpr)):
        return _is_null_on_the_null_row(node.value, null_aliases)
    if isinstance(node, UnaryOp):
        return _is_null_on_the_null_row(node.operand, null_aliases)
    if isinstance(node, BinaryOp):
        left = _is_null_on_the_null_row(node.left, null_aliases)
        right = _is_null_on_the_null_row(node.right, null_aliases)
        if node.op == "in":
            return right or (left and isinstance(node.right, ListLiteral) and len(node.right.items) > 0)
        return node.op in _NULL_IN_NULL_OUT_BINARY_OPS and (left or right)
    if isinstance(node, FunctionCall):
        return (
            node.name in _NULL_FIRST_ARGUMENT_NULL_OUT_FUNCTIONS
            and any(_is_null_on_the_null_row(arg, null_aliases) for arg in node.args[:1])
        )
    if isinstance(node, CaseWhen):
        return _is_null_on_the_null_row(node.condition, null_aliases) and _is_null_on_the_null_row(
            node.when_false, null_aliases
        )
    return False


def _aggregate_input_survives_dropping_the_null_row(
    expr_text: str,
    null_aliases: Set[str],
    substitute_params: Callable[[str], str],
) -> bool:
    try:
        return _is_null_on_the_null_row(parse_expr(substitute_params(expr_text)), null_aliases)
    except GFQLExprParseError:
        return False


def count_with_null_row(count_alias: str) -> str:
    """A lone OPTIONAL MATCH that matches nothing still yields one row."""
    counted = render_cypher_identifier(count_alias)
    return f"CASE WHEN {counted} = 0 THEN 1 ELSE {counted} END"


def _unwind_drops_the_null_row(query: CypherQuery, substitute_params: Callable[[str], str]) -> bool:
    """UNWIND of null yields no row, so the null-extended row never reaches the aggregate."""
    if not query.matches[-1].optional:
        return False
    null_aliases = _aliases_null_on_the_null_row(query)
    return any(
        _aggregate_input_survives_dropping_the_null_row(unwind.expression.text, null_aliases, substitute_params)
        for unwind in query.unwinds
    )


def _optional_paths_introducing_an_endpoint(query: CypherQuery) -> Set[str]:
    """Hop columns of optional shortestPath patterns with an endpoint that no earlier clause binds."""
    return {
        shortest_path_hops_column(alias)
        for index, clause in enumerate(query.matches)
        if index > 0 and clause.optional
        for alias, pattern, kind in zip(clause.pattern_aliases, clause.patterns, clause.resolved_pattern_alias_kinds)
        if alias is not None and kind == "shortestPath" and any(
            isinstance(element, NodePattern) and element.variable not in _clause_aliases(query.matches[:index])
            for element in pattern
        )
    }


def aggregate_shape_needs_null_extension_this_lowering_lacks(
    item_aggregate_specs: Sequence[Optional["_AggregateSpec"]],
    item_post_aggregate_plans: Sequence[Optional[Tuple[List["_AggregateSpec"], "_PostAggregateExprPlan"]]],
    *,
    query: CypherQuery,
    substitute_params: Callable[[str], str],
    starts_from_one_empty_row: bool = False,
) -> bool:
    """Grouped shapes, ``count(*)``, or an aggregate input that is not null on the null-extended row.

    An optional shortestPath keeps one row per endpoint pair, reachable or not. That is right between
    endpoints an earlier clause binds. When the path introduces an endpoint, such as ``b`` in
    ``MATCH (a) OPTIONAL MATCH p = shortestPath((a)-[*]->(b))``, unreachable candidates should be one
    null row instead, so only ungrouped aggregates that are null without a path, such as
    ``count(length(p))``, are right.
    """
    if not any(clause.optional for clause in query.matches[1 if query.is_reentry_suffix else 0:]):
        return False
    has_group_keys = any(
        spec is None and plan_entry is None
        for spec, plan_entry in zip(item_aggregate_specs, item_post_aggregate_plans)
    )
    introduced_paths = _optional_paths_introducing_an_endpoint(query)
    has_shortest_path = any(kind == "shortestPath" for clause in query.matches for kind in clause.resolved_pattern_alias_kinds)
    if has_shortest_path and not introduced_paths and not query.unwinds:
        return False
    if has_group_keys and len(query.matches) == 1:
        # Right when the lone OPTIONAL MATCH matches; unmatched, the lowering supplies the null-keyed row unless there is an UNWIND.
        return False
    all_aggregate_specs = [spec for spec in item_aggregate_specs if spec is not None] + [
        inner_spec
        for plan_entry in item_post_aggregate_plans
        if plan_entry is not None
        for inner_spec in plan_entry[0]
    ]
    if introduced_paths:
        return has_group_keys or any(
            spec.expr_text is None
            or not _aggregate_input_survives_dropping_the_null_row(spec.expr_text, introduced_paths, substitute_params)
            for spec in all_aggregate_specs
        )
    has_count_star = not starts_from_one_empty_row and any(
        spec.func == "count" and spec.expr_text is None and not spec.distinct
        for spec in all_aggregate_specs
    )
    where_is_misapplied = _earlier_optional_clause_can_lose_a_seed(query) or _where_on_more_than_one_clause(query)
    only_the_first_clause_is_optional = len(query.matches) > 1 and not any(clause.optional for clause in query.matches[1:])
    if only_the_first_clause_is_optional or _unwind_drops_the_null_row(query, substitute_params):
        # A later MATCH on the null row, like UNWIND of null, yields no row to lose.
        return where_is_misapplied
    if has_group_keys or has_count_star or where_is_misapplied:
        # This route applies one WHERE to the whole pattern: an earlier optional WHERE or a second WHERE would be misapplied.
        return True
    if not query.matches[-1].optional:
        return False
    null_aliases = _aliases_null_on_the_null_row(query)
    return any(
        spec.expr_text is not None
        and not _aggregate_input_survives_dropping_the_null_row(spec.expr_text, null_aliases, substitute_params)
        for spec in all_aggregate_specs
    )
