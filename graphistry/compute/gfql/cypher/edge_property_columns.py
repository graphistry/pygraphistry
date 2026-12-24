"""Analyze edge-alias property reads for endpoint copy pushdown."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from graphistry.compute.ast import ASTCall, ASTEdge, ASTObject
from graphistry.compute.exceptions import GFQLValidationError
from graphistry.compute.gfql.cypher.ast import (
    CypherQuery,
    ExpressionText,
    PropertyRef,
    WhereClause,
    WherePatternPredicate,
    WherePredicate,
)
from graphistry.compute.gfql.cypher.pattern_where_properties import expr_property_access_columns


def binding_edge_property_columns(
    query: CypherQuery,
    alias_targets: Mapping[str, ASTObject],
    params: Optional[Mapping[str, Any]],  # hygiene-ok: explicit-any -- heterogeneous Cypher bound parameters
) -> Optional[Dict[str, List[str]]]:
    """Edge-alias properties referenced by query expressions, or None when unsure."""
    from graphistry.compute.gfql.cypher.lowering import _parse_row_expr as parse_row_expr
    edge_aliases = sorted(
        alias for alias, target in alias_targets.items() if isinstance(target, ASTEdge)
    )
    if not edge_aliases:
        return None
    if (
        query.call is not None
        or query.reentry_matches
        or query.reentry_wheres
        or query.reentry_unwinds
        or query.graph_bindings
        or query.return_is_reentry_carry
    ):
        return None

    accessed: Set[Tuple[str, str]] = set()

    def scan_expr(expr: ExpressionText, field: str) -> bool:
        try:
            cols = expr_property_access_columns(
                expr.text,
                parse_row_expr=parse_row_expr,
                alias_targets=alias_targets,
                params=params,
                field=field,
                line=expr.span.line,
                column=expr.span.column,
            )
        except (GFQLValidationError, RuntimeError):
            return False
        accessed.update(cols)
        return True

    def scan_where(where: Optional[WhereClause], field: str) -> bool:
        if where is None:
            return True
        for predicate in where.predicates:
            if isinstance(predicate, WherePatternPredicate):
                return False
            if not isinstance(predicate, WherePredicate):
                return False
            for ref in (predicate.left, predicate.right):
                if isinstance(ref, PropertyRef):
                    accessed.add((ref.alias, ref.property))
        stack = [where.expr_tree] if where.expr_tree is not None else []
        while stack:
            expr_node = stack.pop()
            if expr_node.op == "pattern" or expr_node.atom_text is None:
                return False
            span = expr_node.atom_span if expr_node.atom_span is not None else expr_node.span
            try:
                cols = expr_property_access_columns(
                    expr_node.atom_text,
                    parse_row_expr=parse_row_expr,
                    alias_targets=alias_targets,
                    params=params,
                    field=field,
                    line=span.line,
                    column=span.column,
                )
            except (GFQLValidationError, RuntimeError):
                return False
            accessed.update(cols)
            if expr_node.left is not None:
                stack.append(expr_node.left)
            if expr_node.right is not None:
                stack.append(expr_node.right)
        return True

    for match in query.matches:
        if not scan_where(match.where, "where"):
            return None
    if not scan_where(query.where, "where"):
        return None
    for unwind_clause in query.unwinds:
        if not scan_expr(unwind_clause.expression, "unwind"):
            return None
    for stage in query.with_stages:
        for item in stage.clause.items:
            if not scan_expr(item.expression, "with"):
                return None
        if stage.where is not None and not scan_expr(stage.where, "where"):
            return None
        if stage.order_by is not None:
            for order_item in stage.order_by.items:
                if not scan_expr(order_item.expression, "order"):
                    return None
    for item in query.return_.items:
        if not scan_expr(item.expression, "return"):
            return None
    if query.order_by is not None:
        for order_item in query.order_by.items:
            if not scan_expr(order_item.expression, "order"):
                return None
    return {
        alias: sorted({prop for ref_alias, prop in accessed if ref_alias == alias})
        for alias in edge_aliases
    }


def binding_rows(
    lowered_query: Sequence[ASTObject],
    query: CypherQuery,
    alias_targets: Mapping[str, ASTObject],
    params: Optional[Mapping[str, Any]],  # hygiene-ok: explicit-any -- heterogeneous Cypher bound parameters
) -> ASTCall:
    """Build the Cypher binding rows op with endpoint-copy pushdown metadata."""
    from graphistry.compute.ast import rows, serialize_binding_ops

    return rows(
        binding_ops=serialize_binding_ops(lowered_query),
        attach_prop_columns=binding_edge_property_columns(query, alias_targets, params),
    )


def unaliased_match_rows(
    lowered_query: Sequence[ASTObject],
    query: CypherQuery,
    params: Optional[Mapping[str, Any]],  # hygiene-ok: explicit-any -- heterogeneous Cypher bound parameters
) -> ASTCall:
    """Row source for a query whose pattern names nothing: one row per match."""
    from graphistry.compute.ast import rows

    if any(isinstance(op, ASTEdge) for op in lowered_query):
        return binding_rows(lowered_query, query, {}, params)
    return rows(table="nodes")
