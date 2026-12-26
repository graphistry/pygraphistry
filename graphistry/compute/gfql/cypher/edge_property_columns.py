"""Analyze edge-alias property reads for endpoint copy pushdown."""

from __future__ import annotations

import re

from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from graphistry.compute.ast import ASTCall, ASTEdge, ASTObject
from graphistry.compute.exceptions import GFQLValidationError
from graphistry.compute.gfql.cypher.ast import (
    CypherQuery,
    ExpressionText,
    PatternElement,
    PropertyRef,
    SourceSpan,
    WhereClause,
    WherePatternPredicate,
    WherePredicate,
)
from graphistry.compute.gfql.cypher.pattern_where_properties import expr_property_access_columns, expr_whole_alias_uses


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


def _pattern_reads(pattern: Sequence[PatternElement], neq: Optional[Tuple[str, str]], names: Set[str]) -> bool:
    """Whether a WHERE pattern can read one of ``names``: by variable, in its ``<>``, or in a computed property value."""
    return bool(names.intersection(neq or ())) or any(
        element.variable in names or any(isinstance(entry.value, ExpressionText) for entry in element.properties)
        for element in pattern
    )


def whole_relationship_uses(
    query: CypherQuery,
    alias_targets: Mapping[str, ASTObject],
    params: Optional[Mapping[str, Any]],  # hygiene-ok: explicit-any -- heterogeneous Cypher bound parameters
) -> Optional[List[str]]:
    """Relationship aliases the query uses as whole entities, or None when that cannot be decided."""
    from graphistry.compute.gfql.cypher.lowering import _parse_row_expr as parse_row_expr
    edge_aliases = {alias for alias, target in alias_targets.items() if isinstance(target, ASTEdge)}
    if not edge_aliases:
        return None
    if (
        query.call is not None
        or query.reentry_matches
        or query.reentry_wheres
        or query.reentry_unwinds
    ):
        return None
    # a path holds its relationships: any mention of its name leaves the question open
    paths = [alias for match in query.matches for alias in match.pattern_aliases if alias is not None]
    relationships = edge_aliases | set(paths)

    expressions: List[Tuple[str, SourceSpan]] = []
    wheres = [match.where for match in query.matches] + [query.where]
    for where in wheres:
        if where is None:
            continue
        for predicate in where.predicates:
            if isinstance(predicate, WherePatternPredicate):
                if _pattern_reads(predicate.pattern, predicate.pattern_neq, relationships):
                    return None
            elif not isinstance(predicate, WherePredicate):
                return None
        stack = [where.expr_tree] if where.expr_tree is not None else []
        while stack:
            node = stack.pop()
            if node.op == "pattern":
                if node.pattern is None or _pattern_reads(node.pattern, node.pattern_neq, relationships):
                    return None
                continue
            if node.op == "atom":
                if node.atom_text is None:
                    return None
                expressions.append((node.atom_text, node.atom_span if node.atom_span is not None else node.span))
            else:
                stack.extend(child for child in (node.left, node.right) if child is not None)
    ordered = [query.order_by] + [stage.order_by for stage in query.with_stages]
    expressions += [(e.expression.text, e.expression.span) for e in query.unwinds]
    expressions += [(stage.where.text, stage.where.span) for stage in query.with_stages if stage.where is not None]
    expressions += [(o.expression.text, o.expression.span) for clause in ordered if clause is not None for o in clause.items]
    for clause in [stage.clause for stage in query.with_stages] + [query.return_]:
        for item in clause.items:
            if item.expression.text.strip() == "*":
                return None
            expressions.append((item.expression.text, item.expression.span))

    if any(re.search(rf"\b{re.escape(alias)}\b", text) for alias in paths for text, _ in expressions):
        return None
    used: Set[str] = set()
    for text, span in expressions:
        try:
            used |= expr_whole_alias_uses(
                text, parse_row_expr=parse_row_expr, alias_targets=alias_targets, params=params,
                field="whole_relationship_uses", line=span.line, column=span.column,
            )
        except (GFQLValidationError, RuntimeError):
            return None
    return sorted(used & edge_aliases)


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
        identity_aliases=whole_relationship_uses(query, alias_targets, params),
    )
