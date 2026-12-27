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


def strip_unreferenced_multihop_edge_aliases(
    lowered_query: Sequence[ASTObject],
    query: CypherQuery,
    *,
    binding_ops: List[Dict[str, Any]],  # hygiene-ok: explicit-any -- serialized JSON AST ops
    attach_prop_aliases: Optional[Sequence[str]] = None,
    attach_prop_columns: Optional[Dict[str, List[str]]] = None,
    residual_where_texts: Sequence[str] = (),
    referenced_aliases: Sequence[str] = (),
) -> Tuple[List[Dict[str, Any]], Optional[List[str]], Optional[Dict[str, List[str]]]]:  # hygiene-ok: explicit-any -- serialized JSON AST ops
    """Strip names from multihop ASTEdge ops not referenced in row-pipeline clauses.

    Preserves direct ``rows(binding_ops=...)`` rejection of named multihop edges
    while allowing Cypher queries whose multihop relationship alias is unused (or
    fully pushed into ``edge_match``) to execute on the binding-row path.
    """
    import re
    from graphistry.compute.gfql.same_path.edge_semantics import EdgeSemantics

    if (
        query.call is not None
        or query.reentry_matches
        or query.reentry_wheres
        or query.reentry_unwinds
        or query.graph_bindings
        or query.return_is_reentry_carry
    ):
        return (
            binding_ops,
            list(attach_prop_aliases) if attach_prop_aliases is not None else None,
            attach_prop_columns,
        )

    multihop_indices: List[Tuple[int, str]] = []
    for idx, op in enumerate(lowered_query):
        if isinstance(op, ASTEdge) and isinstance(op._name, str) and EdgeSemantics.from_edge(op).is_multihop:
            multihop_indices.append((idx, op._name))
    if not multihop_indices:
        return (
            binding_ops,
            list(attach_prop_aliases) if attach_prop_aliases is not None else None,
            attach_prop_columns,
        )

    texts: List[str] = list(residual_where_texts)
    for unwind_clause in query.unwinds:
        texts.append(unwind_clause.expression.text)
    for stage in query.with_stages:
        for item in stage.clause.items:
            texts.append(item.expression.text)
        if stage.where is not None:
            texts.append(stage.where.text)
        if stage.order_by is not None:
            for order_item in stage.order_by.items:
                texts.append(order_item.expression.text)
    for item in query.return_.items:
        texts.append(item.expression.text)
    if query.order_by is not None:
        for order_item in query.order_by.items:
            texts.append(order_item.expression.text)

    referenced: Set[str] = set(referenced_aliases)
    for text in texts:
        referenced.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text))
        for quoted in re.findall(r"`((?:``|[^`])+)`", text):
            referenced.add(quoted.replace("``", "`"))

    stripped_aliases: Set[str] = set()
    updated_ops = list(binding_ops)
    for idx, alias in multihop_indices:
        if alias not in referenced and idx < len(updated_ops):
            op_copy = dict(updated_ops[idx])
            op_copy.pop("name", None)
            updated_ops[idx] = op_copy
            stripped_aliases.add(alias)

    if not stripped_aliases:
        return (
            binding_ops,
            list(attach_prop_aliases) if attach_prop_aliases is not None else None,
            attach_prop_columns,
        )

    updated_aliases = (
        [a for a in attach_prop_aliases if a not in stripped_aliases]
        if attach_prop_aliases is not None
        else None
    )
    updated_columns = (
        {k: v for k, v in attach_prop_columns.items() if k not in stripped_aliases}
        if attach_prop_columns is not None
        else None
    )
    return updated_ops, updated_aliases, updated_columns


def binding_rows(
    lowered: Any,  # hygiene-ok: explicit-any -- LoweredCypherMatch without circular import
    query: CypherQuery,
    alias_targets: Mapping[str, ASTObject],
    params: Optional[Mapping[str, Any]],  # hygiene-ok: explicit-any -- heterogeneous Cypher bound parameters
    *,
    attach_prop_aliases: Optional[Sequence[str]] = None,
) -> ASTCall:
    """Build the Cypher binding rows op with endpoint-copy pushdown metadata."""
    from graphistry.compute.ast import rows, serialize_binding_ops
    from graphistry.compute.gfql.same_path_types import where_to_row_expr

    residual_where_texts: List[str] = []
    referenced_aliases: Set[str] = set()
    for clause in lowered.where:
        residual_where_texts.append(where_to_row_expr(clause))
        for side in (getattr(clause, "left", None), getattr(clause, "right", None)):
            alias = getattr(side, "alias", None)
            if isinstance(alias, str):
                referenced_aliases.add(alias)
    if lowered.row_where is not None:
        residual_where_texts.append(lowered.row_where.text)
    if lowered.row_pre_filters:
        for pf in lowered.row_pre_filters:
            pf_params = getattr(pf, "params", None)
            if not isinstance(pf_params, Mapping):
                continue
            join_aliases = pf_params.get("join_aliases")
            if isinstance(join_aliases, (list, tuple, set, frozenset)):
                for alias in join_aliases:
                    if isinstance(alias, str):
                        referenced_aliases.add(alias)
            req_cols = pf_params.get("requested_property_columns")
            if isinstance(req_cols, Mapping):
                for alias in req_cols.keys():
                    if isinstance(alias, str):
                        referenced_aliases.add(alias)
            neq = pf_params.get("neq")
            if isinstance(neq, (list, tuple)):
                for item in neq:
                    if isinstance(item, str):
                        referenced_aliases.add(item)
                    elif isinstance(item, (list, tuple)):
                        for alias in item:
                            if isinstance(alias, str):
                                referenced_aliases.add(alias)
            col = pf_params.get("column")
            if isinstance(col, str):
                residual_where_texts.append(col)
            cols = pf_params.get("columns")
            if isinstance(cols, (list, tuple)):
                for c in cols:
                    if isinstance(c, str):
                        residual_where_texts.append(c)

    raw_ops = serialize_binding_ops(lowered.query)
    raw_cols = binding_edge_property_columns(query, alias_targets, params)
    clean_ops, clean_aliases, clean_cols = strip_unreferenced_multihop_edge_aliases(
        lowered.query,
        query,
        binding_ops=raw_ops,
        attach_prop_aliases=attach_prop_aliases,
        attach_prop_columns=raw_cols,
        residual_where_texts=residual_where_texts,
        referenced_aliases=sorted(referenced_aliases),
    )
    if attach_prop_aliases is not None:
        return rows(
            binding_ops=clean_ops,
            attach_prop_aliases=clean_aliases,
            attach_prop_columns=clean_cols,
        )
    return rows(
        binding_ops=clean_ops,
        attach_prop_columns=clean_cols,
    )
