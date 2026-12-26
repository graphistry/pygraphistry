"""ORDER BY, paging, output naming and whole-row group keys."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple, cast

from graphistry.compute.ast import ASTEdge, ASTNode, ASTObject, limit, order_by, skip
from graphistry.compute.exceptions import ErrorCode, GFQLValidationError
from graphistry.compute.gfql.cypher.ast import CypherQuery, OrderByClause, ProjectionStage
from graphistry.compute.gfql.cypher.lowering_common import _unsupported
from graphistry.compute.gfql.cypher.lowering_expr_validation import (
    _contains_aggregate_call,
    _rewrite_alias_properties_to_outputs,
    _rewrite_expr_to_output_names,
)
from graphistry.compute.gfql.cypher.lowering_expressions import (
    _expr_match_aliases,
    _parse_row_expr,
    _resolve_page_value,
    _row_expr_arg,
)
from graphistry.compute.gfql.cypher.lowering_types import _ProjectionPlan
from graphistry.compute.gfql.expr_parser import Identifier, collect_identifiers
from graphistry.compute.gfql.identifiers import render_cypher_identifier
from graphistry.compute.gfql.same_path_types import EDGE_IDENTITY_COLUMN, NODE_IDENTITY_COLUMN


def _validate_with_projection_aliasing(stage: ProjectionStage) -> None:
    if stage.clause.kind != "with":
        return
    for item in stage.clause.items:
        if item.alias is not None:
            continue
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", item.expression.text):
            continue
        raise _unsupported(
            "Cypher WITH requires aliasing non-variable projection expressions in the local compiler",
            field="with",
            value=item.expression.text,
            line=item.span.line,
            column=item.span.column,
        )


def _reject_order_by_aggregate(
    item: Any,  # hygiene-ok: explicit-any -- OrderByItem, imported only under TYPE_CHECKING here
    *,
    expr_text: str,
    params: Optional[Mapping[str, Any]],  # hygiene-ok: explicit-any -- Cypher params mapping, module-wide idiom
) -> None:
    """openCypher (and Neo4j) reject an aggregate INTRODUCED by ORDER BY: the sort
    runs after aggregation, so there is nothing left to aggregate over. Raised at
    compile time as GFQLValidationError [unsupported-cypher-query] on BOTH engines
    (#1909 item 4). Callers pass the expression AFTER rewriting projected outputs,
    so `ORDER BY count(*)` / `ORDER BY age + count(*)` alongside `count(*) AS cnt`
    still resolve to the projected column and are unaffected."""
    try:
        node = _parse_row_expr(
            expr_text,
            params=params,
            allow_missing_params=True,
            field="order_by",
            line=item.span.line,
            column=item.span.column,
        )
    except GFQLValidationError:
        return
    if _contains_aggregate_call(node):
        raise _unsupported(
            "Cypher ORDER BY cannot introduce an aggregate function; project it in RETURN/WITH and order by that output",
            field="order_by",
            value=item.expression.text,
            line=item.span.line,
            column=item.span.column,
        )


def _lower_order_by_clause(
    clause: OrderByClause,
    *,
    plan: _ProjectionPlan,
    alias_targets: Optional[Mapping[str, ASTObject]] = None,
    params: Optional[Mapping[str, Any]] = None,
) -> ASTObject:
    from graphistry.compute.gfql.cypher import projection_planning as _projection

    keys: List[Tuple[str, str]] = []
    projection_output_names = _projection._projection_output_names(plan)
    for item in clause.items:
        _reject_order_by_aggregate(item, expr_text=item.expression.text, params=params)
        try:
            alias_name, prop = _projection._projection_ref_from_expr(
                item.expression.text,
                alias_targets=alias_targets or {},
                field="order_by",
                line=item.span.line,
                column=item.span.column,
            )
        except GFQLValidationError:
            alias_name = None
            prop = None

        if alias_name is not None:
            if prop is None:
                if alias_name in plan.output_to_source_property:
                    order_key = (
                        plan.output_to_source_property[alias_name]
                        if plan.whole_row_output_names or alias_name not in projection_output_names
                        else alias_name
                    )
                elif alias_name in plan.output_to_expr_source:
                    order_key = (
                        plan.output_to_expr_source[alias_name]
                        if plan.whole_row_output_names or alias_name not in projection_output_names
                        else alias_name
                    )
                elif alias_name in plan.whole_row_output_names or alias_name == plan.source_alias:
                    raise GFQLValidationError(
                        ErrorCode.E108,
                        "ORDER BY whole-row entity outputs is not yet supported in local Cypher lowering",
                        field="order_by",
                        value=item.expression.text,
                        suggestion="Order by a projected property or source property instead.",
                        line=item.span.line,
                        column=item.span.column,
                        language="cypher",
                    )
                else:
                    order_key = alias_name
                if order_key == alias_name and not (
                    plan.whole_row_output_names and alias_name in plan.output_to_expr_source
                ):
                    order_key = render_cypher_identifier(order_key)
            else:
                property_name = cast(str, prop)
                source_alias = (
                    plan.whole_row_sources.get(alias_name, plan.source_alias)
                    if alias_name in plan.whole_row_output_names
                    else alias_name
                )
                if source_alias != plan.source_alias and alias_name not in plan.whole_row_output_names:
                    raise GFQLValidationError(
                        ErrorCode.E108,
                        "ORDER BY expressions must reference the active RETURN/WITH source alias",
                        field="order_by",
                        value=item.expression.text,
                        suggestion=f"Use columns from alias '{plan.source_alias}' only in this phase, or project the property as an output alias and order by that (e.g. RETURN {item.expression.text} AS sort_key ... ORDER BY sort_key), which sorts with openCypher null placement.",
                        line=item.span.line,
                        column=item.span.column,
                        language="cypher",
                    )
                order_key = (
                    f"{source_alias}.{property_name}"
                    if plan.whole_row_output_names
                    else plan.projected_property_outputs.get(property_name, property_name)
                )
        else:
            if alias_targets is None:
                raise GFQLValidationError(
                    ErrorCode.E108,
                    "ORDER BY expressions must reference projected columns or simple source properties in this phase",
                    field="order_by",
                    value=item.expression.text,
                    suggestion="Order by a projected output column, source property, or supported expression on the active alias.",
                    line=item.span.line,
                    column=item.span.column,
                    language="cypher",
                )
            referenced = _expr_match_aliases(
                item.expression.text,
                alias_targets=alias_targets,
                params=params,
                field="order_by",
                line=item.span.line,
                column=item.span.column,
            )
            if any(root != plan.source_alias for root in referenced):
                raise GFQLValidationError(
                    ErrorCode.E108,
                    "ORDER BY expressions must reference the active RETURN/WITH source alias",
                    field="order_by",
                    value=item.expression.text,
                    suggestion=f"Use columns from alias '{plan.source_alias}' only in this phase, or project the property as an output alias and order by that (e.g. RETURN {item.expression.text} AS sort_key ... ORDER BY sort_key), which sorts with openCypher null placement.",
                    line=item.span.line,
                    column=item.span.column,
                    language="cypher",
                )
            order_key = (
                cast(
                    str,
                    _row_expr_arg(
                        item.expression,
                        params=params,
                        alias_targets=alias_targets,
                        field="order_by",
                    ),
                )
                if plan.whole_row_output_names
                else _rewrite_alias_properties_to_outputs(
                    item.expression.text,
                    source_alias=plan.source_alias,
                    property_outputs=plan.projected_property_outputs,
                    params=params,
                    alias_targets=alias_targets,
                    field="order_by",
                    line=item.span.line,
                    column=item.span.column,
                )
            )
        if not plan.whole_row_output_names and order_key not in plan.available_columns:
            node = _parse_row_expr(
                order_key,
                params=params,
                field="order_by",
                line=item.span.line,
                column=item.span.column,
            )
            missing = sorted(ident for ident in collect_identifiers(node) if ident not in plan.available_columns)
            if missing:
                raise GFQLValidationError(
                    ErrorCode.E108,
                    "ORDER BY column must exist after RETURN/WITH projection in this phase",
                    field="order_by",
                    value=item.expression.text,
                    suggestion="Order by a projected output column or alias.",
                    line=item.span.line,
                    column=item.span.column,
                    language="cypher",
                )
        keys.append((order_key, item.direction))
    return order_by(keys)


def _lower_order_by_outputs(
    clause: OrderByClause,
    *,
    available_columns: Set[str],
    expr_to_output: Mapping[str, str],
    params: Optional[Mapping[str, Any]] = None,
) -> ASTObject:
    keys: List[Tuple[str, str]] = []
    for item in clause.items:
        order_node = _parse_row_expr(item.expression.text, params=params, field="order_by", line=item.span.line, column=item.span.column)
        quoted_alias = order_node.name if isinstance(order_node, Identifier) and order_node.quoted else None
        if isinstance(order_node, Identifier) and order_node.name in available_columns:
            keys.append((render_cypher_identifier(order_node.name), item.direction))
            continue
        order_key: Optional[str] = expr_to_output.get(item.expression.text)
        if order_key is None and quoted_alias is not None and quoted_alias in available_columns:
            order_key = render_cypher_identifier(quoted_alias)
        if order_key is None:
            order_key = _rewrite_expr_to_output_names(
                item.expression.text,
                available_columns=available_columns,
                replacements=expr_to_output,
                params=params,
                field="order_by",
                line=item.span.line,
                column=item.span.column,
            )
            _reject_order_by_aggregate(item, expr_text=order_key, params=params)
        if order_key != item.expression.text and order_key in available_columns:
            order_key = render_cypher_identifier(order_key)
        if order_key not in available_columns:
            node = _parse_row_expr(
                order_key,
                params=params,
                field="order_by",
                line=item.span.line,
                column=item.span.column,
            )
            if any(ident not in available_columns for ident in collect_identifiers(node)):
                raise _unsupported(
                    "ORDER BY column must exist after RETURN/WITH projection in this phase",
                    field="order_by",
                    value=item.expression.text,
                    line=item.span.line,
                    column=item.span.column,
                )
        keys.append((order_key, item.direction))
    return order_by(keys)


def _append_page_ops_values(
    row_steps: List[ASTObject],
    *,
    skip_clause: Optional[Any],
    limit_clause: Optional[Any],
    params: Optional[Mapping[str, Any]],
) -> None:
    if skip_clause is not None:
        row_steps.append(
            skip(
                _resolve_page_value(
                    skip_clause.value,
                    params=params,
                    field="skip",
                    line=skip_clause.span.line,
                    column=skip_clause.span.column,
                )
            )
        )
    if limit_clause is not None:
        row_steps.append(
            limit(
                _resolve_page_value(
                    limit_clause.value,
                    params=params,
                    field="limit",
                    line=limit_clause.span.line,
                    column=limit_clause.span.column,
                )
            )
        )


def _query_page_value(
    clause: Optional[Any],  # hygiene-ok: explicit-any -- SkipClause | LimitClause, structurally identical
    *,
    params: Optional[Mapping[str, Any]],  # hygiene-ok: explicit-any -- Cypher params mapping, module-wide idiom
    field: str,
) -> Optional[int]:
    if clause is None:
        return None
    return _resolve_page_value(
        clause.value,
        params=params,
        field=field,
        line=clause.span.line,
        column=clause.span.column,
    )


def _append_page_ops(
    row_steps: List[ASTObject],
    *,
    query: CypherQuery,
    params: Optional[Mapping[str, Any]],
) -> None:
    _append_page_ops_values(
        row_steps,
        skip_clause=query.skip,
        limit_clause=query.limit,
        params=params,
    )


def _whole_row_group_entity_expr(
    alias_name: str,
    *,
    alias_targets: Mapping[str, ASTObject],
    field: str,
    line: int,
    column: int,
) -> str:
    target = alias_targets.get(alias_name)
    if isinstance(target, ASTNode):
        return f"__node_entity__({alias_name})"
    if isinstance(target, ASTEdge):
        return f"__edge_entity__({alias_name})"
    raise _unsupported(
        "Cypher aggregate whole-row grouping requires a node or edge alias",
        field=field,
        value=alias_name,
        line=line,
        column=column,
    )


def _whole_row_group_key_expr(
    alias_name: str,
    *,
    alias_targets: Mapping[str, ASTObject],
    field: str,
    line: int,
    column: int,
) -> str:
    target = alias_targets.get(alias_name)
    if isinstance(target, ASTNode):
        return NODE_IDENTITY_COLUMN
    if isinstance(target, ASTEdge):
        return EDGE_IDENTITY_COLUMN
    raise _unsupported(
        "Cypher aggregate whole-row grouping requires a node or edge alias",
        field=field,
        value=alias_name,
        line=line,
        column=column,
    )


def _add_output_mapping(
    expr_to_output: Dict[str, str],
    *,
    source_expr: str,
    output_name: str,
    alias_name: Optional[str],
) -> None:
    expr_to_output[source_expr] = output_name
    if alias_name is not None:
        expr_to_output[alias_name] = output_name
