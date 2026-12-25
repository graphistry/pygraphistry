"""RETURN items that compute over aggregates (``count(b) > 0``), lowered onto already-joined MATCH rows."""
from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, List, Mapping, Optional, Set

from graphistry.compute.ast import ASTObject
from graphistry.compute.gfql.cypher.ast import ExpressionText, OrderByClause, ProjectionStage, ReturnItem

if TYPE_CHECKING:
    from graphistry.compute.gfql.cypher.lowering import _AggregateSpec, _StageScope


def _order_by_result_columns(order_by: Optional[OrderByClause], columns: Mapping[str, str]) -> Optional[OrderByClause]:
    """``order_by`` with each key that repeats a computed expression replaced by the column holding it."""
    if order_by is None:
        return None
    return replace(order_by, items=tuple(
        replace(item, expression=replace(item.expression, text=columns.get(item.expression.text, item.expression.text)))
        for item in order_by.items
    ))


def lower_post_aggregate_return(
    stage: ProjectionStage,
    *,
    scope: "_StageScope",
    params: Optional[Mapping[str, object]],  # hygiene-ok: explicit-object -- user query parameters
) -> List[ASTObject]:
    """Row steps for a RETURN with expressions over aggregates.

    The first stage groups the joined rows into temporary columns, one per group key and per aggregate. The second
    computes the written expressions from those columns, then applies DISTINCT, ORDER BY, SKIP and LIMIT.

    :param stage: the RETURN clause with its ORDER BY, SKIP and LIMIT
    :param scope: the aliases bound by the joined rows
    :param params: query parameters
    :returns: the row steps, ending in the columns RETURN names
    """
    from graphistry.compute.gfql.cypher import lowering as _lowering

    temp_names: Set[str] = set()
    aggregate_specs: List["_AggregateSpec"] = []
    group_items: List[ReturnItem] = []
    result_items: List[ReturnItem] = []
    columns = {}
    for item in stage.clause.items:
        output_name = item.alias or item.expression.text
        spec = _lowering._aggregate_spec(item, params=params, alias_targets=scope.alias_targets)
        post_aggregate = None if spec is not None else _lowering._post_aggregate_expr_plan(
            item, params=params, alias_targets=scope.alias_targets, reserved_temp_names=temp_names,
        )
        if post_aggregate is not None:
            nested_specs, plan = post_aggregate
            aggregate_specs.extend(nested_specs)
            columns.update({nested.source_text: nested.output_name for nested in nested_specs})
            expression = plan.expr
        else:
            temp_name = _lowering._fresh_temp_name(temp_names, "__cypher_postagg__")
            expression = ExpressionText(text=temp_name, span=item.expression.span)
            if spec is not None:
                aggregate_specs.append(replace(spec, output_name=temp_name))
            else:
                group_items.append(replace(item, alias=temp_name))
        result_items.append(replace(item, expression=expression, alias=output_name))
    columns.update({item.expression.text: item.alias or item.expression.text for item in stage.clause.items})

    group_steps, grouped, _ = _lowering._lower_match_alias_aggregate_stage(
        replace(stage, order_by=None, skip=None, limit=None),
        scope=scope,
        params=params,
        aggregate_specs=aggregate_specs,
        non_aggregate_items=group_items,
        final_stage=True,
    )
    result_steps, _ = _lowering._lower_row_column_stage(
        replace(
            stage,
            clause=replace(stage.clause, items=tuple(result_items)),
            order_by=_order_by_result_columns(stage.order_by, columns),
        ),
        scope=replace(grouped, allowed_match_aliases=set()),
        params=params,
    )
    return [*group_steps, *result_steps]
