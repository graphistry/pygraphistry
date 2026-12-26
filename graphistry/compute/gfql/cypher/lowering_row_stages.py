"""Row-column stages and row-only WITH/UNWIND sequences."""
from __future__ import annotations

from typing import AbstractSet, Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from graphistry.compute.gfql.call.support import AggSpec

from graphistry.compute.ast import (
    ASTObject,
    distinct,
    drop_cols,
    group_by,
    return_,
    rows,
    select,
    unwind,
    where_rows,
    with_,
)
from graphistry.compute.chain import Chain
from graphistry.compute.gfql.cypher.aggregate_bindings import (
    aggregate_runtime_spec as _aggregate_runtime_spec,
)
from graphistry.compute.gfql.cypher.aggregate_identity import apply_ungrouped_aggregate_identity
from graphistry.compute.gfql.cypher.ast import (
    CypherQuery,
    ExpressionText,
    ProjectionStage,
    ReturnItem,
    SourceSpan,
    UnwindClause,
)
from graphistry.compute.gfql.cypher.call_procedures import CompiledCypherProcedureCall
from graphistry.compute.gfql.cypher.lowering_aggregates import (
    _aggregate_spec,
    _post_aggregate_expr_plan,
)
from graphistry.compute.gfql.cypher.lowering_common import _fresh_temp_name, _unsupported
from graphistry.compute.gfql.cypher.lowering_expressions import (
    _rewrite_expr_to_projected_sources,
    _row_expr_arg,
    _validate_row_expr_scope,
)
from graphistry.compute.gfql.cypher.lowering_ordering import (
    _add_output_mapping,
    _append_page_ops_values,
    _lower_order_by_outputs,
    _validate_with_projection_aliasing,
)
from graphistry.compute.gfql.cypher.lowering_types import (
    CompiledCypherPostProcessing,
    CompiledCypherQuery,
    _AggregateSpec,
    _PostAggregateExprPlan,
    _StageColumnBinding,
    _StageScope,
    _normalize_post_processing,
)
from graphistry.compute.gfql.cypher.return_order import return_columns_as_written
from graphistry.compute.gfql.same_path_types import entity_id_column


def _expand_row_column_star_items(
    items: Sequence[ReturnItem],
    *,
    available_columns: Set[str],
    clause_kind: str,
) -> List[ReturnItem]:
    saw_star = any(item.expression.text == "*" for item in items)
    if not saw_star:
        return list(items)
    if len(items) != 1:
        first = items[0]
        raise _unsupported(
            f"Cypher {clause_kind.upper()} currently supports * only as the sole row-column projection item",
            field=f"{clause_kind}.items",
            value=[item.expression.text for item in items],
            line=first.span.line,
            column=first.span.column,
        )
    star_item = items[0]
    if star_item.alias is not None:
        raise _unsupported(
            f"Cypher {clause_kind.upper()} * does not support aliasing in the local compiler",
            field=f"{clause_kind}.items",
            value=star_item.alias,
            line=star_item.span.line,
            column=star_item.span.column,
        )
    if len(available_columns) == 0:
        raise _unsupported(
            f"Cypher {clause_kind.upper()} * requires projected row columns in this local phase",
            field=f"{clause_kind}.items",
            value="*",
            line=star_item.span.line,
            column=star_item.span.column,
        )
    return [
        ReturnItem(
            expression=ExpressionText(text=column, span=star_item.expression.span),
            alias=None,
            span=star_item.span,
        )
        for column in sorted(available_columns)
    ]


def _lower_row_column_stage(
    stage: ProjectionStage,
    *,
    scope: _StageScope,
    params: Optional[Mapping[str, Any]],
) -> Tuple[List[ASTObject], _StageScope]:
    _validate_with_projection_aliasing(stage)
    aggregate_specs: List[_AggregateSpec] = []
    non_aggregate_items: List[ReturnItem] = []
    post_aggregate_items: List[_PostAggregateExprPlan] = []
    post_aggregate_temp_names: Set[str] = set()
    clause_items = _expand_row_column_star_items(
        stage.clause.items,
        available_columns=scope.row_columns,
        clause_kind=stage.clause.kind,
    )
    for item in clause_items:
        agg_spec = _aggregate_spec(item, params=params, alias_targets={})
        if agg_spec is None:
            post_agg_plan = _post_aggregate_expr_plan(
                item,
                params=params,
                alias_targets={},
                reserved_temp_names=post_aggregate_temp_names,
            )
            if post_agg_plan is not None:
                nested_aggregate_specs, post_agg_item = post_agg_plan
                aggregate_specs.extend(nested_aggregate_specs)
                post_aggregate_items.append(post_agg_item)
            else:
                non_aggregate_items.append(item)
        else:
            aggregate_specs.append(agg_spec)

    if aggregate_specs:
        return _lower_row_column_aggregate_stage(
            stage,
            scope=scope,
            params=params,
            aggregate_specs=aggregate_specs,
            non_aggregate_items=non_aggregate_items,
            post_aggregate_items=post_aggregate_items,
        )

    projection_fn = with_ if stage.clause.kind == "with" else return_
    projection_items: List[Tuple[str, Any]] = []
    available_columns: Set[str] = set()
    expr_to_output: Dict[str, str] = {}
    next_projected_columns: Dict[str, _StageColumnBinding] = {}
    hidden_order_columns: List[str] = []
    temp_names: Set[str] = set()
    node_entity_columns: Set[str] = set()
    distinct_identity_columns: List[str] = []

    for item in clause_items:
        output_name = item.alias or item.expression.text
        if output_name in available_columns:
            raise _unsupported(
                "Duplicate Cypher projection names are not yet supported in local lowering",
                field=stage.clause.kind,
                value=output_name,
                line=item.span.line,
                column=item.span.column,
            )
        _validate_row_expr_scope(
            item.expression.text,
            alias_targets={},
            active_match_alias=None,
            unwind_aliases=scope.row_columns,
            params=params,
            field=stage.clause.kind,
                line=item.span.line,
                column=item.span.column,
            )
        # On the bindings-row path, alias-prefixed column names (e.g. "tag.name") are literal
        # DataFrame column names.  _row_expr_arg would try to parse "tag" as an identifier and
        # fail.  Short-circuit: if the expression matches an allowed alias prefix, use the
        # expression text directly as a column reference string.
        alias_prefixed_shortcircuit = scope.allowed_match_aliases and any(
            item.expression.text.startswith(f"{a}.") for a in scope.allowed_match_aliases
        )
        if alias_prefixed_shortcircuit:
            runtime_expr: Any = item.expression.text
        else:
            rewritten_item = _rewrite_expr_to_projected_sources(
                item.expression,
                projected_columns=scope.projected_columns,
                params=params,
                alias_targets={},
                field=stage.clause.kind,
            )
            runtime_expr = _row_expr_arg(
                rewritten_item,
                params=params,
                alias_targets={},
                field=stage.clause.kind,
            )
        projection_items.append(
            (
                output_name,
                runtime_expr,
            )
        )
        available_columns.add(output_name)
        if item.expression.text in scope.node_entity_columns and (stage.clause.kind == "with" or stage.clause.distinct):
            projection_items.append((entity_id_column(output_name), entity_id_column(item.expression.text)))
            if stage.clause.kind == "with":
                node_entity_columns.add(output_name)
            else:
                distinct_identity_columns.append(entity_id_column(output_name))
        if isinstance(runtime_expr, str) and not alias_prefixed_shortcircuit:
            # alias-prefixed short-circuit expressions are literal DataFrame column names
            # that should not be re-resolved via projected_columns in subsequent stages.
            next_projected_columns[output_name] = _StageColumnBinding(kind="expr", source_name=runtime_expr)
        _add_output_mapping(
            expr_to_output,
            source_expr=item.expression.text,
            output_name=output_name,
            alias_name=item.alias,
        )

    if stage.order_by is not None and stage.clause.kind == "return":
        if stage.clause.distinct:
            for order_item in stage.order_by.items:
                if order_item.expression.text in available_columns or order_item.expression.text in expr_to_output:
                    continue
                raise _unsupported(
                    "Cypher RETURN DISTINCT with ORDER BY on non-returned columns is not yet supported in local lowering",
                    field="order_by",
                    value=order_item.expression.text,
                    line=order_item.span.line,
                    column=order_item.span.column,
                )
        for order_item in stage.order_by.items:
            if order_item.expression.text in available_columns or order_item.expression.text in expr_to_output:
                continue
            rewritten_item = _rewrite_expr_to_projected_sources(
                order_item.expression,
                projected_columns=scope.projected_columns,
                params=params,
                alias_targets={},
                field="order_by",
            )
            temp_name = _fresh_temp_name(temp_names, "__cypher_order__")
            runtime_expr = _row_expr_arg(
                rewritten_item,
                params=params,
                alias_targets={},
                field="order_by",
            )
            projection_items.append((temp_name, runtime_expr))
            available_columns.add(temp_name)
            hidden_order_columns.append(temp_name)
            if isinstance(runtime_expr, str):
                next_projected_columns[temp_name] = _StageColumnBinding(kind="expr", source_name=runtime_expr)
            expr_to_output[order_item.expression.text] = temp_name

    row_steps: List[ASTObject] = [projection_fn(projection_items)]
    if stage.clause.distinct:
        row_steps.append(distinct())
    if distinct_identity_columns:
        row_steps.append(drop_cols(distinct_identity_columns))
    if stage.where is not None:
        _validate_row_expr_scope(
            stage.where.text,
            alias_targets={},
            active_match_alias=None,
            unwind_aliases=available_columns,
            params=params,
            field="with.where",
            line=stage.where.span.line,
            column=stage.where.span.column,
        )
        row_steps.append(
            where_rows(
                expr=_row_expr_arg(
                    _rewrite_expr_to_projected_sources(
                        stage.where,
                        projected_columns=next_projected_columns,
                        params=params,
                        alias_targets={},
                        field="with.where",
                    ),
                    params=params,
                    alias_targets={},
                    field="with.where",
                )
            )
        )
    if stage.order_by is not None:
        row_steps.append(
            _lower_order_by_outputs(
                stage.order_by,
                available_columns=available_columns,
                expr_to_output=expr_to_output,
                params=params,
            )
        )
    _append_page_ops_values(
        row_steps,
        skip_clause=stage.skip,
        limit_clause=stage.limit,
        params=params,
    )

    if hidden_order_columns:
        visible_items = [
            (item.alias or item.expression.text, item.alias or item.expression.text)
            for item in clause_items
        ]
        row_steps.append(select(visible_items))
        for hidden_column in hidden_order_columns:
            available_columns.discard(hidden_column)
            next_projected_columns.pop(hidden_column, None)

    return row_steps, _StageScope(
        mode="row_columns",
        alias_targets={},
        active_alias=None,
        row_columns=set(available_columns),
        projected_columns=next_projected_columns,
        seed_rows=scope.seed_rows,
        relationship_count=scope.relationship_count,
        allowed_match_aliases=set(),
        node_entity_columns=node_entity_columns,
    )


def _lower_row_only_sequence_with_scope(
    query: CypherQuery,
    *,
    params: Optional[Mapping[str, Any]],
    initial_row_columns: AbstractSet[str],
    seed_rows: bool,
    procedure_call: Optional[CompiledCypherProcedureCall] = None,
) -> CompiledCypherQuery:
    row_steps: List[ASTObject] = [rows(table="nodes")]
    scope = _StageScope(
        mode="row_columns",
        alias_targets={},
        active_alias=None,
        row_columns=set(initial_row_columns),
        projected_columns={},
        seed_rows=seed_rows,
        relationship_count=0,
        allowed_match_aliases=set(),
    )

    for item in query.row_sequence:
        if isinstance(item, UnwindClause):
            if item.alias in scope.row_columns or item.alias in scope.projected_columns:
                raise _unsupported(
                    "Cypher UNWIND alias collides with an existing row column in this local subset",
                    field="unwind.alias",
                    value=item.alias,
                    line=item.span.line,
                    column=item.span.column,
                )
            rewritten_expr = _rewrite_expr_to_projected_sources(
                item.expression,
                projected_columns=scope.projected_columns,
                params=params,
                alias_targets={},
                field="unwind",
            )
            row_steps.append(
                unwind(
                    _row_expr_arg(
                        rewritten_expr,
                        params=params,
                        alias_targets={},
                        field="unwind",
                    ),
                    as_=item.alias,
                )
            )
            scope = _StageScope(
                mode="row_columns",
                alias_targets={},
                active_alias=None,
                row_columns=set(scope.row_columns) | {item.alias},
                projected_columns=dict(scope.projected_columns),
                seed_rows=scope.seed_rows,
                relationship_count=scope.relationship_count,
                allowed_match_aliases=set(),
            )
            continue

        stage_steps, scope = _lower_row_column_stage(item, scope=scope, params=params)
        row_steps.extend(stage_steps)

    empty_result_row = apply_ungrouped_aggregate_identity(row_steps)
    return CompiledCypherQuery(
        Chain(row_steps),
        seed_rows=seed_rows,
        procedure_call=procedure_call,
        post_processing=_normalize_post_processing(
            CompiledCypherPostProcessing(
                empty_result_row=empty_result_row,
            )
        ),
    )


def _lower_row_only_sequence(
    query: CypherQuery,
    *,
    params: Optional[Mapping[str, Any]],
) -> CompiledCypherQuery:
    return _lower_row_only_sequence_with_scope(
        query,
        params=params,
        initial_row_columns=set(),
        seed_rows=True,
    )


def _lower_row_column_aggregate_stage(
    stage: ProjectionStage,
    *,
    scope: _StageScope,
    params: Optional[Mapping[str, Any]],
    aggregate_specs: Sequence[_AggregateSpec],
    non_aggregate_items: Sequence[ReturnItem],
    post_aggregate_items: Sequence[_PostAggregateExprPlan],
) -> Tuple[List[ASTObject], _StageScope]:
    non_aggregate_items = _expand_row_column_star_items(
        non_aggregate_items,
        available_columns=scope.row_columns,
        clause_kind=stage.clause.kind,
    )
    projection_fn = with_ if stage.clause.kind == "with" else return_
    pre_items: List[Tuple[str, Any]] = []
    key_names: List[str] = []
    temp_names: Set[str] = set()
    available_columns: Set[str] = set()
    expr_to_output: Dict[str, str] = {}
    node_entity_columns: Set[str] = set()
    return_identity_columns: List[str] = []

    for item in non_aggregate_items:
        output_name = item.alias or item.expression.text
        if output_name in available_columns:
            raise _unsupported(
                "Duplicate Cypher projection names are not yet supported in local lowering",
                field=stage.clause.kind,
                value=output_name,
                line=item.span.line,
                column=item.span.column,
            )
        _validate_row_expr_scope(
            item.expression.text,
            alias_targets={},
            active_match_alias=None,
            unwind_aliases=scope.row_columns,
            params=params,
            field=stage.clause.kind,
            line=item.span.line,
            column=item.span.column,
        )
        pre_items.append(
            (
                output_name,
                _row_expr_arg(
                    item.expression,
                    params=params,
                    alias_targets={},
                    field=stage.clause.kind,
                ),
            )
        )
        key_names.append(output_name)
        available_columns.add(output_name)
        if item.expression.text in scope.node_entity_columns:
            pre_items.append((entity_id_column(output_name), entity_id_column(item.expression.text)))
            key_names.append(entity_id_column(output_name))
            if stage.clause.kind == "with":
                node_entity_columns.add(output_name)
            else:
                return_identity_columns.append(entity_id_column(output_name))
        _add_output_mapping(
            expr_to_output,
            source_expr=item.expression.text,
            output_name=output_name,
            alias_name=item.alias,
        )

    aggregations: List["AggSpec"] = []
    for agg_spec in aggregate_specs:
        if agg_spec.output_name in available_columns:
            raise _unsupported(
                "Duplicate Cypher projection names are not yet supported in local lowering",
                field=stage.clause.kind,
                value=agg_spec.output_name,
                line=agg_spec.span_line,
                column=agg_spec.span_column,
            )
        runtime_func, runtime_expr = _aggregate_runtime_spec(agg_spec, alias_targets={})
        if runtime_func == "count_distinct" and runtime_expr in scope.node_entity_columns:
            temp_name = _fresh_temp_name(temp_names, "__cypher_agg__")
            pre_items.append((temp_name, entity_id_column(runtime_expr)))
            aggregations.append((agg_spec.output_name, runtime_func, temp_name))
        elif runtime_expr is None:
            aggregations.append((agg_spec.output_name, runtime_func))
        else:
            expr_text_obj = ExpressionText(
                text=runtime_expr,
                span=SourceSpan(
                    line=agg_spec.span_line,
                    column=agg_spec.span_column,
                    end_line=agg_spec.span_line,
                    end_column=agg_spec.span_column,
                    start_pos=0,
                    end_pos=0,
                ),
            )
            _validate_row_expr_scope(
                runtime_expr,
                alias_targets={},
                active_match_alias=None,
                unwind_aliases=scope.row_columns,
                params=params,
                field=stage.clause.kind,
                line=agg_spec.span_line,
                column=agg_spec.span_column,
            )
            temp_name = _fresh_temp_name(temp_names, "__cypher_agg__")
            pre_items.append(
                (
                    temp_name,
                    _row_expr_arg(
                        expr_text_obj,
                        params=params,
                        alias_targets={},
                        field=stage.clause.kind,
                    ),
                )
            )
            aggregations.append((agg_spec.output_name, runtime_func, temp_name))
        available_columns.add(agg_spec.output_name)
        _add_output_mapping(
            expr_to_output,
            source_expr=agg_spec.source_text,
            output_name=agg_spec.output_name,
            alias_name=None,
        )

    row_steps: List[ASTObject] = []
    if key_names:
        if pre_items:
            row_steps.append(with_(pre_items))
        row_steps.append(group_by(key_names, aggregations))
    else:
        global_key = _fresh_temp_name(temp_names, "__cypher_group__")
        row_steps.append(with_([(global_key, 1)] + pre_items))
        row_steps.append(group_by([global_key], aggregations))
        available_columns = {agg.output_name for agg in aggregate_specs}
        expr_to_output = {agg.source_text: agg.output_name for agg in aggregate_specs}

    if return_identity_columns:
        row_steps.append(drop_cols(return_identity_columns))
    if post_aggregate_items:
        post_projection_items: List[Tuple[str, Any]] = []
        projected_columns: Set[str] = set()
        for item in non_aggregate_items:
            output_name = item.alias or item.expression.text
            post_projection_items.append((output_name, output_name))
            projected_columns.add(output_name)
        post_projection_items.extend((entity_id_column(name), entity_id_column(name)) for name in sorted(node_entity_columns))
        for agg_spec in aggregate_specs:
            if agg_spec.output_name.startswith("__cypher_postagg__"):
                continue
            if agg_spec.output_name in projected_columns:
                raise _unsupported(
                    "Duplicate Cypher projection names are not yet supported in local lowering",
                    field=stage.clause.kind,
                    value=agg_spec.output_name,
                    line=agg_spec.span_line,
                    column=agg_spec.span_column,
                )
            post_projection_items.append((agg_spec.output_name, agg_spec.output_name))
            projected_columns.add(agg_spec.output_name)
        for plan in post_aggregate_items:
            if plan.output_name in projected_columns:
                raise _unsupported(
                    "Duplicate Cypher projection names are not yet supported in local lowering",
                    field=stage.clause.kind,
                    value=plan.output_name,
                    line=plan.span_line,
                    column=plan.span_column,
                )
            post_projection_items.append(
                (
                    plan.output_name,
                    _row_expr_arg(
                        plan.expr,
                        params=params,
                        alias_targets={},
                        field=stage.clause.kind,
                    ),
                )
            )
            projected_columns.add(plan.output_name)
        row_steps.append(projection_fn(post_projection_items))
        available_columns = projected_columns
    elif not key_names:
        row_steps.append(projection_fn([(agg.output_name, agg.output_name) for agg in aggregate_specs]))
        available_columns = {agg.output_name for agg in aggregate_specs}

    if stage.where is not None:
        _validate_row_expr_scope(
            stage.where.text,
            alias_targets={},
            active_match_alias=None,
            unwind_aliases=available_columns,
            params=params,
            field="with.where",
            line=stage.where.span.line,
            column=stage.where.span.column,
        )
        row_steps.append(
            where_rows(
                expr=_row_expr_arg(
                    stage.where,
                    params=params,
                    alias_targets={},
                    field="with.where",
                )
            )
        )

    if stage.order_by is not None:
        row_steps.append(
            _lower_order_by_outputs(
                stage.order_by,
                available_columns=available_columns,
                expr_to_output=expr_to_output,
                params=params,
            )
        )
    _append_page_ops_values(
        row_steps,
        skip_clause=stage.skip,
        limit_clause=stage.limit,
        params=params,
    )
    return_columns_as_written(row_steps, stage.clause)

    return row_steps, _StageScope(
        mode="row_columns",
        alias_targets={},
        active_alias=None,
        row_columns=set(available_columns),
        projected_columns={},
        seed_rows=scope.seed_rows,
        relationship_count=scope.relationship_count,
        allowed_match_aliases=set(),
        node_entity_columns=node_entity_columns,
    )
