"""Initial MATCH row scope and match-alias projection and aggregate stages."""
from __future__ import annotations

from dataclasses import replace
from typing import AbstractSet, Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, cast
from typing_extensions import Literal
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from graphistry.compute.gfql.call.support import AggSpec

from graphistry.compute.ast import (
    ASTNode,
    ASTObject,
    distinct,
    drop_cols,
    group_by,
    return_,
    rows,
    unwind,
    where_rows,
    with_,
)
from graphistry.compute.exceptions import GFQLValidationError
from graphistry.compute.gfql.cypher.aggregate_bindings import (
    aggregate_runtime_spec as _aggregate_runtime_spec,
    requires_aggregate_bindings as _requires_aggregate_bindings,
)
from graphistry.compute.gfql.cypher.ast import (
    CypherQuery,
    ExpressionText,
    OrderByClause,
    ProjectionStage,
    ReturnClause,
    ReturnItem,
    SourceSpan,
)
from graphistry.compute.gfql.cypher.edge_property_columns import binding_rows
from graphistry.compute.gfql.cypher.lowering_aggregates import (
    _active_match_alias,
    _active_match_alias_for_stage,
    _aggregate_spec,
    _collect_aggregate_specs_for_clause,
    _forces_relationship_multiplicity_projection_bindings,
    _is_multi_source_match_alias_boundary_error,
    _match_relationship_count,
    _reject_unsound_relationship_multiplicity_aggregates_common,
    _validate_aggregate_expr_scope,
)
from graphistry.compute.gfql.cypher.lowering_common import _fresh_temp_name, _unsupported
from graphistry.compute.gfql.cypher.lowering_expr_validation import (
    _rewrite_alias_properties_to_outputs,
)
from graphistry.compute.gfql.cypher.lowering_expressions import (
    _expr_non_aggregate_match_aliases,
    _row_expr_arg,
    _validate_row_expr_scope,
)
from graphistry.compute.gfql.cypher.lowering_logical_plan import _apply_bound_scope_membership
from graphistry.compute.gfql.cypher.lowering_ordering import (
    _add_output_mapping,
    _append_page_ops,
    _append_page_ops_values,
    _lower_order_by_clause,
    _lower_order_by_outputs,
    _validate_with_projection_aliasing,
    _whole_row_group_entity_expr,
    _whole_row_group_key_expr,
)
from graphistry.compute.gfql.cypher.lowering_patterns import (
    _alias_table,
    _alias_target,
    _binding_row_aliases_for_entity_metadata,
    _binding_row_aliases_for_match,
    _binding_row_aliases_for_multi_alias_whole_row_node_projection,
    _binding_row_aliases_for_row_where,
    _merged_match_clause,
)
from graphistry.compute.gfql.cypher.lowering_types import (
    LoweredCypherMatch,
    ResultProjectionPlan,
    _AggregateSpec,
    _ProjectionPlan,
    _StageColumnBinding,
    _StageScope,
)
from graphistry.compute.gfql.cypher.lowering_where import (
    _append_match_row_where,
    _append_shortest_path_plain_match_filter,
)
from graphistry.compute.gfql.cypher.reentry import scope as _reentry_scope
from graphistry.compute.gfql.cypher.return_order import return_columns_as_written
from graphistry.compute.gfql.same_path_types import entity_id_column


def _lower_projection_chain(
    query: CypherQuery,
    lowered: LoweredCypherMatch,
    *,
    params: Optional[Mapping[str, Any]],
    plan: Optional[_ProjectionPlan] = None,
    bound_visible_aliases: AbstractSet[str] = frozenset(),
    semantic_entity_kinds: Optional[Mapping[str, Literal["node", "edge", "scalar"]]] = None,
) -> List[ASTObject]:
    from graphistry.compute.gfql.cypher import projection_planning as _projection

    alias_targets = _alias_target(lowered.query)
    binding_row_aliases = _binding_row_aliases_for_match(query.match, alias_targets=alias_targets)
    binding_row_aliases.update(
        _binding_row_aliases_for_entity_metadata(query.return_, alias_targets=alias_targets),
        _binding_row_aliases_for_row_where(lowered.row_where, alias_targets=alias_targets, params=params),
    )
    binding_row_aliases.update(
        _reentry_scope._binding_row_aliases_for_hidden_reentry_refs(
            unwinds=query.unwinds,
            clause=query.return_,
            order_by_clause=query.order_by,
            alias_targets=alias_targets,
            params=params,
        )
    )
    pre_scope_binding_row_aliases = set(binding_row_aliases)
    binding_row_aliases = _apply_bound_scope_membership(
        binding_row_aliases,
        alias_targets=alias_targets,
        bound_visible_aliases=bound_visible_aliases,
    )
    if plan is None:
        try:
            active = _active_match_alias(
                query,
                alias_targets=alias_targets,
                allowed_match_aliases=binding_row_aliases or None,
                params=params,
            )
        except GFQLValidationError as exc:
            active = next(iter(alias_targets)) if alias_targets else None
            _multi_alias_exc: Optional[GFQLValidationError] = exc
        else:
            _multi_alias_exc = None
        plan = _projection._build_projection_plan(
            query.return_,
            alias_targets=alias_targets,
            active_alias=active,
            params=params,
            semantic_entity_kinds=semantic_entity_kinds,
        )
        if _multi_alias_exc is not None:
            if not _projection._can_lower_multi_alias_projection_bindings(plan, alias_targets=alias_targets):
                raise _multi_alias_exc

    relationship_count, final_whole_node_binding_rows, force_multiplicity_bindings = (
        _projection._whole_node_projection_routing(query, plan=plan, alias_targets=alias_targets))
    allowed_match_aliases = ({plan.source_alias} | plan.all_source_aliases | binding_row_aliases) if plan.all_source_aliases is not None else binding_row_aliases
    if force_multiplicity_bindings:
        allowed_match_aliases = allowed_match_aliases | set(alias_targets.keys())
    if (
        final_whole_node_binding_rows
        or plan.all_source_aliases is not None
        or force_multiplicity_bindings
        or pre_scope_binding_row_aliases
        or lowered.row_pre_filters
    ):
        row_steps: List[ASTObject] = [binding_rows(lowered.query, query, alias_targets, params)]
    else:
        row_steps = [rows(table=plan.table, source=plan.source_alias)]
    _append_match_row_where(
        row_steps,
        lowered=lowered,
        alias_targets=alias_targets,
        active_alias=plan.source_alias,
        allowed_match_aliases=(allowed_match_aliases | pre_scope_binding_row_aliases) or None,
        params=params,
    )
    _append_shortest_path_plain_match_filter(
        row_steps,
        query=query,
        params=params,
        binding_rows_active=bool(binding_row_aliases),
    )

    if not plan.whole_row_output_names:
        row_steps.append((with_ if plan.clause_kind == "with" else return_)(plan.projection_items))
    elif final_whole_node_binding_rows and plan.projection_items:
        row_steps.append(with_(_projection._whole_node_distinct_temporary_items(plan), extend=True))

    if query.return_.distinct:
        visible_distinct_keys = (
            _projection._whole_node_distinct_keys(plan)
            if final_whole_node_binding_rows else None
        )
        row_steps.append(distinct(subset=visible_distinct_keys))
        if final_whole_node_binding_rows and plan.projection_items:
            row_steps.append(drop_cols(_projection._whole_node_distinct_temporary_names(plan)))
    if query.order_by is not None:
        row_steps.append(
            _lower_order_by_clause(
                query.order_by,
                plan=plan,
                alias_targets=alias_targets,
                params=params,
            )
        )
    _append_page_ops(row_steps, query=query, params=params)
    if pre_scope_binding_row_aliases or lowered.row_pre_filters:
        return row_steps
    return lowered.query + row_steps


def _build_initial_row_scope(
    query: CypherQuery,
    lowered: LoweredCypherMatch,
    *,
    stage_clause: ReturnClause,
    stage_order_by: Optional[OrderByClause],
    params: Optional[Mapping[str, Any]],
    bound_visible_aliases: AbstractSet[str] = frozenset(),
    semantic_entity_kinds: Optional[Mapping[str, Literal["node", "edge", "scalar"]]] = None,
) -> Tuple[List[ASTObject], _StageScope]:
    from graphistry.compute.gfql.cypher import projection_planning as _projection

    alias_targets = _alias_target(lowered.query) if query.match is not None else {}
    merged_match = _merged_match_clause(query)
    relationship_count = _match_relationship_count(merged_match) if merged_match is not None else 0
    binding_row_aliases = _binding_row_aliases_for_match(query.match, alias_targets=alias_targets)
    binding_row_aliases.update(
        _binding_row_aliases_for_entity_metadata(
            stage_clause,
            alias_targets=alias_targets,
        )
    )
    stage_aggregate_specs = _collect_aggregate_specs_for_clause(
        stage_clause,
        params=params,
        alias_targets=alias_targets,
    )
    # Admit first-stage multi-alias non-aggregate WITH projections (shape A)
    # by routing through the bindings-row path when multiple MATCH node aliases are
    # referenced together in scalar expressions.
    stage_has_aggregates = bool(stage_aggregate_specs)
    if (
        not stage_has_aggregates
        and len(alias_targets) > 1
    ):
        stage_non_aggregate_refs: Set[str] = set()
        for item in stage_clause.items:
            expr_text = item.expression.text
            if expr_text == "*":
                continue
            # Keep whole-row alias pipelines on the existing conservative path.
            # This admission is scoped to multi-alias scalar/property projections.
            if expr_text in alias_targets:
                continue
            stage_non_aggregate_refs.update(
                _expr_non_aggregate_match_aliases(
                    expr_text,
                    alias_targets=alias_targets,
                    params=params,
                    field=stage_clause.kind,
                    line=item.span.line,
                    column=item.span.column,
                )
            )
        if len(stage_non_aggregate_refs) > 1 and all(
            isinstance(alias_targets.get(alias), ASTNode)
            for alias in stage_non_aggregate_refs
        ):
            binding_row_aliases.update(stage_non_aggregate_refs)
    # For connected non-cartesian MATCH, allow first-stage multi-whole-row node
    # projections to use bindings rows.
    if not binding_row_aliases:
        binding_row_aliases.update(
            _binding_row_aliases_for_multi_alias_whole_row_node_projection(
                query,
                clause=stage_clause,
                alias_targets=alias_targets,
            )
        )
    if (
        not binding_row_aliases
        and not stage_has_aggregates
        and _forces_relationship_multiplicity_projection_bindings(
            query,
            alias_targets=alias_targets,
            relationship_count=relationship_count,
            items=stage_clause.items,
            order_by=stage_order_by,
            bag_preserving_whole_row_aliases=(
                {
                    item.expression.text
                    for item in stage_clause.items
                    if item.expression.text in alias_targets
                }
                if query.return_is_reentry_carry
                else frozenset()
            ),
        )
    ):
        binding_row_aliases = set(alias_targets.keys())
    if _requires_aggregate_bindings(
        aggregate_specs=stage_aggregate_specs,
        relationship_count=relationship_count,
        clause=stage_clause,
        alias_targets=alias_targets,
        params=params,
    ):
        return_has_whole_row_alias = any(
            item.expression.text in alias_targets
            for item in query.return_.items
        )
        if len(query.with_stages) == 1 and not return_has_whole_row_alias:
            binding_row_aliases = set(alias_targets.keys())
    binding_row_aliases.update(
        _binding_row_aliases_for_row_where(
            lowered.row_where,
            alias_targets=alias_targets,
            params=params,
        )
    )
    # Hidden reentry property references (for example `c2.__cypher_reentry_bid__`)
    # must run on bindings rows so carry columns survive trailing WITH narrowing.
    binding_row_aliases.update(
        _reentry_scope._binding_row_aliases_for_hidden_reentry_refs(
            unwinds=query.unwinds,
            clause=stage_clause,
            order_by_clause=stage_order_by,
            alias_targets=alias_targets,
            params=params,
        )
    )
    binding_row_aliases = _apply_bound_scope_membership(
        binding_row_aliases,
        alias_targets=alias_targets,
        bound_visible_aliases=bound_visible_aliases,
    )
    try:
        active_match_alias = _active_match_alias_for_stage(
            unwinds=query.unwinds,
            clause=stage_clause,
            order_by_clause=stage_order_by,
            alias_targets=alias_targets,
            allowed_match_aliases=binding_row_aliases or None,
            params=params,
        )
    except GFQLValidationError as exc:
        if not _is_multi_source_match_alias_boundary_error(exc, alias_targets=alias_targets):
            raise
        whole_row_alias_refs = {
            item.expression.text for item in stage_clause.items if item.expression.text in alias_targets
        }
        if len(whole_row_alias_refs) < 2:
            raise
        fallback_alias = next(iter(alias_targets)) if alias_targets else None
        try:
            fallback_plan = _projection._build_projection_plan(
                stage_clause,
                alias_targets=alias_targets,
                active_alias=fallback_alias,
                params=params,
                semantic_entity_kinds=semantic_entity_kinds,
            )
        except GFQLValidationError:
            raise exc
        if not _projection._can_lower_multi_alias_projection_bindings(fallback_plan, alias_targets=alias_targets):
            raise exc
        active_match_alias = fallback_plan.source_alias
    seed_rows = query.match is None

    if active_match_alias is None:
        row_steps: List[ASTObject] = [rows(table="nodes")]
        scope_mode: Literal["match_alias", "row_columns"] = "row_columns"
    elif binding_row_aliases or lowered.row_pre_filters:
        row_steps = [binding_rows(lowered.query, query, alias_targets, params)]
        scope_mode = "match_alias"
    else:
        table = cast(
            Literal["nodes", "edges"],
            _alias_table(
                alias_targets[active_match_alias],
                alias=active_match_alias,
                line=stage_clause.span.line,
                column=stage_clause.span.column,
                semantic_entity_kinds=semantic_entity_kinds,
            ),
        )
        row_steps = [rows(table=table, source=active_match_alias)]
        scope_mode = "match_alias"
    _append_match_row_where(
        row_steps,
        lowered=lowered,
        alias_targets=alias_targets,
        active_alias=active_match_alias,
        allowed_match_aliases=binding_row_aliases or None,
        params=params,
    )
    _append_shortest_path_plain_match_filter(
        row_steps,
        query=query,
        params=params,
        binding_rows_active=bool(binding_row_aliases),
    )

    unwind_aliases: Set[str] = set()
    for unwind_clause in query.unwinds:
        if unwind_clause.alias in alias_targets or unwind_clause.alias in unwind_aliases:
            raise _unsupported(
                "Cypher UNWIND alias collides with an existing alias in this local subset",
                field="unwind.alias",
                value=unwind_clause.alias,
                line=unwind_clause.span.line,
                column=unwind_clause.span.column,
            )
        _validate_row_expr_scope(
            unwind_clause.expression.text,
            alias_targets=alias_targets,
            active_match_alias=active_match_alias,
            allowed_match_aliases=binding_row_aliases or None,
            unwind_aliases=unwind_aliases,
            params=params,
            field="unwind",
            line=unwind_clause.span.line,
            column=unwind_clause.span.column,
        )
        row_steps.append(
            unwind(
                _row_expr_arg(
                    unwind_clause.expression,
                    params=params,
                    alias_targets=alias_targets,
                    field="unwind",
                ),
                as_=unwind_clause.alias,
            )
        )
        unwind_aliases.add(unwind_clause.alias)

    return row_steps, _StageScope(
            mode=scope_mode,
            alias_targets=dict(alias_targets),
            active_alias=active_match_alias,
            allowed_match_aliases=set(binding_row_aliases),
            row_columns=set(unwind_aliases),
            projected_columns={},
            seed_rows=seed_rows,
            relationship_count=relationship_count,
        )


def _lower_match_alias_stage(
    stage: ProjectionStage,
    *,
    scope: _StageScope,
    params: Optional[Mapping[str, Any]],
    final_stage: bool,
    semantic_entity_kinds: Optional[Mapping[str, Literal["node", "edge", "scalar"]]] = None,
) -> Tuple[List[ASTObject], _StageScope, Optional[ResultProjectionPlan]]:
    from graphistry.compute.gfql.cypher import projection_planning as _projection

    _validate_with_projection_aliasing(stage)
    if scope.active_alias is None:
        raise _unsupported(
            "Cypher row expressions cannot reference MATCH aliases when no row source is active",
            field=stage.clause.kind,
            value=[item.expression.text for item in stage.clause.items],
            line=stage.clause.span.line,
            column=stage.clause.span.column,
        )
    if scope.row_columns:
        raise _unsupported(
            "Cypher WITH pipelines that mix MATCH aliases with UNWIND-produced row columns are not yet supported",
            field=stage.clause.kind,
            value=sorted(scope.row_columns),
            line=stage.clause.span.line,
            column=stage.clause.span.column,
        )

    aggregate_specs: List[_AggregateSpec] = []
    non_aggregate_items: List[ReturnItem] = []
    for item in stage.clause.items:
        agg_spec = _aggregate_spec(item, params=params, alias_targets=scope.alias_targets)
        if agg_spec is None:
            non_aggregate_items.append(item)
        else:
            aggregate_specs.append(agg_spec)

    if aggregate_specs:
        return _lower_match_alias_aggregate_stage(
            stage,
            scope=scope,
            params=params,
            aggregate_specs=aggregate_specs,
            non_aggregate_items=non_aggregate_items,
            final_stage=final_stage,
        )

    plan = _projection._build_projection_plan(
        stage.clause,
        alias_targets=scope.alias_targets,
        active_alias=scope.active_alias,
        projected_columns=scope.projected_columns,
        params=params,
        semantic_entity_kinds=semantic_entity_kinds,
    )
    row_steps: List[ASTObject] = []
    defer_return_projection = False
    order_projection_items = list(plan.projection_items)
    order_plan: _ProjectionPlan = plan
    if stage.order_by is not None:
        order_plan = _projection._plan_with_visible_projected_columns(plan, scope.projected_columns)
        order_output_names = _projection._projection_output_names(plan)
        for order_item in stage.order_by.items:
            try:
                order_alias, order_prop = _projection._projection_ref_from_expr(
                    order_item.expression.text,
                    alias_targets=scope.alias_targets,
                    params=params,
                    field="order_by",
                    line=order_item.span.line,
                    column=order_item.span.column,
                )
            except GFQLValidationError:
                continue
            if (
                order_prop is None
                and order_alias is not None
                and order_alias not in order_output_names
                and order_alias in order_plan.available_columns
                and order_alias in scope.projected_columns
            ):
                order_binding = scope.projected_columns[order_alias]
                if order_binding.source_name is not None:
                    order_projection_items.append((order_alias, order_binding.source_name))
                    order_output_names.add(order_alias)
        order_plan = replace(order_plan, projection_items=order_projection_items)
    if not plan.whole_row_output_names:
        projection_fn = with_ if stage.clause.kind == "with" else return_
        if (
            stage.clause.kind == "return"
            and stage.order_by is not None
            and not stage.clause.distinct
        ):
            # Keep pre-existing columns alive for ORDER BY references that are
            # intentionally not part of the final RETURN projection.
            row_steps.append(with_(order_projection_items, extend=True))
            defer_return_projection = True
        else:
            row_steps.append(projection_fn(plan.projection_items))
    elif scope.allowed_match_aliases and plan.projection_items:
        # Mixed case: whole-row aliases + scalar items on a bindings-row table.
        # Use extend mode to add scalar columns without dropping the existing
        # alias-prefixed bindings columns.
        row_steps.append(with_(plan.projection_items, extend=True))
    if stage.clause.distinct:
        row_steps.append(distinct())
    if stage.where is not None:
        where_expr = stage.where
        if not plan.whole_row_output_names:
            where_expr = ExpressionText(
                text=_rewrite_alias_properties_to_outputs(
                    stage.where.text,
                    source_alias=plan.source_alias,
                    property_outputs=plan.projected_property_outputs,
                    params=params,
                    alias_targets=scope.alias_targets,
                    field="with.where",
                    line=stage.where.span.line,
                    column=stage.where.span.column,
                ),
                span=stage.where.span,
            )
        _validate_row_expr_scope(
            stage.where.text,
            alias_targets=scope.alias_targets,
            active_match_alias=scope.active_alias,
            allowed_match_aliases=scope.allowed_match_aliases or None,
            unwind_aliases=set(),
            params=params,
            field="with.where",
            line=stage.where.span.line,
            column=stage.where.span.column,
        )
        row_steps.append(
            where_rows(
                expr=_row_expr_arg(
                    where_expr,
                    params=params,
                    alias_targets=scope.alias_targets,
                    field="with.where",
                )
            )
        )
    if stage.order_by is not None:
        row_steps.append(
            _lower_order_by_clause(
                stage.order_by,
                plan=order_plan,
                alias_targets=scope.alias_targets,
                params=params,
            )
        )
    _append_page_ops_values(
        row_steps,
        skip_clause=stage.skip,
        limit_clause=stage.limit,
        params=params,
    )
    if defer_return_projection:
        row_steps.append(return_([(name, name) for name, _ in plan.projection_items]))

    if plan.whole_row_output_names:
        # In extend mode (bindings-row path), scalar columns land in the DataFrame under
        # their output_name after with_(extend=True).  Using kind="property" would cause the
        # next stage to form f"{active_alias}.{source_name}" as the runtime expression, which
        # double-qualifies the column (e.g. "tag.cd" instead of "cd").  Use kind="expr" with
        # source_name=output_name so the next stage resolves it as a direct DataFrame column.
        extend_mode = bool(scope.allowed_match_aliases)
        next_projected_columns = {
            column.output_name: _StageColumnBinding(
                kind="expr" if extend_mode else cast(Literal["property", "expr"], column.kind),
                source_name=column.output_name if extend_mode else cast(str, column.source_name),
            )
            for column in plan.projection_columns
            if column.source_name is not None and column.kind in {"property", "expr"}
        }
        next_scope = _StageScope(
            mode="match_alias",
            alias_targets=scope.alias_targets,
            active_alias=plan.source_alias,
            allowed_match_aliases=set(scope.allowed_match_aliases),
            row_columns=set(),
            projected_columns=next_projected_columns,
            seed_rows=scope.seed_rows,
            relationship_count=scope.relationship_count,
        )
    else:
        next_scope = _StageScope(
            mode="row_columns",
            alias_targets={},
            active_alias=None,
            allowed_match_aliases=set(),
            row_columns=set(plan.available_columns),
            projected_columns={},
            seed_rows=scope.seed_rows,
            relationship_count=scope.relationship_count,
        )

    result_projection = _projection._result_projection_plan(plan, alias_targets=scope.alias_targets) if final_stage else None
    return row_steps, next_scope, result_projection


def _lower_match_alias_aggregate_stage(
    stage: ProjectionStage,
    *,
    scope: _StageScope,
    params: Optional[Mapping[str, Any]],
    aggregate_specs: Sequence[_AggregateSpec],
    non_aggregate_items: Sequence[ReturnItem],
    final_stage: bool,
) -> Tuple[List[ASTObject], _StageScope, Optional[ResultProjectionPlan]]:
    from graphistry.compute.gfql.cypher import projection_planning as _projection

    active_alias = scope.active_alias
    if active_alias is None:
        raise _unsupported(
            "Cypher aggregate row lowering requires an active MATCH alias",
            field=stage.clause.kind,
            value=[item.expression.text for item in stage.clause.items],
            line=stage.clause.span.line,
            column=stage.clause.span.column,
        )

    projection_fn = with_ if stage.clause.kind == "with" else return_
    # On the bindings-row path (allowed_match_aliases populated), the row
    # table preserves per-row multiplicity from the MATCH, so relationship-
    # count aggregation guards do not apply.
    if not scope.allowed_match_aliases:
        _reject_unsound_relationship_multiplicity_aggregates_common(
            aggregate_specs=aggregate_specs,
            alias_targets=scope.alias_targets,
            active_match_alias=active_alias,
            relationship_count=scope.relationship_count,
            field=stage.clause.kind,
            value=[item.expression.text for item in stage.clause.items],
            line=stage.clause.span.line,
            column=stage.clause.span.column,
        )
    pre_items: List[Tuple[str, Any]] = []
    key_names: List[str] = []
    temp_names: Set[str] = set()
    available_columns: Set[str] = set()
    expr_to_output: Dict[str, str] = {}
    projected_property_outputs: Dict[str, str] = {}
    output_to_source_property: Dict[str, str] = {}
    hidden_group_key_names: Set[str] = set()
    whole_row_group_aliases: List[str] = []
    node_entity_columns: Set[str] = set()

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
        if item.expression.text in scope.alias_targets:
            alias_name = item.expression.text
            if alias_name != active_alias:
                if not scope.allowed_match_aliases:
                    raise _unsupported(
                        "Cypher aggregate whole-row grouping currently supports the active MATCH alias only",
                        field=stage.clause.kind,
                        value=item.expression.text,
                        line=item.span.line,
                        column=item.span.column,
                    )
                if alias_name not in scope.allowed_match_aliases:
                    raise _unsupported(
                        "Cypher aggregate whole-row grouping alias is not available in the active bindings-row scope",
                        field=stage.clause.kind,
                        value=item.expression.text,
                        line=item.span.line,
                        column=item.span.column,
                    )
            hidden_key_name = _fresh_temp_name(temp_names, "__cypher_group_key__")
            raw_key_expr = _whole_row_group_key_expr(
                alias_name,
                alias_targets=scope.alias_targets,
                field=stage.clause.kind,
                line=item.span.line,
                column=item.span.column,
            )
            if scope.allowed_match_aliases:
                key_expr = f"{alias_name}.{raw_key_expr}"
                pre_items.append((hidden_key_name, key_expr))
                key_names.append(hidden_key_name)
                hidden_group_key_names.add(hidden_key_name)
                if alias_name not in whole_row_group_aliases:
                    whole_row_group_aliases.append(alias_name)
            else:
                key_expr = raw_key_expr
                carries_node_id = not final_stage and isinstance(scope.alias_targets.get(alias_name), ASTNode)
                if carries_node_id:
                    hidden_key_name = entity_id_column(output_name)
                    node_entity_columns.add(output_name)
                pre_items.append((hidden_key_name, key_expr))
                pre_items.append(
                    (
                        output_name,
                        _whole_row_group_entity_expr(
                            alias_name,
                            alias_targets=scope.alias_targets,
                            field=stage.clause.kind,
                            line=item.span.line,
                            column=item.span.column,
                        ),
                    )
                )
                key_names.extend([hidden_key_name, output_name])
                if not carries_node_id:
                    hidden_group_key_names.add(hidden_key_name)
                available_columns.add(output_name)
            _add_output_mapping(
                expr_to_output,
                source_expr=item.expression.text,
                output_name=output_name,
                alias_name=item.alias,
            )
            continue
        _validate_row_expr_scope(
            item.expression.text,
            alias_targets=scope.alias_targets,
            active_match_alias=active_alias,
            allowed_match_aliases=scope.allowed_match_aliases or None,
            unwind_aliases=set(),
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
                    alias_targets=scope.alias_targets,
                    field=stage.clause.kind,
                ),
            )
        )
        key_names.append(output_name)
        available_columns.add(output_name)
        _add_output_mapping(
            expr_to_output,
            source_expr=item.expression.text,
            output_name=output_name,
            alias_name=item.alias,
        )
        try:
            alias_name, prop = _projection._projection_ref_from_expr(
                item.expression.text,
                alias_targets=scope.alias_targets,
                field=stage.clause.kind,
                line=item.span.line,
                column=item.span.column,
            )
        except GFQLValidationError:
            continue
        if alias_name == active_alias and prop is not None:
            projected_property_outputs.setdefault(prop, output_name)
            output_to_source_property[output_name] = prop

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
        _validate_aggregate_expr_scope(
            agg_spec,
            alias_targets=scope.alias_targets,
            active_match_alias=active_alias,
            allowed_match_aliases=scope.allowed_match_aliases or None,
            unwind_aliases=set(),
            params=params,
            field=stage.clause.kind,
        )
        runtime_func, runtime_expr = _aggregate_runtime_spec(
            agg_spec,
            alias_targets=scope.alias_targets,
            binding_rows=bool(scope.allowed_match_aliases),
        )
        if runtime_expr is None:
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
            temp_name = _fresh_temp_name(temp_names, "__cypher_agg__")
            pre_items.append(
                (
                    temp_name,
                    _row_expr_arg(
                        expr_text_obj,
                        params=params,
                        alias_targets=scope.alias_targets,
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

    bindings_row_path = bool(scope.allowed_match_aliases)
    alias_key_prefixes = [f"{alias_name}." for alias_name in whole_row_group_aliases] if whole_row_group_aliases else None

    row_steps: List[ASTObject] = []
    if key_names:
        if pre_items:
            row_steps.append(with_(pre_items, extend=bindings_row_path))
        row_steps.append(group_by(key_names, aggregations, key_prefixes=alias_key_prefixes))
    else:
        global_key = _fresh_temp_name(temp_names, "__cypher_group__")
        row_steps.append(with_([(global_key, 1)] + pre_items))
        row_steps.append(group_by([global_key], aggregations, key_prefixes=alias_key_prefixes))
        row_steps.append(projection_fn([(agg.output_name, agg.output_name) for agg in aggregate_specs]))
        available_columns = {agg.output_name for agg in aggregate_specs}
        expr_to_output = {agg.source_text: agg.output_name for agg in aggregate_specs}
        projected_property_outputs = {}
        output_to_source_property = {}

    if hidden_group_key_names:
        # Drop the temporary group-key columns and the entity blob columns that were only needed
        # for grouping.  On the bindings-row path we keep alias-prefixed property columns
        # (e.g. "tag.name") by using drop_cols instead of an explicit select projection so those
        # columns remain available for subsequent RETURN/WITH stages.
        if bindings_row_path:
            # Drop the temp group-key column(s).  Entity blob columns were never created
            # on this path; alias.* property columns survive as group-by keys.
            cols_to_drop = list(hidden_group_key_names)
            row_steps.append(drop_cols(cols_to_drop))
            agg_output_names = {agg.output_name for agg in aggregate_specs}
            if final_stage:
                # Final stage: project explicitly to only the named output columns.
                visible_projection_items = [(item.alias or item.expression.text, item.alias or item.expression.text) for item in non_aggregate_items if item.expression.text not in scope.alias_targets]
                visible_projection_items.extend((agg.output_name, agg.output_name) for agg in aggregate_specs)
                row_steps.append(projection_fn(visible_projection_items))
                available_columns = {name for name, _ in visible_projection_items}
            else:
                available_columns = agg_output_names  # alias.* cols available at runtime
        else:
            entity_output_names = [
                item.alias or item.expression.text
                for item in non_aggregate_items
                if item.expression.text in scope.alias_targets
            ]
            cols_to_drop = list(hidden_group_key_names) + entity_output_names
            visible_projection_items = [(item.alias or item.expression.text, item.alias or item.expression.text) for item in non_aggregate_items]
            visible_projection_items.extend((agg.output_name, agg.output_name) for agg in aggregate_specs)
            row_steps.append(projection_fn(visible_projection_items))
            agg_output_names = {agg.output_name for agg in aggregate_specs}
            non_agg_output_names = {item.alias or item.expression.text for item in non_aggregate_items}
            available_columns = (agg_output_names | non_agg_output_names) - set(cols_to_drop)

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

    # On the bindings-row path, propagate allowed_match_aliases so the next stage's
    # _validate_row_expr_scope accepts "tag.name"-style references.
    next_allowed_match_aliases = scope.allowed_match_aliases if bindings_row_path else set()

    return row_steps, _StageScope(
        mode="row_columns",
        alias_targets={},
        active_alias=None,
        allowed_match_aliases=next_allowed_match_aliases,
        row_columns=set(available_columns),
        projected_columns={},
        seed_rows=scope.seed_rows,
        relationship_count=scope.relationship_count,
        node_entity_columns=node_entity_columns,
    ), None if final_stage else None
