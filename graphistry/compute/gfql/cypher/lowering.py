"""Cypher lowering entry points. Definitions live in the ``lowering_*`` modules and are re-exported here."""
from __future__ import annotations

from dataclasses import replace
from typing import (
    AbstractSet,
    Any,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
    cast,
)
from typing_extensions import Literal
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from graphistry.compute.gfql.call.support import AggSpec

from graphistry.compute.ast import (
    ASTCall,
    ASTEdge,
    ASTNode,
    ASTObject,
    count_table,
    distinct,
    drop_cols,
    group_by,
    return_,
    rows,
    serialize_binding_ops,
    unwind,
    with_,
)
from graphistry.compute.chain import Chain
from graphistry.compute.exceptions import ErrorCode, GFQLValidationError
from graphistry.compute.gfql.cypher.aggregate_bindings import (
    aggregate_runtime_spec as _aggregate_runtime_spec,
    distinct_aggregate_expr_text as _distinct_aggregate_expr_text,
    per_path_aggregate_bindings_apply as _per_path_aggregate_bindings_apply,
    requires_aggregate_bindings as _requires_aggregate_bindings,
)
from graphistry.compute.gfql.cypher.aggregate_identity import (
    apply_ungrouped_aggregate_identity,
    identity_row_after_paging,
)
from graphistry.compute.gfql.cypher.ast import (
    CypherGraphQuery,
    CypherParams,
    CypherQuery,
    CypherUnionQuery,
    ExpressionText,
    ProjectionStage,
    ReturnItem,
    SourceSpan,
)
from graphistry.compute.gfql.cypher.ast_normalizer import ASTNormalizer
from graphistry.compute.gfql.cypher.edge_property_columns import binding_edge_property_columns
from graphistry.compute.gfql.cypher.expression_text import render_expr_node as _render_expr_node
from graphistry.compute.gfql.cypher.lowering_aggregates import (
    _SyntheticRowGraph,
    _active_match_alias,
    _active_match_alias_for_stage as _active_match_alias_for_stage,
    _aggregate_spec,
    _aggregate_spec_from_function_call as _aggregate_spec_from_function_call,
    _binding_prop_alias_set,
    _binds_one_route_per_pair_undirected as _binds_one_route_per_pair_undirected,
    _clause_has_mixed_aggregate_item,
    _collect_aggregate_specs_for_clause as _collect_aggregate_specs_for_clause,
    _empty_aggregate_row,
    _evaluate_empty_projection_row,
    _expr_has_aggregate as _expr_has_aggregate,
    _forces_relationship_multiplicity_projection_bindings,
    _is_multi_source_match_alias_boundary_error as _is_multi_source_match_alias_boundary_error,
    _is_pure_aggregate_call as _is_pure_aggregate_call,
    _is_pure_count_star_shortcircuit,
    _match_relationship_count,
    _post_aggregate_expr_plan,
    _projection_ref_from_expr_safe,
    _reject_unsound_relationship_multiplicity_aggregates,
    _reject_unsound_relationship_multiplicity_aggregates_common as _reject_unsound_relationship_multiplicity_aggregates_common,
    _return_references_only_bound_aliases,
    _return_references_optional_only_alias,
    _sole_leading_optional_match as _sole_leading_optional_match,
    _starts_from_one_empty_row,
    _validate_aggregate_expr_scope,
    _where_uses_optional_only_label_predicate,
)
from graphistry.compute.gfql.cypher.lowering_alias_guards import (
    _check_query_projection_exprs as _check_query_projection_exprs,
    _entity_alias_kinds_not_shadowed_by_unwind as _entity_alias_kinds_not_shadowed_by_unwind,
    _named_path_aliases as _named_path_aliases,
    _pattern_entity_alias_kinds as _pattern_entity_alias_kinds,
    _reentry_carried_aliases as _reentry_carried_aliases,
    _reject_named_path_alias_references,
    _reject_variable_length_relationship_alias_path_carriers,
    _reject_with_rebind_onto_live_alias,
    _variable_length_relationship_aliases as _variable_length_relationship_aliases,
)
from graphistry.compute.gfql.cypher.lowering_call_graph import (
    _compile_call_query,
    _compile_graph_bindings,
    _compile_graph_constructor,
    _compile_graph_residual_filters as _compile_graph_residual_filters,
    _cypher_return_output_names,
)
from graphistry.compute.gfql.cypher.lowering_common import (
    _CYPHER_BARE_LABEL_PREDICATE_RE as _CYPHER_BARE_LABEL_PREDICATE_RE,
    _CYPHER_BARE_WHERE_GROUPED_ALIAS_RE as _CYPHER_BARE_WHERE_GROUPED_ALIAS_RE,
    _CYPHER_CHAINED_COMPARISON_RE as _CYPHER_CHAINED_COMPARISON_RE,
    _CYPHER_ENTITY_KEYS_RE as _CYPHER_ENTITY_KEYS_RE,
    _CYPHER_ENTITY_METADATA_RE as _CYPHER_ENTITY_METADATA_RE,
    _CYPHER_LABEL_PREDICATE_RE as _CYPHER_LABEL_PREDICATE_RE,
    _CYPHER_PARAM_RE as _CYPHER_PARAM_RE,
    _CYPHER_PARAM_TOKEN_RE as _CYPHER_PARAM_TOKEN_RE,
    _MAX_MATCH_CLAUSES as _MAX_MATCH_CLAUSES,
    _ZONED_ISO_TEMPORAL_TEXT_RE as _ZONED_ISO_TEMPORAL_TEXT_RE,
    _fresh_temp_name,
    _reject_excessive_match_clauses,
    _rewrite_unquoted_expr_segments as _rewrite_unquoted_expr_segments,
    _unsupported,
    _unsupported_at_span as _unsupported_at_span,
)
from graphistry.compute.gfql.cypher.lowering_connected_join import (
    _CONNECTED_JOIN_ORDERING_OPS as _CONNECTED_JOIN_ORDERING_OPS,
    _CONNECTED_JOIN_STRING_OPS as _CONNECTED_JOIN_STRING_OPS,
    _apply_connected_join_node_filter as _apply_connected_join_node_filter,
    _clause_has_connected_join_whole_row_alias_passthrough as _clause_has_connected_join_whole_row_alias_passthrough,
    _compile_connected_match_join,
    _connected_component_from_pattern as _connected_component_from_pattern,
    _connected_join_alias_identity_expr as _connected_join_alias_identity_expr,
    _connected_join_alias_targets as _connected_join_alias_targets,
    _connected_join_dtype_admits as _connected_join_dtype_admits,
    _connected_join_dtype_classes as _connected_join_dtype_classes,
    _connected_join_dtype_widens as _connected_join_dtype_widens,
    _connected_join_expr_literal_value as _connected_join_expr_literal_value,
    _connected_join_expr_property_ref as _connected_join_expr_property_ref,
    _connected_join_literal_op as _connected_join_literal_op,
    _connected_join_mergeable_filter as _connected_join_mergeable_filter,
    _connected_join_pushable_value as _connected_join_pushable_value,
    _connected_join_required_property_aliases as _connected_join_required_property_aliases,
    _pattern_alias_lists as _pattern_alias_lists,
    _pushdown_connected_join_atom_filter as _pushdown_connected_join_atom_filter,
    _pushdown_connected_join_where_filters as _pushdown_connected_join_where_filters,
    _query_has_aggregate_stage,
    _query_requires_general_lowering_for_connected_join,
    _reject_unsupported_connected_join_clause_shapes as _reject_unsupported_connected_join_clause_shapes,
    _rewrite_connected_join_expr as _rewrite_connected_join_expr,
    _rewrite_connected_join_order_by_clause as _rewrite_connected_join_order_by_clause,
    _rewrite_connected_join_return_clause as _rewrite_connected_join_return_clause,
)
from graphistry.compute.gfql.cypher.lowering_expr_validation import (
    _CYPHER_AGGREGATES as _CYPHER_AGGREGATES,
    _CYPHER_CONVERSION_FUNCTIONS as _CYPHER_CONVERSION_FUNCTIONS,
    _CYPHER_INT64_MAX as _CYPHER_INT64_MAX,
    _CYPHER_INT64_MIN as _CYPHER_INT64_MIN,
    _CYPHER_UNSUPPORTED_AGGREGATES as _CYPHER_UNSUPPORTED_AGGREGATES,
    _contains_aggregate_call as _contains_aggregate_call,
    _conversion_operand_statically_invalid as _conversion_operand_statically_invalid,
    _expr_is_cypher_integer_like as _expr_is_cypher_integer_like,
    _is_obviously_non_boolean_expr as _is_obviously_non_boolean_expr,
    _rewrite_alias_properties_to_outputs as _rewrite_alias_properties_to_outputs,
    _rewrite_cypher_integer_division_ast as _rewrite_cypher_integer_division_ast,
    _rewrite_expr_identifiers as _rewrite_expr_identifiers,
    _rewrite_expr_to_output_names as _rewrite_expr_to_output_names,
    _validate_cypher_boolean_literal_constraints as _validate_cypher_boolean_literal_constraints,
    _validate_cypher_expr_constraints as _validate_cypher_expr_constraints,
)
from graphistry.compute.gfql.cypher.lowering_expressions import (
    _eval_constant_int_expr as _eval_constant_int_expr,
    _expr_match_alias_usage as _expr_match_alias_usage,
    _expr_match_aliases,
    _expr_non_aggregate_match_aliases as _expr_non_aggregate_match_aliases,
    _is_zoned_iso_temporal_comparison as _is_zoned_iso_temporal_comparison,
    _parse_row_expr as _parse_row_expr,
    _parse_validated_row_expr_node as _parse_validated_row_expr_node,
    _projected_source_replacement as _projected_source_replacement,
    _render_row_where_operand_text as _render_row_where_operand_text,
    _resolve_literal as _resolve_literal,
    _resolve_page_value as _resolve_page_value,
    _rewrite_chained_comparison_expr as _rewrite_chained_comparison_expr,
    _rewrite_entity_keys_expr as _rewrite_entity_keys_expr,
    _rewrite_expr_to_projected_sources as _rewrite_expr_to_projected_sources,
    _rewrite_label_predicate_expr as _rewrite_label_predicate_expr,
    _rewrite_param_expr,
    _row_expr_arg,
    _row_where_predicate_text as _row_where_predicate_text,
    _validate_row_expr_scope,
    _whole_param_name as _whole_param_name,
)
from graphistry.compute.gfql.cypher.lowering_logical_plan import (
    _apply_bound_scope_membership,
    _attach_logical_plan_route,
    _bound_entity_kinds as _bound_entity_kinds,
    _bound_nullable_aliases as _bound_nullable_aliases,
    _bound_visible_aliases as _bound_visible_aliases,
    _build_bound_lowering_context,
    _logical_plan_from_compiled_call as _logical_plan_from_compiled_call,
    _logical_plan_from_query_graph as _logical_plan_from_query_graph,
    _logical_plan_route_for_query,
    _logical_schema_for_call_outputs as _logical_schema_for_call_outputs,
    _merge_bound_params as _merge_bound_params,
    _verify_selected_logical_plan as _verify_selected_logical_plan,
)
from graphistry.compute.gfql.cypher.lowering_match_stages import (
    _build_initial_row_scope,
    _lower_match_alias_aggregate_stage as _lower_match_alias_aggregate_stage,
    _lower_match_alias_stage,
    _lower_projection_chain,
)
from graphistry.compute.gfql.cypher.lowering_optional_match import (
    _apply_where_to_ops as _apply_where_to_ops,
    _clause_has_variable_length_relationship as _clause_has_variable_length_relationship,
    _clause_repeats_a_node_alias as _clause_repeats_a_node_alias,
    _compile_connected_optional_match,
    _is_connected_optional_match_query,
)
from graphistry.compute.gfql.cypher.lowering_ordering import (
    _add_output_mapping,
    _append_page_ops,
    _append_page_ops_values as _append_page_ops_values,
    _lower_order_by_clause as _lower_order_by_clause,
    _lower_order_by_outputs,
    _query_page_value,
    _reject_order_by_aggregate as _reject_order_by_aggregate,
    _validate_with_projection_aliasing as _validate_with_projection_aliasing,
    _whole_row_group_entity_expr,
    _whole_row_group_key_expr,
)
from graphistry.compute.gfql.cypher.lowering_patterns import (
    _alias_table,
    _alias_target,
    _apply_seed_node_bindings as _apply_seed_node_bindings,
    _binding_row_aliases_for_entity_metadata,
    _binding_row_aliases_for_match,
    _binding_row_aliases_for_multi_alias_whole_row_node_projection,
    _binding_row_aliases_for_row_where,
    _cartesian_node_only_patterns,
    _duplicate_node_aliases,
    _dynamic_property_entry_constraints as _dynamic_property_entry_constraints,
    _filter_dict_from_entries as _filter_dict_from_entries,
    _first_allowed_alias as _first_allowed_alias,
    _is_connected_multi_pattern_clause,
    _is_node_connected_multi_pattern_clause,
    _lower_match_clause_with_alias_equalities as _lower_match_clause_with_alias_equalities,
    _lower_node,
    _lower_relationship as _lower_relationship,
    _match_clause_aliases,
    _match_clause_aliases_raw as _match_clause_aliases_raw,
    _match_pattern_elements as _match_pattern_elements,
    _merge_node_patterns as _merge_node_patterns,
    _merge_non_optional_match_clauses as _merge_non_optional_match_clauses,
    _merge_property_entries as _merge_property_entries,
    _merged_match_clause,
    _node_can_join as _node_can_join,
    _node_join_alias as _node_join_alias,
    _normalized_match_pattern as _normalized_match_pattern,
    _pattern_line_column as _pattern_line_column,
    _pattern_node_aliases as _pattern_node_aliases,
    _predicate_value as _predicate_value,
    _query_has_shortest_path_patterns,
    _render_dynamic_property_entry_predicate as _render_dynamic_property_entry_predicate,
    _reverse_pattern as _reverse_pattern,
    _reverse_relationship_pattern as _reverse_relationship_pattern,
    _seed_node_bindings as _seed_node_bindings,
    _set_target_filter_dict as _set_target_filter_dict,
    _shortest_path_relationship_hop_columns as _shortest_path_relationship_hop_columns,
    _single_node_seed_alias,
    _stitch_patterns as _stitch_patterns,
    _target_filter_dict as _target_filter_dict,
    lower_match_clause as lower_match_clause,
)
from graphistry.compute.gfql.cypher.lowering_row_stages import (
    _expand_row_column_star_items as _expand_row_column_star_items,
    _lower_row_column_aggregate_stage as _lower_row_column_aggregate_stage,
    _lower_row_column_stage,
    _lower_row_only_sequence,
    _lower_row_only_sequence_with_scope as _lower_row_only_sequence_with_scope,
)
from graphistry.compute.gfql.cypher.lowering_types import (
    CompiledCypherExecutionExtras,
    CompiledCypherGraphQuery,
    CompiledCypherPostProcessing,
    CompiledCypherQuery,
    CompiledCypherUnionQuery,
    CompiledGraphBinding as CompiledGraphBinding,
    CompiledGraphResidualFilter as CompiledGraphResidualFilter,
    ConnectedMatchJoinPlan as ConnectedMatchJoinPlan,
    ConnectedOptionalMatchPlan as ConnectedOptionalMatchPlan,
    LoweredCypherMatch,
    OptionalNullFillPlan as OptionalNullFillPlan,
    OptionalProjectionRowGuardPlan as OptionalProjectionRowGuardPlan,
    ResultProjectionColumn,
    ResultProjectionPlan,
    _AggregateSpec,
    _BoundLoweringContext as _BoundLoweringContext,
    _OptionalMatchArm as _OptionalMatchArm,
    _PostAggregateExprPlan,
    _ProjectionPlan as _ProjectionPlan,
    _StageColumnBinding as _StageColumnBinding,
    _StageScope as _StageScope,
    _execution_extras_with,
    _normalize_execution_extras as _normalize_execution_extras,
    _normalize_post_processing,
)
from graphistry.compute.gfql.cypher.lowering_where import (
    _SEARCH_ANY_CALL_RE as _SEARCH_ANY_CALL_RE,
    _SEARCH_ANY_COLUMNS_RE as _SEARCH_ANY_COLUMNS_RE,
    _SEARCH_ANY_COL_ITEM_RE as _SEARCH_ANY_COL_ITEM_RE,
    _SEARCH_ANY_OPT_KEYS as _SEARCH_ANY_OPT_KEYS,
    _append_match_row_where,
    _append_shortest_path_plain_match_filter,
    _apply_label_where as _apply_label_where,
    _apply_literal_where as _apply_literal_where,
    _as_ast_predicate as _as_ast_predicate,
    _extract_relationship_type_where as _extract_relationship_type_where,
    _lift_search_any_from_row_where as _lift_search_any_from_row_where,
    _lower_negated_pattern_predicate_to_row_filter as _lower_negated_pattern_predicate_to_row_filter,
    _lower_pattern_predicate_to_row_marker as _lower_pattern_predicate_to_row_marker,
    _merge_filter_predicates as _merge_filter_predicates,
    _parse_search_any_opts as _parse_search_any_opts,
    _predicate_pattern_aliases as _predicate_pattern_aliases,
    _reject_unsupported_where_expr_forms,
    _rewrite_where_clause_and_resync as _rewrite_where_clause_and_resync,
    _rewrite_where_expr_patterns_to_markers as _rewrite_where_expr_patterns_to_markers,
    _where_clause_expr_text as _where_clause_expr_text,
    _where_expr_tree_pattern_predicates as _where_expr_tree_pattern_predicates,
    _where_pattern_predicate_marker_col as _where_pattern_predicate_marker_col,
    lower_match_query,
)
from graphistry.compute.gfql.cypher.optional_aggregate_guards import (
    aggregate_shape_needs_null_extension_this_lowering_lacks,
    count_with_null_row,
)
from graphistry.compute.gfql.cypher.pattern_where_properties import (
    expr_property_access_node_aliases as _expr_property_access_node_aliases,
)
from graphistry.compute.gfql.cypher.return_order import (
    return_columns_as_written,
    written_return_order,
)
from graphistry.compute.gfql.cypher.shortest_path_aliases import _shortest_path_alias_specs
from graphistry.compute.gfql.cypher.shortest_path_guards import (
    RequiredBindingsExistencePlan,
    reject_shortest_path_alias_references_after_follow_on_match,
    required_bindings_existence_query,
    required_match_aliases,
    shortest_path_empty_result_row_for_row_steps,
    shortest_path_empty_result_seed_df,
)
from graphistry.compute.gfql.expr_parser import _rebuild_expr_node as _rebuild_expr_node
from graphistry.compute.gfql.frontends.cypher.binder import FrontendBinder
from graphistry.compute.gfql.ir.bound_ir import ScopeFrame
from graphistry.compute.gfql.ir.compilation import PlanContext
from graphistry.compute.gfql.ir.logical_plan import LogicalPlan
from graphistry.compute.gfql.strictness import placeholder_row_scope
from graphistry.compute.typing import NodeDtypes


def _empty_result_row_guard(
    query: CypherQuery,
    *,
    params: Optional[CypherParams],
) -> Optional[RequiredBindingsExistencePlan]:
    """Existence plan for the required bindings, or None if unneeded.
    Compile errors propagate: a per-clause check would lose correlated
    filters, so there is no fallback."""
    guard_query = required_bindings_existence_query(query)
    if guard_query is None:
        return None
    compiled = compile_cypher_query(guard_query, params=params)
    if not isinstance(compiled, CompiledCypherQuery):
        raise TypeError("required-bindings existence query must compile as a Cypher query")
    clause = guard_query.matches[0]
    nodes = _cartesian_node_only_patterns(clause)
    # Independent node matches exist iff every individual filter has a hit.
    if nodes and clause.where is None and not _duplicate_node_aliases(clause):
        return RequiredBindingsExistencePlan(
            chain=compiled.chain, independent_nodes=tuple(_lower_node(node, params=params) for node in nodes)
        )
    return RequiredBindingsExistencePlan(chain=compiled.chain)


def _lower_general_row_projection(
    query: CypherQuery,
    lowered: LoweredCypherMatch,
    *,
    params: Optional[Mapping[str, Any]],
    bound_visible_aliases: AbstractSet[str] = frozenset(),
    semantic_entity_kinds: Optional[Mapping[str, Literal["node", "edge", "scalar"]]] = None,
) -> CompiledCypherQuery:
    alias_targets = _alias_target(lowered.query) if query.match is not None else {}
    merged_match = _merged_match_clause(query)
    relationship_count = _match_relationship_count(merged_match) if merged_match is not None else 0
    aggregate_specs: List[_AggregateSpec] = []
    non_aggregate_items: List[ReturnItem] = []
    post_aggregate_items: List[_PostAggregateExprPlan] = []
    post_aggregate_temp_names: Set[str] = set()
    empty_result_row: Optional[Dict[str, Any]] = None
    empty_result_row_guard: Optional[RequiredBindingsExistencePlan] = None
    empty_aggregate_row: Optional[Dict[str, Any]] = None
    for item in query.return_.items:
        agg_spec = _aggregate_spec(item, params=params, alias_targets=alias_targets)
        if agg_spec is not None:
            aggregate_specs.append(agg_spec)
            continue
        post_agg_plan = _post_aggregate_expr_plan(
            item,
            params=params,
            alias_targets=alias_targets,
            reserved_temp_names=post_aggregate_temp_names,
        )
        if post_agg_plan is not None:
            nested_aggregate_specs, post_agg_item = post_agg_plan
            aggregate_specs.extend(nested_aggregate_specs)
            post_aggregate_items.append(post_agg_item)
            continue
        non_aggregate_items.append(item)

    binding_row_aliases = _binding_row_aliases_for_match(query.match, alias_targets=alias_targets)
    binding_row_aliases.update(
        _binding_row_aliases_for_entity_metadata(
            query.return_,
            alias_targets=alias_targets,
        )
    )
    binding_row_aliases.update(
        _binding_row_aliases_for_row_where(
            lowered.row_where,
            alias_targets=alias_targets,
            params=params,
        )
    )
    forced_binding_row_aliases = False
    requires_bindings = _requires_aggregate_bindings(
        aggregate_specs=aggregate_specs,
        relationship_count=relationship_count,
        clause=query.return_,
        alias_targets=alias_targets,
        params=params,
    )
    if requires_bindings and _per_path_aggregate_bindings_apply(
        query,
        aggregate_specs=aggregate_specs,
        non_aggregate_items=non_aggregate_items,
        alias_targets=alias_targets,
        params=params,
    ):
        binding_row_aliases = set(alias_targets.keys())
        forced_binding_row_aliases = True
    elif requires_bindings:
        base_active_alias: Optional[str] = None
        can_force_bindings = True
        whole_row_group_alias_refs = {
            item.expression.text
            for item in non_aggregate_items
            if item.expression.text in alias_targets
        }
        aggregate_alias_refs: Set[str] = set()
        for agg_spec in aggregate_specs:
            if agg_spec.expr_text is None:
                continue
            try:
                aggregate_alias_refs.update(
                    _expr_match_aliases(
                        agg_spec.expr_text,
                        alias_targets=alias_targets,
                        params=params,
                        field=query.return_.kind,
                        line=agg_spec.span_line,
                        column=agg_spec.span_column,
                    )
                )
            except GFQLValidationError:
                can_force_bindings = False
                break
        allow_whole_row_binding_grouping = (
            bool(whole_row_group_alias_refs)
            and can_force_bindings and not any(clause.optional for clause in query.matches)
            and bool(aggregate_alias_refs)
            and aggregate_alias_refs <= set(alias_targets.keys())
            and all(isinstance(alias_targets.get(alias_name), ASTNode) for alias_name in whole_row_group_alias_refs)
        )
        if whole_row_group_alias_refs and not allow_whole_row_binding_grouping:
            # Keep whole-row grouping on the existing conservative path.
            # This preserves the current fail-fast boundary for relationship-
            # pattern grouped aggregates such as `RETURN a, count(*)`.
            can_force_bindings = False
        if allow_whole_row_binding_grouping:
            base_active_alias = next(iter(whole_row_group_alias_refs))
        else:
            try:
                base_active_alias = _active_match_alias(
                    query,
                    alias_targets=alias_targets,
                    allowed_match_aliases=None,
                    params=params,
                )
            except GFQLValidationError:
                can_force_bindings = False
        if can_force_bindings and base_active_alias is not None:
            if isinstance(alias_targets.get(base_active_alias), ASTEdge):
                can_force_bindings = False
        if can_force_bindings and base_active_alias is not None:
            for agg_spec in aggregate_specs:
                if agg_spec.expr_text is None:
                    continue
                try:
                    refs = _expr_match_aliases(
                        agg_spec.expr_text,
                        alias_targets=alias_targets,
                        params=params,
                        field=query.return_.kind,
                        line=agg_spec.span_line,
                        column=agg_spec.span_column,
                    )
                except GFQLValidationError:
                    can_force_bindings = False
                    break
                if allow_whole_row_binding_grouping:
                    if not refs <= set(alias_targets.keys()):
                        can_force_bindings = False
                        break
                    continue
                if len(refs) > 1 or (len(refs) == 1 and base_active_alias not in refs):
                    # An aggregate over a pattern alias other than the projection's
                    # active alias. Two sound shapes route to the bindings-row table
                    # (which materializes every alias, one row per matched path);
                    # everything else keeps the conservative fail-fast.
                    #   (a): `count(<bare node alias>)` — "matched paths binding
                    #       this node per group" (graph-bench q1 top-k in-degree).
                    #   (b): a CLEAN grouped aggregate `func(<alias>.<prop>)`
                    #       (avg/sum/min/max/count) grouped by another alias's property
                    #       (graph-bench q3/q4: `RETURN c.city, avg(p.age)`) — a
                    #       standard GROUP BY, sound on the per-path bindings rows.
                    # BOTH require CLEAN agg/non-agg separation: if any RETURN/ORDER BY
                    # item MIXES a non-aggregate ref with an aggregate in one
                    # expression (`me.age + count(you.age)`), the cross-source
                    # multiplicity is ambiguous — keep the fail-fast (the
                    # rejects-unsound-multi-source-overlap contract tests).
                    agg_arg = (agg_spec.expr_text or "").strip()
                    prop_ref = _projection_ref_from_expr_safe(agg_arg, alias_targets)
                    prop_alias = prop_ref[0] if prop_ref is not None else None
                    if (
                        refs <= set(alias_targets.keys())
                        and not _clause_has_mixed_aggregate_item(
                            query, alias_targets=alias_targets, params=params
                        )
                        and (
                            (  # (a) bare-alias non-distinct count
                                agg_spec.func == "count"
                                and not agg_spec.distinct
                                and agg_arg in alias_targets
                                and isinstance(alias_targets.get(agg_arg), ASTNode)
                            )
                            or (  # (b) clean property aggregate over a node alias
                                agg_spec.func in ("avg", "sum", "min", "max", "count")
                                and prop_alias is not None
                                and isinstance(alias_targets.get(prop_alias), ASTNode)
                            )
                        )
                    ):
                        continue
                    can_force_bindings = False
                    break
        if can_force_bindings:
            binding_row_aliases = set(alias_targets.keys())
            forced_binding_row_aliases = True
    if (
        not forced_binding_row_aliases
        and not binding_row_aliases
        and not aggregate_specs
        and not post_aggregate_items
        and _forces_relationship_multiplicity_projection_bindings(
            query,
            alias_targets=alias_targets,
            relationship_count=relationship_count,
            items=query.return_.items,
            order_by=query.order_by,
        )
    ):
        binding_row_aliases = set(alias_targets.keys())
        forced_binding_row_aliases = True
    if not forced_binding_row_aliases:
        binding_row_aliases = _apply_bound_scope_membership(
            binding_row_aliases,
            alias_targets=alias_targets,
            bound_visible_aliases=bound_visible_aliases,
        )
    active_match_alias = _active_match_alias(
        query,
        alias_targets=alias_targets,
        allowed_match_aliases=binding_row_aliases or None,
        params=params,
    )
    seed_rows = query.match is None

    if active_match_alias is None:
        row_steps: List[ASTObject] = [rows(table="nodes")]
    elif binding_row_aliases:
        row_steps = [
            rows(
                binding_ops=serialize_binding_ops(lowered.query),
                attach_prop_aliases=_binding_prop_alias_set(query, alias_targets=alias_targets, params=params),
                attach_prop_columns=binding_edge_property_columns(query, alias_targets=alias_targets, params=params),
            )
        ]
    else:
        row_steps = [
            rows(
                table=_alias_table(
                    alias_targets[active_match_alias],
                    alias=active_match_alias,
                    line=query.return_.span.line,
                    column=query.return_.span.column,
                    semantic_entity_kinds=semantic_entity_kinds,
                ),
                source=active_match_alias,
            )
        ]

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

    expr_to_output: Dict[str, str] = {}
    available_columns: Set[str] = set()
    result_projection: Optional[ResultProjectionPlan] = None

    if aggregate_specs:
        projection_fn = with_ if query.return_.kind == "with" else return_
        pre_items: List[Tuple[str, Any]] = []
        key_names: List[str] = []
        temp_names: Set[str] = set()
        hidden_group_key_names: Set[str] = set()
        whole_row_group_aliases: List[str] = []

        for item in non_aggregate_items:
            output_name = item.alias or item.expression.text
            if output_name in available_columns:
                raise _unsupported(
                    "Duplicate Cypher projection names are not yet supported in local lowering",
                    field=query.return_.kind,
                    value=output_name,
                    line=item.span.line,
                    column=item.span.column,
                )
            if item.expression.text in alias_targets:
                alias_name = item.expression.text
                if alias_name != active_match_alias:
                    if not binding_row_aliases:
                        raise _unsupported(
                            "Cypher aggregate whole-row grouping currently supports the active MATCH alias only",
                            field=query.return_.kind,
                            value=item.expression.text,
                            line=item.span.line,
                            column=item.span.column,
                        )
                    if alias_name not in binding_row_aliases:
                        raise _unsupported(
                            "Cypher aggregate whole-row grouping alias is not available in the active bindings-row scope",
                            field=query.return_.kind,
                            value=item.expression.text,
                            line=item.span.line,
                            column=item.span.column,
                        )
                hidden_key_name = _fresh_temp_name(temp_names, "__cypher_group_key__")
                raw_key_expr = _whole_row_group_key_expr(
                    alias_name,
                    alias_targets=alias_targets,
                    field=query.return_.kind,
                    line=item.span.line,
                    column=item.span.column,
                )
                if binding_row_aliases:
                    pre_items.append((hidden_key_name, f"{alias_name}.{raw_key_expr}"))
                    key_names.append(hidden_key_name)
                    if alias_name not in whole_row_group_aliases:
                        whole_row_group_aliases.append(alias_name)
                else:
                    pre_items.append((hidden_key_name, raw_key_expr))
                    pre_items.append(
                        (
                            output_name,
                            _whole_row_group_entity_expr(
                                alias_name,
                                alias_targets=alias_targets,
                                field=query.return_.kind,
                                line=item.span.line,
                                column=item.span.column,
                            ),
                        )
                    )
                    key_names.extend([hidden_key_name, output_name])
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
                alias_targets=alias_targets,
                active_match_alias=active_match_alias,
                allowed_match_aliases=binding_row_aliases or None,
                unwind_aliases=unwind_aliases,
                params=params,
                field=query.return_.kind,
                line=item.span.line,
                column=item.span.column,
            )
            pre_items.append(
                (
                    output_name,
                    _row_expr_arg(
                        item.expression,
                        params=params,
                        alias_targets=alias_targets,
                        field=query.return_.kind,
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

        aggregations: List["AggSpec"] = []
        for agg_spec in aggregate_specs:
            if agg_spec.output_name in available_columns:
                raise _unsupported(
                    "Duplicate Cypher projection names are not yet supported in local lowering",
                    field=query.return_.kind,
                    value=agg_spec.output_name,
                    line=agg_spec.span_line,
                    column=agg_spec.span_column,
                )
            _validate_aggregate_expr_scope(
                agg_spec,
                alias_targets=alias_targets,
                active_match_alias=active_match_alias,
                allowed_match_aliases=binding_row_aliases or None,
                unwind_aliases=unwind_aliases,
                params=params,
                field=query.return_.kind,
            )
            runtime_func, runtime_expr = _aggregate_runtime_spec(
                agg_spec,
                alias_targets=alias_targets,
                binding_rows=bool(binding_row_aliases),
            )
            if runtime_expr is None:
                aggregations.append((agg_spec.output_name, runtime_func))
            else:
                expr_text_obj = ExpressionText(text=runtime_expr, span=SourceSpan(
                    line=agg_spec.span_line,
                    column=agg_spec.span_column,
                    end_line=agg_spec.span_line,
                    end_column=agg_spec.span_column,
                    start_pos=0,
                    end_pos=0,
                ))
                temp_name = _fresh_temp_name(temp_names, "__cypher_agg__")
                pre_items.append(
                    (
                        temp_name,
                        _row_expr_arg(
                            expr_text_obj,
                            params=params,
                            alias_targets=alias_targets,
                            field=query.return_.kind,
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

        if not binding_row_aliases:
            _reject_unsound_relationship_multiplicity_aggregates(
                query,
                aggregate_specs=aggregate_specs,
                alias_targets=alias_targets,
                active_match_alias=active_match_alias,
            )
        bindings_row_path = bool(binding_row_aliases)
        alias_key_prefixes = [f"{alias_name}." for alias_name in whole_row_group_aliases] if whole_row_group_aliases else None
        if key_names:
            if len(pre_items) > 0:
                row_steps.append(with_(pre_items, extend=bindings_row_path))
            row_steps.append(group_by(key_names, aggregations, key_prefixes=alias_key_prefixes))
        elif _is_pure_count_star_shortcircuit(
            aggregate_specs=aggregate_specs,
            pre_items=pre_items,
            row_steps=row_steps,
            query=query,
            binding_row_aliases=binding_row_aliases,
            relationship_count=relationship_count,
            active_match_alias=active_match_alias,
            alias_targets=alias_targets,
        ):
            # Fast path: count_table reads the scanned table's height (or the
            # source-alias mask sum) with one reduction — no full-frame
            # materialize + constant-key group_by. It replaces the sole rows()
            # step and produces the same ``count(*)`` column the group_by would,
            # so the trailing identity projection (elif not key_names, below) is
            # unchanged. empty_result_row is belt-and-suspenders here (count_table
            # always emits a 1-row result), kept for parity with the group_by path.
            base_rows = cast(ASTCall, row_steps[0])
            count_alias = aggregate_specs[0].output_name
            row_steps = [
                count_table(
                    table=cast(str, base_rows.params.get("table", "nodes")),
                    source=cast(Optional[str], base_rows.params.get("source")),
                    alias=count_alias,
                )
            ]
            if _starts_from_one_empty_row(query):
                row_steps.append(with_([(count_alias, count_with_null_row(count_alias))]))
            available_columns = {count_alias}
            empty_aggregate_row = _empty_aggregate_row(aggregate_specs, query=query)
            empty_result_row = empty_aggregate_row
        else:
            global_key = _fresh_temp_name(temp_names, "__cypher_group__")
            row_steps.append(with_([(global_key, 1)] + pre_items))
            row_steps.append(group_by([global_key], aggregations))
            available_columns = {agg.output_name for agg in aggregate_specs}
            empty_aggregate_row = _empty_aggregate_row(aggregate_specs, query=query)
            empty_result_row = empty_aggregate_row

        if bindings_row_path and whole_row_group_aliases:
            projection_alias = whole_row_group_aliases[0]
            result_projection = ResultProjectionPlan(
                alias=projection_alias,
                table=cast(
                    Literal["nodes", "edges"],
                    _alias_table(
                        alias_targets[projection_alias],
                        alias=projection_alias,
                        line=query.return_.span.line,
                        column=query.return_.span.column,
                        semantic_entity_kinds=semantic_entity_kinds,
                    ),
                ),
                # A column named ``a.x`` is already one of the returned node ``a``'s own columns.
                columns=tuple(
                    ResultProjectionColumn(output_name=name, kind="whole_row" if text in alias_targets else "expr", source_name=text if text in alias_targets else name)
                    for name, text in ((item.alias or item.expression.text, item.expression.text) for item in query.return_.items)
                    if text in alias_targets or not name.startswith(tuple(alias_key_prefixes or ()))
                ),
            )

        if post_aggregate_items or hidden_group_key_names:
            if bindings_row_path and whole_row_group_aliases:
                if post_aggregate_items:
                    post_aggregates = [(plan.output_name, _row_expr_arg(plan.expr, params=params, alias_targets={}, field=query.return_.kind)) for plan in post_aggregate_items]
                    row_steps.append(with_(post_aggregates, extend=True))
                row_steps.append(drop_cols(list(hidden_group_key_names)))
                available_columns = {item.alias or item.expression.text for item in query.return_.items if item.expression.text not in alias_targets}
            else:
                post_projection_items: List[Tuple[str, Any]] = []
                projected_columns: Set[str] = set()
                for item in non_aggregate_items:
                    output_name = item.alias or item.expression.text
                    post_projection_items.append((output_name, output_name))
                    projected_columns.add(output_name)
                for agg_spec in aggregate_specs:
                    if agg_spec.output_name in projected_columns:
                        raise _unsupported(
                            "Duplicate Cypher projection names are not yet supported in local lowering",
                            field=query.return_.kind,
                            value=agg_spec.output_name,
                            line=agg_spec.span_line,
                            column=agg_spec.span_column,
                        )
                    if agg_spec.output_name.startswith("__cypher_postagg__"):
                        continue
                    post_projection_items.append((agg_spec.output_name, agg_spec.output_name))
                    projected_columns.add(agg_spec.output_name)
                for plan in post_aggregate_items:
                    if plan.output_name in projected_columns:
                        raise _unsupported(
                            "Duplicate Cypher projection names are not yet supported in local lowering",
                            field=query.return_.kind,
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
                                field=query.return_.kind,
                            ),
                        )
                    )
                    projected_columns.add(plan.output_name)
                row_steps.append(projection_fn(post_projection_items))
                available_columns = projected_columns
                if empty_result_row is not None:
                    empty_result_row = _evaluate_empty_projection_row(
                        empty_result_row,
                        projection_items=post_projection_items,
                    )
        elif not key_names:
            row_steps.append(projection_fn([(agg.output_name, agg.output_name) for agg in aggregate_specs]))
    else:
        if query.match is not None and not query.unwinds and not binding_row_aliases:
            return CompiledCypherQuery(
                Chain(
                    _lower_projection_chain(
                        query,
                        lowered,
                        params=params,
                        bound_visible_aliases=bound_visible_aliases,
                        semantic_entity_kinds=semantic_entity_kinds,
                    ),
                    where=lowered.where,
                ),
                seed_rows=False,
            )
        projection_fn = with_ if query.return_.kind == "with" else return_
        projection_items: List[Tuple[str, Any]] = []
        for item in query.return_.items:
            if item.expression.text in alias_targets:
                raise _unsupported(
                    "Whole-row alias RETURN/WITH is not supported once UNWIND/top-level row execution is active",
                    field=query.return_.kind,
                    value=item.expression.text,
                    line=item.span.line,
                    column=item.span.column,
                )
            _validate_row_expr_scope(
                item.expression.text,
                alias_targets=alias_targets,
                active_match_alias=active_match_alias,
                allowed_match_aliases=binding_row_aliases or None,
                unwind_aliases=unwind_aliases,
                params=params,
                field=query.return_.kind,
                line=item.span.line,
                column=item.span.column,
            )
            output_name = item.alias or item.expression.text
            if output_name in available_columns:
                raise _unsupported(
                    "Duplicate Cypher projection names are not yet supported in local lowering",
                    field=query.return_.kind,
                    value=output_name,
                    line=item.span.line,
                    column=item.span.column,
                )
            projection_items.append(
                (
                    output_name,
                    _row_expr_arg(
                        item.expression,
                        params=params,
                        alias_targets=alias_targets,
                        field=query.return_.kind,
                    ),
                )
            )
            available_columns.add(output_name)
            _add_output_mapping(
                expr_to_output,
                source_expr=item.expression.text,
                output_name=output_name,
                alias_name=item.alias,
            )
        row_steps.append(projection_fn(projection_items))
        if query.return_.distinct:
            row_steps.append(distinct())

    if (
        empty_result_row is None and not aggregate_specs
        and binding_row_aliases
        and _query_has_shortest_path_patterns(query)
        and any(clause.optional for clause in query.matches)
    ):
        # openCypher: only OPTIONAL MATCH null-extends an unreachable shortestPath; grouping no rows yields no groups.
        from graphistry.compute.gfql.row.pipeline import _RowPipelineAdapter

        shortest_specs = _shortest_path_alias_specs(query)
        seed_df = shortest_path_empty_result_seed_df(
            specs=shortest_specs,
            alias_targets=alias_targets,
            required_aliases=required_match_aliases(query, _match_clause_aliases) | set(bound_visible_aliases),
        )
        adapter = _RowPipelineAdapter(cast(Any, _SyntheticRowGraph(seed_df)))
        with placeholder_row_scope():
            empty_projection = adapter.select(items=projection_items)
        empty_result_row = (
            empty_projection._nodes.iloc[0].to_dict()
            if empty_projection._nodes is not None and len(empty_projection._nodes) > 0
            else None
        )
        if empty_result_row is not None:
            empty_result_row_guard = _empty_result_row_guard(query, params=params)

    if query.order_by is not None:
        row_steps.append(
            _lower_order_by_outputs(
                query.order_by,
                available_columns=available_columns,
                expr_to_output=expr_to_output,
                params=params,
            )
        )
    _append_page_ops(row_steps, query=query, params=params)
    if aggregate_specs:
        return_columns_as_written(row_steps, query.return_)
        if empty_result_row is not None:
            empty_result_row = dict(written_return_order(query.return_, list(empty_result_row.items()), lambda output: output[0]))
    empty_result_row = identity_row_after_paging(
        empty_result_row,
        skip_value=_query_page_value(query.skip, params=params, field="skip"),
        limit_value=_query_page_value(query.limit, params=params, field="limit"),
    )
    exec_steps = row_steps if binding_row_aliases else lowered.query + row_steps
    return CompiledCypherQuery(
        Chain(exec_steps, where=[] if binding_row_aliases else lowered.where),
        seed_rows=seed_rows,
        post_processing=_normalize_post_processing(
            CompiledCypherPostProcessing(
                result_projection=result_projection,
                empty_result_row=empty_result_row,
                empty_result_row_guard=empty_result_row_guard,
            )
        ),
    )


def lower_cypher_query(
    query: Union[CypherQuery, CypherUnionQuery],
    *,
    params: Optional[Mapping[str, Any]] = None,
) -> Chain:
    compiled = compile_cypher_query(query, params=params)
    if isinstance(compiled, CompiledCypherUnionQuery):
        raise GFQLValidationError(
            ErrorCode.E108,
            "Cypher UNION cannot be represented as a single GFQL Chain",
            field="union",
            value=compiled.union_kind,
            suggestion="Execute the Cypher query through g.gfql(\"...\", language=\"cypher\") instead of cypher_to_gfql().",
            language="cypher",
        )
    if compiled.procedure_call is not None:
        raise GFQLValidationError(
            ErrorCode.E108,
            "Cypher CALL cannot be represented as a single GFQL Chain",
            field="call",
            value=compiled.procedure_call.procedure,
            suggestion="Execute the Cypher query through g.gfql(\"...\", language=\"cypher\") instead of cypher_to_gfql().",
            language="cypher",
        )
    return compiled.chain


def _maybe_pushdown_row_prefilters(
    result: CompiledCypherQuery, *, has_graph_context: bool
) -> CompiledCypherQuery:
    """L4: peel single-alias WHERE predicates into ``rows(alias_prefilters=...)``.

    Guarded to the simple single-chain shape.  Skipped when an alias could be
    NULL-filled (OPTIONAL MATCH / reentry / row guards) — pushing a predicate onto
    a nullable alias would drop rows the post-join filter keeps — or for
    procedure / seed-row / multi-graph programs whose chain semantics this narrow
    rewrite has not been vetted against.
    """
    if (
        result.procedure_call is not None
        or result.seed_rows
        or result.optional_null_fill is not None
        or result.optional_projection_row_guard is not None
        or result.optional_reentry
        or result.reentry_plan is not None
        or has_graph_context
    ):
        return result
    from .row_pushdown import apply_row_prefilter_pushdown

    new_chain = apply_row_prefilter_pushdown(result.chain)
    if new_chain is result.chain:
        return result
    return replace(result, chain=new_chain)


def compile_cypher_query(
    query: Union[CypherQuery, CypherUnionQuery, CypherGraphQuery],
    *,
    params: Optional[Mapping[str, Any]] = None,
    node_dtypes: Optional[NodeDtypes] = None,
) -> Union[CompiledCypherQuery, CompiledCypherUnionQuery, CompiledCypherGraphQuery]:
    from graphistry.compute.gfql.cypher import projection_planning as _projection

    if isinstance(query, CypherQuery):
        _reject_excessive_match_clauses(query.matches)
    elif isinstance(query, CypherUnionQuery):
        for branch in query.branches:
            _reject_excessive_match_clauses(branch.matches)
    elif isinstance(query, CypherGraphQuery):
        _reject_excessive_match_clauses(query.constructor.matches)

    prepass_bound_ir = FrontendBinder().bind(query, PlanContext(), strict_name_resolution=True)
    prepass_context = _build_bound_lowering_context(bound_ir=prepass_bound_ir, params=params)
    params = prepass_context.params

    if isinstance(query, CypherGraphQuery):
        compiled_bindings = _compile_graph_bindings(query.graph_bindings, params=params)
        compiled_constructor = _compile_graph_constructor(query.constructor, params=params)
        use_ref = query.constructor.use.ref if query.constructor.use is not None else None
        return CompiledCypherGraphQuery(
            graph_bindings=compiled_bindings,
            chain=compiled_constructor.chain,
            procedure_call=compiled_constructor.procedure_call,
            use_ref=use_ref,
            logical_plan=compiled_constructor.logical_plan,
            logical_plan_defer_reason=compiled_constructor.logical_plan_defer_reason,
            graph_residual_filters=compiled_constructor.graph_residual_filters,
        )
    if isinstance(query, CypherUnionQuery):
        branch_output_names: Optional[Tuple[str, ...]] = None
        compiled_branches: List[CompiledCypherQuery] = []
        for branch in query.branches:
            output_names = _cypher_return_output_names(branch.return_)
            if branch_output_names is None:
                branch_output_names = output_names
            elif sorted(output_names) != sorted(branch_output_names):
                # Same names in a different ORDER align by name at execution; only a different multiset errors.
                raise _unsupported(
                    "Cypher UNION branches must project the same output names",
                    field="union",
                    value={"expected": branch_output_names, "actual": output_names},
                    line=branch.return_.span.line,
                    column=branch.return_.span.column,
                )
            compiled_branch = compile_cypher_query(branch, params=params)
            if not isinstance(compiled_branch, CompiledCypherQuery):
                raise _unsupported(
                    "Nested Cypher UNION branches are not supported in the local compiler",
                    field="union",
                    value=branch.return_.span.line,
                    line=branch.return_.span.line,
                    column=branch.return_.span.column,
                )
            compiled_branches.append(compiled_branch)
        return CompiledCypherUnionQuery(
            branches=tuple(compiled_branches),
            union_kind=query.union_kind,
        )

    # Capture graph bindings/use before lowering the regular query
    _graph_bindings = query.graph_bindings
    _use_ref = query.use.ref if query.use is not None else None
    if _graph_bindings:
        compiled_bindings = _compile_graph_bindings(_graph_bindings, params=params)
    else:
        compiled_bindings = ()
    logical_plan: Optional[LogicalPlan] = None
    logical_plan_defer_reason: Optional[str] = None
    logical_plan_defer_code: Optional[str] = None
    _bound_scope_stack: Tuple[ScopeFrame, ...] = ()

    def _attach_graph_context(result: CompiledCypherQuery) -> CompiledCypherQuery:
        result = _maybe_pushdown_row_prefilters(result, has_graph_context=bool(compiled_bindings) or _use_ref is not None)
        result_extras = result.execution_extras or CompiledCypherExecutionExtras()
        out = result
        if not compiled_bindings and _use_ref is None:
            out = result
        else:
            out = replace(result, graph_bindings=compiled_bindings, use_ref=_use_ref)
        out = replace(
            out,
            execution_extras=_execution_extras_with(
                out,
                connected_optional_match=result_extras.connected_optional_match,
                connected_match_join=result_extras.connected_match_join,
                query_graph=result_extras.query_graph,
                start_nodes_query=out.start_nodes_query,
                optional_reentry=out.optional_reentry,
                reentry_plan=out.reentry_plan,
                scope_stack=_bound_scope_stack,
                logical_plan=out.logical_plan,
                logical_plan_defer_reason=out.logical_plan_defer_reason,
                logical_plan_defer_code=out.logical_plan_defer_code,
            ),
        )
        return _attach_logical_plan_route(
            out,
            logical_plan=logical_plan,
            logical_plan_defer_reason=logical_plan_defer_reason,
            logical_plan_defer_code=logical_plan_defer_code,
        )

    reject_shortest_path_alias_references_after_follow_on_match(query, params=params)

    source_query, normalizer = query, ASTNormalizer()
    query = normalizer.rewrite_shortest_path(query)
    _reject_named_path_alias_references(query, params=params)
    _reject_with_rebind_onto_live_alias(query)

    # Re-bind after normalization so scope and semantic metadata reflect the
    # lowered query shape consumed by downstream lowering decisions.
    # Strict alias/name-resolution is the runtime default for the
    # post-normalize bind pass so alias-scope enforcement is centralized at
    # binder time (validator/runtime parity).
    bound_ir = FrontendBinder().bind(query, PlanContext(), strict_name_resolution=True)
    _bound_scope_stack = tuple(bound_ir.scope_stack)
    bound_context = _build_bound_lowering_context(bound_ir=bound_ir, params=params)
    params = bound_context.params
    _reject_unsupported_where_expr_forms(query)
    logical_plan, logical_plan_defer_reason, logical_plan_defer_code = _logical_plan_route_for_query(
        query,
        bound_ir=bound_ir,
        params=params,
    )
    if query.reentry_matches:
        from graphistry.compute.gfql.cypher.reentry.flatten import (
            flatten_carried_endpoint_rebind,
        )

        flattened = flatten_carried_endpoint_rebind(query)
        if flattened is not None:
            return compile_cypher_query(flattened, params=params)
        from graphistry.compute.gfql.cypher.reentry.flatten import (
            flatten_pure_carry_optional_reentry,
        )

        flattened_optional = flatten_pure_carry_optional_reentry(query)
        if (
            flattened_optional is not None
            and _is_connected_optional_match_query(flattened_optional)
            and not _query_has_shortest_path_patterns(flattened_optional)
        ):
            return compile_cypher_query(flattened_optional, params=params)
        from graphistry.compute.gfql.cypher.reentry import compiletime as _reentry_compiletime

        return _attach_graph_context(_reentry_compiletime.compile_bounded_or_refuse(query, source_query, params=params))
    if query.call is not None:
        return _attach_graph_context(_compile_call_query(query, params=params))
    if query.row_sequence:
        return _attach_graph_context(_lower_row_only_sequence(query, params=params))
    if (
        len(query.matches) == 1
        and _is_node_connected_multi_pattern_clause(query.matches[0])
        and not _query_has_shortest_path_patterns(query)
        and (
            _is_connected_multi_pattern_clause(query.matches[0])
            or _query_has_aggregate_stage(query, params=params)
        )
        and not _query_requires_general_lowering_for_connected_join(query, params=params)
    ):
        return _attach_graph_context(
            _compile_connected_match_join(
                query,
                params=params,
                semantic_entity_kinds=bound_context.entity_kinds,
                node_dtypes=node_dtypes,
            )
        )
    if _is_connected_optional_match_query(query):
        compiled_connected_optional = _compile_connected_optional_match(
            query,
            params=params,
            semantic_entity_kinds=bound_context.entity_kinds,
        )
        if compiled_connected_optional is not None:
            return _attach_graph_context(compiled_connected_optional)
    if query.with_stages and query.matches and not any(m.optional for m in query.matches):
        from graphistry.compute.gfql.cypher.reentry.flatten import (
            flatten_pure_carry_terminal_with_nonoptional,
        )

        flattened_nonoptional = flatten_pure_carry_terminal_with_nonoptional(query)
        if flattened_nonoptional is not None:
            return compile_cypher_query(flattened_nonoptional, params=params)
    if query.with_stages and any(m.optional for m in query.matches):
        from graphistry.compute.gfql.cypher.reentry.flatten import (
            flatten_terminal_with_over_optional,
        )

        flattened_terminal = flatten_terminal_with_over_optional(query)
        if flattened_terminal is not None:
            flattened_query, stage_row_filter = flattened_terminal
            if _is_connected_optional_match_query(flattened_query):
                compiled_flattened = _compile_connected_optional_match(
                    flattened_query,
                    params=params,
                    semantic_entity_kinds=bound_context.entity_kinds,
                    post_join_row_filter=stage_row_filter,
                )
                if compiled_flattened is not None:
                    return _attach_graph_context(compiled_flattened)
            if stage_row_filter is None:
                return compile_cypher_query(flattened_query, params=params)
        raise _unsupported(
            "Cypher WITH pipelines after OPTIONAL MATCH are only supported for pure bare-alias carries (optionally with WHERE) or a terminal WITH passed through unchanged by RETURN; other stage shapes would drop or corrupt null-extended rows in the local compiler",
            field="with",
            value=[item.expression.text for item in query.with_stages[0].clause.items],
            line=query.with_stages[0].span.line,
            column=query.with_stages[0].span.column,
        )

    merged_match = _merged_match_clause(query)
    lowered = (
        lower_match_query(query, params=params)
        if merged_match is not None
        else LoweredCypherMatch(query=[], where=[])
    )
    alias_targets = _alias_target(lowered.query) if query.match is not None else {}

    def _lower_general() -> CompiledCypherQuery:
        return _lower_general_row_projection(
            query,
            lowered,
            params=params,
            bound_visible_aliases=bound_context.visible_aliases,
            semantic_entity_kinds=bound_context.entity_kinds,
        )

    def _reject_aggregates_missing_the_null_row(
        item_aggregate_specs: Sequence[Optional[_AggregateSpec]],
        item_post_aggregate_plans: Sequence[Optional[Tuple[List[_AggregateSpec], _PostAggregateExprPlan]]],
    ) -> None:
        if aggregate_shape_needs_null_extension_this_lowering_lacks(
            item_aggregate_specs,
            item_post_aggregate_plans,
            query=query,
            starts_from_one_empty_row=_starts_from_one_empty_row(query),
            substitute_params=lambda text: _rewrite_param_expr(
                text,
                params=params,
                field=query.return_.kind,
                line=query.return_.span.line,
                column=query.return_.span.column,
                allow_missing=False,
            ),
        ):
            raise _unsupported(
                "Cypher aggregates over MATCH ... OPTIONAL MATCH are not yet supported for this optional-arm shape in the local compiler (this lowering has no null-extension and would drop unmatched rows)",
                field=query.return_.kind,
                value=[item.expression.text for item in query.return_.items],
                line=query.return_.span.line,
                column=query.return_.span.column,
            )

    if query.with_stages:
        binding_row_aliases = _binding_row_aliases_for_match(query.match, alias_targets=alias_targets)
        binding_row_aliases.update(
            _binding_row_aliases_for_entity_metadata(
                query.return_,
                alias_targets=alias_targets,
            )
        )
        binding_row_aliases = _apply_bound_scope_membership(
            binding_row_aliases,
            alias_targets=alias_targets,
            bound_visible_aliases=bound_context.visible_aliases,
        )
        _reject_variable_length_relationship_alias_path_carriers(
            query,
            alias_targets=alias_targets,
            params=params,
        )
        first_stage = query.with_stages[0]
        row_steps, scope = _build_initial_row_scope(
            query,
            lowered,
            stage_clause=first_stage.clause,
            stage_order_by=first_stage.order_by,
            params=params,
            bound_visible_aliases=bound_context.visible_aliases,
            semantic_entity_kinds=bound_context.entity_kinds,
        )

        for stage in query.with_stages:
            if scope.mode == "match_alias":
                stage_steps, scope, _ = _lower_match_alias_stage(
                    stage,
                    scope=scope,
                    params=params,
                    final_stage=False,
                    semantic_entity_kinds=bound_context.entity_kinds,
                )
            else:
                stage_steps, scope = _lower_row_column_stage(stage, scope=scope, params=params)
            row_steps.extend(stage_steps)

        final_stage = ProjectionStage(
            clause=query.return_,
            where=None,
            order_by=query.order_by,
            skip=query.skip,
            limit=query.limit,
            span=query.return_.span,
        )
        result_projection: Optional[ResultProjectionPlan] = None
        if scope.mode == "match_alias":
            stage_steps, _next_scope, result_projection = _lower_match_alias_stage(
                final_stage,
                scope=scope,
                params=params,
                final_stage=True,
                semantic_entity_kinds=bound_context.entity_kinds,
            )
            row_steps.extend(stage_steps)
        else:
            stage_steps, _next_scope = _lower_row_column_stage(final_stage, scope=scope, params=params)
            row_steps.extend(stage_steps)

        empty_result_row: Optional[Dict[str, Any]] = None
        empty_result_row_guard: Optional[RequiredBindingsExistencePlan] = None
        if (
            binding_row_aliases
            and _query_has_shortest_path_patterns(query)
            and result_projection is None
            and any(clause.optional for clause in query.matches)
        ):
            # openCypher: unreachable shortestPath null-extends only under
            # OPTIONAL MATCH; plain MATCH drops the row.
            empty_result_row = shortest_path_empty_result_row_for_row_steps(
                row_steps=row_steps,
                specs=_shortest_path_alias_specs(query),
                alias_targets=alias_targets,
                required_aliases=required_match_aliases(query, _match_clause_aliases)
                | set(bound_context.visible_aliases),
                graph_factory=_SyntheticRowGraph,
            )
            if empty_result_row is not None:
                empty_result_row_guard = _empty_result_row_guard(query, params=params)
        if empty_result_row is None and result_projection is None:
            empty_result_row = apply_ungrouped_aggregate_identity(row_steps)

        return _attach_graph_context(CompiledCypherQuery(
            Chain(row_steps if binding_row_aliases else lowered.query + row_steps, where=lowered.where),
            seed_rows=scope.seed_rows,
            post_processing=_normalize_post_processing(
                CompiledCypherPostProcessing(
                    result_projection=result_projection,
                    empty_result_row=empty_result_row,
                    empty_result_row_guard=empty_result_row_guard,
                )
            ),
        ))

    if merged_match is not None and not query.unwinds:
        binding_row_aliases = _binding_row_aliases_for_match(query.match, alias_targets=alias_targets)
        binding_row_aliases.update(
            _binding_row_aliases_for_entity_metadata(
                query.return_,
                alias_targets=alias_targets,
            )
        )
        if not binding_row_aliases:
            binding_row_aliases.update(
                _binding_row_aliases_for_multi_alias_whole_row_node_projection(
                    query,
                    clause=query.return_,
                    alias_targets=alias_targets,
                )
            )
        binding_row_aliases = _apply_bound_scope_membership(
            binding_row_aliases,
            alias_targets=alias_targets,
            bound_visible_aliases=bound_context.visible_aliases,
        )
        _reject_variable_length_relationship_alias_path_carriers(
            query,
            alias_targets=alias_targets,
            params=params,
        )
        if _query_has_shortest_path_patterns(query):
            return _attach_graph_context(_lower_general())
        duplicated_aliases = _duplicate_node_aliases(merged_match)
        _projection._reject_duplicate_alias_row_refs(
            query,
            alias_targets=alias_targets,
            duplicated_aliases=duplicated_aliases,
            params=params,
        )
        item_aggregate_specs = [
            _aggregate_spec(item, params=params, alias_targets=alias_targets)
            for item in query.return_.items
        ]
        item_post_aggregate_plans = [
            _post_aggregate_expr_plan(item, params=params, alias_targets=alias_targets)
            for item in query.return_.items
        ]
        has_aggregates = any(spec is not None for spec in item_aggregate_specs) or any(
            plan_entry is not None for plan_entry in item_post_aggregate_plans
        )
        if has_aggregates:
            _reject_aggregates_missing_the_null_row(item_aggregate_specs, item_post_aggregate_plans)
        if not has_aggregates:
            try:
                active = _active_match_alias(
                    query,
                    alias_targets=alias_targets,
                    allowed_match_aliases=binding_row_aliases or None,
                    params=params,
                )
            except GFQLValidationError as exc:
                active = next(iter(alias_targets)) if alias_targets else None
                _multi_alias_exc2: Optional[GFQLValidationError] = exc
            else:
                _multi_alias_exc2 = None
            try:
                plan = _projection._build_projection_plan(
                    query.return_,
                    alias_targets=alias_targets,
                    active_alias=active,
                    params=params,
                    semantic_entity_kinds=bound_context.entity_kinds,
                )
            except GFQLValidationError:
                if binding_row_aliases:
                    plan = None
                else:
                    raise
            if plan is None:
                return _attach_graph_context(_lower_general())
            if _multi_alias_exc2 is not None:
                if not _projection._can_lower_multi_alias_projection_bindings(plan, alias_targets=alias_targets):
                    if binding_row_aliases or _forces_relationship_multiplicity_projection_bindings(
                        query,
                        alias_targets=alias_targets,
                        relationship_count=_match_relationship_count(merged_match),
                        items=query.return_.items,
                        order_by=query.order_by,
                    ):
                        return _attach_graph_context(_lower_general())
                    raise _multi_alias_exc2
            seed_alias = _single_node_seed_alias(query.matches[0]) if len(query.matches) == 2 else None
            empty_result_row = (
                _projection._empty_optional_projection_row(
                    plan,
                    query=query,
                    optional_aliases=_match_clause_aliases(query.matches[0]),
                    alias_targets=alias_targets,
                    params=params,
                )
                if len(query.matches) == 1 and query.matches[0].optional
                else None
            )
            optional_null_fill = _projection._optional_null_fill_plan(
                query,
                lowered=lowered,
                alias_targets=alias_targets,
                plan=plan,
                params=params,
                bound_visible_aliases=bound_context.visible_aliases,
                semantic_entity_kinds=bound_context.entity_kinds,
            )
            optional_only_projection = _return_references_optional_only_alias(
                query,
                alias_targets=alias_targets,
                params=params,
                bound_nullable_aliases=bound_context.nullable_aliases,
            )
            optional_projection_row_guard = None
            if optional_null_fill is None and optional_only_projection:
                if _where_uses_optional_only_label_predicate(
                    query,
                    bound_nullable_aliases=bound_context.nullable_aliases,
                ):
                    raise _unsupported(
                        "Cypher OPTIONAL MATCH label filters over optional-only aliases are not yet supported when projecting optional aliases",
                        field=query.return_.kind,
                        value=[item.expression.text for item in query.return_.items],
                        line=query.return_.span.line,
                        column=query.return_.span.column,
                    )
                optional_projection_row_guard = _projection._optional_projection_row_guard_plan(
                    query,
                    params=params,
                )
                if seed_alias is None and optional_projection_row_guard is None:
                    raise _unsupported(
                        "Cypher MATCH ... OPTIONAL MATCH projections that require null-extension for optional aliases are only supported from a single-node seed MATCH",
                        field=query.return_.kind,
                        value=[item.expression.text for item in query.return_.items],
                        line=query.return_.span.line,
                        column=query.return_.span.column,
                    )
            elif optional_null_fill is None and _return_references_only_bound_aliases(
                query,
                alias_targets=alias_targets,
                params=params,
                bound_nullable_aliases=bound_context.nullable_aliases,
            ):
                optional_projection_row_guard = _projection._optional_projection_row_guard_plan(
                    query,
                    params=params,
                )
            optional_arm_has_no_null_extension_mechanism = (
                len(query.matches) >= 2 and any(m.optional for m in query.matches)
                and empty_result_row is None and optional_null_fill is None and optional_projection_row_guard is None
            )
            if optional_arm_has_no_null_extension_mechanism:
                raise _unsupported(
                    "Cypher OPTIONAL MATCH null-extension is not yet supported for this optional-arm shape in the local compiler (this lowering would drop unmatched rows)",
                    field=query.return_.kind,
                    value=[item.expression.text for item in query.return_.items],
                    line=query.return_.span.line,
                    column=query.return_.span.column,
                )
            return _attach_graph_context(CompiledCypherQuery(
                Chain(
                    _lower_projection_chain(
                        query,
                        lowered,
                        params=params,
                        plan=plan,
                        bound_visible_aliases=bound_context.visible_aliases,
                        semantic_entity_kinds=bound_context.entity_kinds,
                    ),
                    where=lowered.where,
                ),
                seed_rows=False,
                post_processing=_normalize_post_processing(
                    CompiledCypherPostProcessing(
                        result_projection=_projection._result_projection_plan(plan, alias_targets=alias_targets),
                        empty_result_row=empty_result_row,
                        optional_null_fill=optional_null_fill,
                        optional_projection_row_guard=optional_projection_row_guard,
                    )
                ),
            ))

    alias_targets = _alias_target(lowered.query)
    _reject_variable_length_relationship_alias_path_carriers(
        query,
        alias_targets=alias_targets,
        params=params,
    )
    if query.unwinds and query.matches:
        specs = [_aggregate_spec(item, params=params, alias_targets=alias_targets) for item in query.return_.items]
        plans = [_post_aggregate_expr_plan(item, params=params, alias_targets=alias_targets) for item in query.return_.items]
        if any(entry is not None for entry in (*specs, *plans)):
            _reject_aggregates_missing_the_null_row(specs, plans)
    return _attach_graph_context(_lower_general())
