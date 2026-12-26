"""Connected OPTIONAL MATCH lowering."""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, cast
from typing_extensions import Literal

from graphistry.compute.ast import ASTCall, ASTNode, ASTObject, distinct, return_, where_rows
from graphistry.compute.chain import Chain
from graphistry.compute.exceptions import GFQLValidationError
from graphistry.compute.gfql.cypher.ast import (
    CypherParams,
    CypherLiteral,
    CypherQuery,
    ExpressionText,
    LabelRef,
    MatchClause,
    NodePattern,
    ProjectionStage,
    PropertyRef,
    RelationshipPattern,
    WhereClause,
    WherePatternPredicate,
)
from graphistry.compute.gfql.cypher.lowering_aggregates import (
    _active_match_alias,
    _aggregate_spec,
    _post_aggregate_expr_plan,
)
from graphistry.compute.gfql.cypher.lowering_common import _unsupported
from graphistry.compute.gfql.cypher.lowering_connected_join import (
    _connected_component_from_pattern,
    _rewrite_connected_join_expr,
)
from graphistry.compute.gfql.cypher.lowering_expressions import (
    _is_zoned_iso_temporal_comparison,
    _row_expr_arg,
    _row_where_predicate_text,
)
from graphistry.compute.gfql.cypher.lowering_logical_plan import _logical_plan_from_query_graph
from graphistry.compute.gfql.cypher.lowering_match_stages import _lower_match_alias_stage
from graphistry.compute.gfql.cypher.lowering_ordering import (
    _append_page_ops,
    _lower_order_by_clause,
)
from graphistry.compute.gfql.cypher.lowering_patterns import (
    _alias_target,
    _match_clause_aliases,
    _match_pattern_elements,
    _single_node_seed_alias,
    lower_match_clause,
)
from graphistry.compute.gfql.cypher.lowering_types import (
    CompiledCypherExecutionExtras,
    CompiledCypherQuery,
    ConnectedOptionalMatchPlan,
    _OptionalMatchArm,
    _StageScope,
    _normalize_execution_extras,
)
from graphistry.compute.gfql.cypher.lowering_where import (
    _apply_label_where,
    _apply_literal_where,
    _extract_relationship_type_where,
    _lower_negated_pattern_predicate_to_row_filter,
    _lower_pattern_predicate_to_row_marker,
    _rewrite_where_expr_patterns_to_markers,
    _where_pattern_predicate_marker_col,
)
from graphistry.compute.gfql.ir.query_graph import ConnectedComponent, OptionalArm, QueryGraph
from graphistry.compute.gfql.same_path_types import WhereComparison, col, compare


def _clause_has_variable_length_relationship(clause: MatchClause) -> bool:
    for pat in clause.patterns:
        for el in pat:
            if isinstance(el, RelationshipPattern) and (
                el.min_hops is not None or el.max_hops is not None
                or el.to_fixed_point
            ):
                return True
    return False


def _clause_repeats_a_node_alias(clause: MatchClause) -> bool:
    """A self-loop like ``(a)-[r]-(a)``: per-clause ``_alias_target`` cannot represent it."""
    seen_nodes: Set[str] = set()
    for pat in clause.patterns:
        for el in pat:
            if isinstance(el, NodePattern) and el.variable is not None:
                if el.variable in seen_nodes:
                    return True
                seen_nodes.add(el.variable)
    return False


def _is_connected_optional_match_query(query: CypherQuery) -> bool:
    """Detect: 1 non-optional MATCH + 1-or-more OPTIONAL MATCH clauses.

    Returns True when the first clause is non-optional and every subsequent
    clause is optional, and the query has no WITH/UNWIND/CALL stages.
    The first MATCH may be a single-node or connected pattern.
    """
    if len(query.matches) < 2:
        return False
    if query.matches[0].optional:
        return False
    if not all(m.optional for m in query.matches[1:]):
        return False
    if query.with_stages or query.unwinds or query.call is not None or query.row_sequence:
        return False
    base_match_is_comma_separated_patterns = len(query.matches[0].patterns) > 1
    if base_match_is_comma_separated_patterns:
        return False
    if any(_clause_has_variable_length_relationship(m) for m in query.matches[1:]):
        return False
    if any(_clause_repeats_a_node_alias(m) for m in query.matches):
        return False
    return True


def _apply_where_to_ops(
    where: Optional[WhereClause],
    alias_targets: Dict[str, ASTObject],
    *,
    params: Optional[CypherParams],
    requested_property_columns: Optional[Mapping[str, Sequence[str]]] = None,
) -> Tuple[List[WhereComparison], List[ExpressionText], List[ASTCall]]:
    """Apply a WHERE clause's predicates to already-lowered ops.

    Label predicates mutate the ASTNode filter in *alias_targets* (in-place).
    Property-comparison predicates are returned as ``WhereComparison`` entries
    for the chain's ``where`` list. Expressions that cannot be lowered to
    node/edge filter dicts are returned as row-expression filters so connected
    OPTIONAL MATCH lowering can apply them via ``where_rows(expr=...)``.
    """
    where_out: List[WhereComparison] = []
    row_expr_filters: List[ExpressionText] = []
    row_pre_filters: List[ASTCall] = []
    if where is None:
        return where_out, row_expr_filters, row_pre_filters
    where_expr, where_pattern_row_filters = _rewrite_where_expr_patterns_to_markers(
        where=where,
        alias_targets=alias_targets,
        params=params,
        requested_property_columns=requested_property_columns,
    )
    row_pre_filters.extend(where_pattern_row_filters)
    marker_cols_in_use: Set[str] = {
        cast(str, op.params.get("out_col"))  # hygiene-ok: explicit-cast -- marker pre-filters set out_col
        for op in row_pre_filters
        if isinstance(op.params.get("out_col"), str)
    }
    if where_expr is not None:
        type_where = _extract_relationship_type_where(
            where_expr,
            alias_targets=alias_targets,
            params=params,
        )
        if type_where is not None:
            left, op, right = type_where
            _apply_literal_where(alias_targets, left=left, op=op, right=right, params=params)
        else:
            rewritten = _rewrite_connected_join_expr(
                where_expr,
                alias_targets=alias_targets,
                params=params,
                field="where",
                line=where_expr.span.line,
                column=where_expr.span.column,
            )
            if rewritten is not None:
                row_expr_filters.append(rewritten)
    for predicate in where.predicates:
        if isinstance(predicate, WherePatternPredicate):
            if predicate.negated:
                row_pre_filters.append(
                    _lower_negated_pattern_predicate_to_row_filter(
                        predicate,
                        alias_targets=alias_targets,
                        params=params,
                        requested_property_columns=requested_property_columns,
                    )
                )
                continue
            marker_col = _where_pattern_predicate_marker_col(
                predicate.span,
                existing=marker_cols_in_use,
            )
            row_pre_filters.append(
                _lower_pattern_predicate_to_row_marker(
                    predicate,
                    alias_targets=alias_targets,
                    params=params,
                    out_col=marker_col,
                )
            )
            row_expr_filters.append(ExpressionText(text=marker_col, span=predicate.span))
            continue
        if isinstance(predicate.left, LabelRef):
            _apply_label_where(alias_targets, left=predicate.left)
            continue
        if isinstance(predicate.right, PropertyRef):
            # Both sides must be aliases of this clause, else runtime raises ValueError.
            for ref in (predicate.left, predicate.right):
                if ref.alias not in alias_targets:
                    raise _unsupported(
                        f"Cypher WHERE property comparison references alias '{ref.alias}' which is not bound in this MATCH clause",
                        field="where",
                        value=f"{predicate.left.alias}.{predicate.left.property} {predicate.op} {predicate.right.alias}.{predicate.right.property}",
                        line=predicate.span.line,
                        column=predicate.span.column,
                    )
            where_out.append(
                compare(
                    col(predicate.left.alias, predicate.left.property),
                    cast(Any, predicate.op),  # hygiene-ok: explicit-cast -- only comparison operators reach here
                    col(predicate.right.alias, predicate.right.property),
                )
            )
            continue
        if _is_zoned_iso_temporal_comparison(predicate, params=params):  # type: ignore[arg-type]
            zoned_row_expr = _row_where_predicate_text(predicate, params=params)  # type: ignore[arg-type]
            if zoned_row_expr is not None:
                row_expr_filters.append(ExpressionText(text=zoned_row_expr, span=predicate.span))
                continue
        _apply_literal_where(
            alias_targets,
            left=predicate.left,
            op=predicate.op,
            right=predicate.right,
            params=params,
        )
    return where_out, row_expr_filters, row_pre_filters


def _compile_connected_optional_match(
    query: CypherQuery,
    *,
    params: Optional[CypherParams] = None,
    semantic_entity_kinds: Optional[Mapping[str, Literal["node", "edge", "scalar"]]] = None,
    post_join_row_filter: Optional[ExpressionText] = None,
) -> Optional[CompiledCypherQuery]:
    """Compile a MATCH + N OPTIONAL MATCH query.

    Lowers each clause independently, builds one arm per OPTIONAL MATCH for
    chained left-outer-joins at runtime, and delegates RETURN / ORDER BY /
    SKIP / LIMIT to the standard row pipeline.

    Returns None to DEFER to the general lowering for sub-shapes it serves
    better (post-aggregate expressions; the 2-match single-node-seed
    whole-row null-fill path).
    """
    from graphistry.compute.gfql.cypher import projection_planning as _projection

    base_clause = query.matches[0]
    base_ops = lower_match_clause(base_clause, params=params)
    base_alias_targets = _alias_target(base_ops)
    base_aliases = _match_clause_aliases(base_clause)
    base_where, base_row_expr_filters, base_row_pre_filters = _apply_where_to_ops(
        base_clause.where,
        base_alias_targets,
        params=params,
    )
    base_chain_ops: List[ASTObject] = list(base_ops)
    base_chain_ops.extend(base_row_pre_filters)
    for expr in base_row_expr_filters:
        base_chain_ops.append(
            where_rows(
                expr=_row_expr_arg(
                    expr,
                    params=params,
                    alias_targets={},
                    field="where",
                )
            )
        )
    base_chain = Chain(base_chain_ops, where=base_where)

    arms: List[_OptionalMatchArm] = []
    optional_components: List[ConnectedComponent] = []
    optional_arms_meta: List[OptionalArm] = []
    all_known_aliases = set(base_aliases)
    combined_alias_targets: Dict[str, ASTObject] = dict(base_alias_targets)

    for opt_clause in query.matches[1:]:
        opt_ops = lower_match_clause(opt_clause, params=params)
        opt_alias_targets = _alias_target(opt_ops)
        opt_aliases = _match_clause_aliases(opt_clause)
        shared_aliases = all_known_aliases & opt_aliases
        opt_only_aliases = opt_aliases - all_known_aliases

        if not shared_aliases:
            raise _unsupported(
                "Cypher connected MATCH + OPTIONAL MATCH requires at least one shared alias between the two patterns",
                field="match",
                value=None,
                line=opt_clause.span.line,
                column=opt_clause.span.column,
            )

        shared_node_aliases = sorted(
            alias for alias in shared_aliases
            if isinstance(combined_alias_targets.get(alias), ASTNode)
            or isinstance(opt_alias_targets.get(alias), ASTNode)
        )
        if not shared_node_aliases:
            raise _unsupported(
                "Cypher connected MATCH + OPTIONAL MATCH requires at least one shared node alias for the join",
                field="match",
                value=sorted(shared_aliases),
                line=opt_clause.span.line,
                column=opt_clause.span.column,
            )

        opt_where, opt_row_expr_filters, opt_row_pre_filters = _apply_where_to_ops(
            opt_clause.where,
            opt_alias_targets,
            params=params,
        )
        opt_chain_ops: List[ASTObject] = list(opt_ops)
        opt_chain_ops.extend(opt_row_pre_filters)
        for expr in opt_row_expr_filters:
            opt_chain_ops.append(
                where_rows(
                    expr=_row_expr_arg(
                        expr,
                        params=params,
                        alias_targets={},
                        field="where",
                    )
                )
            )
        arms.append(_OptionalMatchArm(
            chain=Chain(opt_chain_ops, where=opt_where),
            shared_node_aliases=tuple(shared_node_aliases),
            opt_only_aliases=tuple(sorted(opt_only_aliases)),
        ))
        optional_components.append(
            _connected_component_from_pattern(
                _match_pattern_elements(opt_clause),
                entry_points=shared_node_aliases,
            )
        )
        optional_arms_meta.append(
            OptionalArm(
                arm_id=f"optional_arm_{len(optional_arms_meta) + 1}",
                join_aliases=frozenset(shared_node_aliases),
                nullable_aliases=frozenset(opt_only_aliases),
            )
        )

        all_known_aliases.update(opt_aliases)
        for alias, target in opt_alias_targets.items():
            if alias not in combined_alias_targets:
                combined_alias_targets[alias] = target

    # Build the row-pipeline ops that will run on the joined DataFrame.
    try:
        active = _active_match_alias(query, alias_targets=combined_alias_targets, params=params)
    except GFQLValidationError:
        active = next(iter(combined_alias_targets)) if combined_alias_targets else None

    item_aggregate_specs = [
        _aggregate_spec(item, params=params, alias_targets=combined_alias_targets)
        for item in query.return_.items
    ]
    return_aggregate_specs = [spec for spec in item_aggregate_specs if spec is not None]
    if any(
        spec is None
        and _post_aggregate_expr_plan(item, params=params, alias_targets=combined_alias_targets) is not None
        for item, spec in zip(query.return_.items, item_aggregate_specs)
    ):
        return None
    has_aggregates = bool(return_aggregate_specs)
    if has_aggregates:
        if any(item.expression.text in combined_alias_targets for item in query.return_.items):
            raise _unsupported(
                "Cypher whole-row alias projections alongside aggregates are not yet supported for MATCH ... OPTIONAL MATCH in the local compiler",
                field=query.return_.kind,
                value=[item.expression.text for item in query.return_.items],
                line=query.return_.span.line,
                column=query.return_.span.column,
            )
        if any(
            spec.distinct and spec.expr_text is not None and spec.expr_text in combined_alias_targets
            for spec in return_aggregate_specs
        ):
            raise _unsupported(
                "Cypher DISTINCT aggregates over whole node/edge aliases are not yet supported for MATCH ... OPTIONAL MATCH in the local compiler",
                field=query.return_.kind,
                value=[item.expression.text for item in query.return_.items],
                line=query.return_.span.line,
                column=query.return_.span.column,
            )
        final_stage = ProjectionStage(
            clause=query.return_,
            where=None,
            order_by=query.order_by,
            skip=query.skip,
            limit=query.limit,
            span=query.return_.span,
        )
        agg_scope = _StageScope(
            mode="match_alias",
            alias_targets=dict(combined_alias_targets),
            active_alias=active,
            row_columns=set(),
            projected_columns={},
            seed_rows=False,
            relationship_count=0,
            allowed_match_aliases=set(combined_alias_targets),
        )
        post_join_ops, _agg_scope, _agg_projection = _lower_match_alias_stage(
            final_stage,
            scope=agg_scope,
            params=params,
            final_stage=True,
            semantic_entity_kinds=semantic_entity_kinds,
        )
    else:
        plan = _projection._build_projection_plan(
            query.return_,
            alias_targets=combined_alias_targets,
            active_alias=active,
            params=params,
            semantic_entity_kinds=semantic_entity_kinds,
        )
        served_by_general_optional_null_fill = (
            plan.whole_row_output_names
            and len(query.matches) == 2
            and _single_node_seed_alias(query.matches[0]) is not None
        )
        if served_by_general_optional_null_fill:
            return None

        post_join_ops = []
        if not plan.whole_row_output_names:
            post_join_ops.append(return_(plan.projection_items))
        if query.return_.distinct:
            post_join_ops.append(distinct())
        if query.order_by is not None:
            post_join_ops.append(
                _lower_order_by_clause(
                    query.order_by,
                    plan=plan,
                    alias_targets=combined_alias_targets,
                    params=params,
                )
            )
        _append_page_ops(post_join_ops, query=query, params=params)
    if post_join_row_filter is not None:
        post_join_ops = [
            where_rows(
                expr=_row_expr_arg(
                    post_join_row_filter,
                    params=params,
                    alias_targets={},
                    field="where",
                )
            ),
            *post_join_ops,
        ]
    query_graph = QueryGraph(
        components=[
            _connected_component_from_pattern(
                _match_pattern_elements(base_clause),
                entry_points=(),
            ),
            *optional_components,
        ],
        boundary_aliases={},
        optional_arms=optional_arms_meta,
    )
    logical_plan = _logical_plan_from_query_graph(query_graph, optional=True)

    return CompiledCypherQuery(
        chain=base_chain,
        seed_rows=False,
        execution_extras=_normalize_execution_extras(
            CompiledCypherExecutionExtras(
                connected_optional_match=ConnectedOptionalMatchPlan(
                    base_chain=base_chain,
                    arms=tuple(arms),
                    post_join_chain=Chain(post_join_ops),
                ),
                query_graph=query_graph,
                logical_plan=logical_plan,
            )
        ),
    )
