"""Bound-IR context and logical plan routing for compiled Cypher."""
from __future__ import annotations

from dataclasses import replace
from typing import AbstractSet, Any, Dict, Mapping, Optional, Sequence, Set, Tuple, cast
from typing_extensions import Literal

from graphistry.compute.ast import ASTObject
from graphistry.compute.exceptions import ErrorCode, GFQLValidationError
from graphistry.compute.gfql.cypher.ast import CypherQuery
from graphistry.compute.gfql.cypher.call_procedures import (
    CompiledCypherProcedureCall,
    ProcedureOutputColumn as CompiledProcedureOutputColumn,
    compile_cypher_call,
)
from graphistry.compute.gfql.cypher.lowering_types import (
    CompiledCypherExecutionExtras,
    CompiledCypherQuery,
    _BoundLoweringContext,
    _execution_extras_with,
)
from graphistry.compute.gfql.defer_codes import LOGICAL_PLAN_DEFER_OPTIONAL_MATCH_REENTRY
from graphistry.compute.gfql.ir.bound_ir import BoundIR
from graphistry.compute.gfql.ir.compilation import PlanContext
from graphistry.compute.gfql.ir.logical_plan import (
    Join as LogicalJoin,
    LogicalPlan,
    PatternMatch,
    ProcedureCall as LogicalProcedureCall,
    ProcedureOutputColumn as LogicalProcedureOutputColumn,
    Project as LogicalProject,
    RowSchema as LogicalRowSchema,
)
from graphistry.compute.gfql.ir.query_graph import QueryGraph
from graphistry.compute.gfql.ir.types import ScalarType
from graphistry.compute.gfql.ir.verifier import verify as verify_logical_plan
from graphistry.compute.gfql.logical_planner import LogicalPlanner


def _logical_schema_for_call_outputs(
    output_columns: Sequence[CompiledProcedureOutputColumn],
) -> LogicalRowSchema:
    return LogicalRowSchema(
        columns={
            output.output_name: ScalarType(kind="unknown", nullable=True)
            for output in output_columns
        }
    )


def _logical_plan_from_compiled_call(compiled_call: CompiledCypherProcedureCall) -> LogicalPlan:
    return LogicalProcedureCall(
        op_id=1,
        procedure=compiled_call.procedure,
        backend=compiled_call.backend,
        algorithm=compiled_call.algorithm,
        call_function=compiled_call.call_function,
        result_kind=compiled_call.result_kind,
        row_kind=compiled_call.row_kind,
        output_columns=tuple(
            LogicalProcedureOutputColumn(
                source_name=output.source_name,
                output_name=output.output_name,
            )
            for output in compiled_call.output_columns
        ),
        call_params=dict(compiled_call.call_params),
        output_schema=_logical_schema_for_call_outputs(compiled_call.output_columns),
    )


def _verify_selected_logical_plan(logical_plan: LogicalPlan) -> None:
    diagnostics = verify_logical_plan(logical_plan)
    if diagnostics:
        summary = "; ".join(diagnostic.message for diagnostic in diagnostics[:3])
        raise GFQLValidationError(
            ErrorCode.E108,
            "LogicalPlan verification failed for a query shape selected for LogicalPlan routing",
            field="logical_plan",
            value=summary,
            suggestion="Keep using covered MATCH/WHERE/WITH/RETURN/UNWIND/CALL shapes until richer plan lowering lands.",
            language="cypher",
        )


def _merge_bound_params(
    *,
    params: Optional[Mapping[str, Any]],
    bound_params: Mapping[str, Any],
) -> Optional[Mapping[str, Any]]:
    if not bound_params:
        return params
    # Binder metadata keys are not user runtime params.
    merged: Dict[str, Any] = {key: value for key, value in bound_params.items() if not key.startswith("_binder_")}
    if params:
        merged.update(params)
    return merged


def _bound_visible_aliases(bound_ir: BoundIR) -> AbstractSet[str]:
    if not bound_ir.scope_stack:
        return frozenset()
    # Scope narrowing must respect active scope boundaries.
    return frozenset(bound_ir.scope_stack[-1].visible_vars)


def _bound_nullable_aliases(bound_ir: BoundIR) -> AbstractSet[str]:
    return frozenset(
        alias
        for alias, variable in bound_ir.semantic_table.variables.items()
        if variable.nullable
    )


def _bound_entity_kinds(
    bound_ir: BoundIR,
) -> Mapping[str, Literal["node", "edge", "scalar"]]:
    return {alias: variable.entity_kind for alias, variable in bound_ir.semantic_table.variables.items()}


def _build_bound_lowering_context(
    *,
    bound_ir: BoundIR,
    params: Optional[Mapping[str, Any]],
) -> _BoundLoweringContext:
    return _BoundLoweringContext(
        params=_merge_bound_params(params=params, bound_params=bound_ir.params),
        visible_aliases=_bound_visible_aliases(bound_ir),
        nullable_aliases=_bound_nullable_aliases(bound_ir),
        entity_kinds=_bound_entity_kinds(bound_ir),
    )


def _apply_bound_scope_membership(
    binding_row_aliases: Set[str],
    *,
    alias_targets: Mapping[str, ASTObject],
    bound_visible_aliases: AbstractSet[str],
) -> Set[str]:
    if not bound_visible_aliases:
        return set(binding_row_aliases)
    visible = set(alias_targets.keys()) & set(bound_visible_aliases)
    # Scope membership narrowing must not promote plain source/table projections.
    if not binding_row_aliases:
        return set()
    narrowed = set(binding_row_aliases) & visible
    return narrowed if narrowed else set(binding_row_aliases)


def _logical_plan_from_query_graph(
    query_graph: QueryGraph,
    *,
    optional: bool,
) -> LogicalPlan:
    next_op_id = 1

    def _next_id() -> int:
        nonlocal next_op_id
        op_id = next_op_id
        next_op_id += 1
        return op_id

    if not query_graph.components:
        return LogicalProject(
            op_id=_next_id(),
            input=None,
            expressions=[],
            output_schema=LogicalRowSchema(columns={}),
        )

    base_component = query_graph.components[0]
    current: LogicalPlan = PatternMatch(
        op_id=_next_id(),
        pattern={
            "node_aliases": tuple(base_component.node_aliases),
            "edge_aliases": tuple(base_component.edge_aliases),
            "entry_points": tuple(base_component.entry_points),
        },
        optional=False,
        arm_id=None,
        output_schema=LogicalRowSchema(columns={}),
    )

    for idx, component in enumerate(query_graph.components[1:]):
        arm = query_graph.optional_arms[idx] if idx < len(query_graph.optional_arms) else None
        right = PatternMatch(
            op_id=_next_id(),
            pattern={
                "node_aliases": tuple(component.node_aliases),
                "edge_aliases": tuple(component.edge_aliases),
                "entry_points": tuple(component.entry_points),
            },
            optional=optional and arm is not None,
            arm_id=None if arm is None else arm.arm_id,
            output_schema=LogicalRowSchema(columns={}),
        )
        join_aliases = component.entry_points if arm is None else sorted(arm.join_aliases)
        current = LogicalJoin(
            op_id=_next_id(),
            left=current,
            right=right,
            condition={"join_aliases": tuple(join_aliases)},
            join_type="left" if optional and arm is not None else "inner",
            output_schema=LogicalRowSchema(columns={}),
        )

    return LogicalProject(
        op_id=_next_id(),
        input=current,
        expressions=["connected_optional_match" if optional else "connected_match_join"],
        output_schema=LogicalRowSchema(columns={}),
    )


def _logical_plan_route_for_query(
    query: CypherQuery,
    *,
    bound_ir: BoundIR,
    params: Optional[Mapping[str, Any]] = None,
    allow_unknown_match_aliases: bool = False,
) -> Tuple[Optional[LogicalPlan], Optional[str], Optional[str]]:
    ctx = PlanContext()
    if query.call is not None:
        compiled_call = compile_cypher_call(query.call, params=params)
        logical_plan = _logical_plan_from_compiled_call(compiled_call)
        _verify_selected_logical_plan(logical_plan)
        return logical_plan, None, None
    try:
        logical_plan = LogicalPlanner(
            allow_unknown_match_aliases=allow_unknown_match_aliases
        ).plan(bound_ir, ctx)
    except GFQLValidationError as exc:
        context = getattr(exc, "context", None)
        defer_code = (
            context.get("logical_plan_defer_code")
            if isinstance(context, dict)
            else None
        )
        return None, str(exc.message), cast(Optional[str], defer_code)
    _verify_selected_logical_plan(logical_plan)
    return logical_plan, None, None


def _attach_logical_plan_route(
    result: CompiledCypherQuery,
    *,
    logical_plan: Optional[LogicalPlan],
    logical_plan_defer_reason: Optional[str],
    logical_plan_defer_code: Optional[str],
) -> CompiledCypherQuery:
    result_extras = result.execution_extras or CompiledCypherExecutionExtras()
    if result.optional_reentry:
        if result.logical_plan is not None:
            effective_logical_plan = result.logical_plan
            effective_defer_reason = None
            effective_defer_code = None
        else:
            effective_logical_plan = None
            effective_defer_reason = (
                logical_plan_defer_reason
                or result.logical_plan_defer_reason
                or "LogicalPlanner skeleton does not yet support OPTIONAL MATCH planning for reentry"
            )
            effective_defer_code = (
                logical_plan_defer_code
                or result.logical_plan_defer_code
                or LOGICAL_PLAN_DEFER_OPTIONAL_MATCH_REENTRY
            )
    else:
        effective_logical_plan = result.logical_plan if result.logical_plan is not None else logical_plan
        if effective_logical_plan is not None:
            effective_defer_reason = None
            effective_defer_code = None
        elif logical_plan_defer_reason is not None:
            effective_defer_reason = logical_plan_defer_reason
            effective_defer_code = logical_plan_defer_code
        else:
            effective_defer_reason = result.logical_plan_defer_reason
            effective_defer_code = result.logical_plan_defer_code
    return replace(
        result,
        execution_extras=_execution_extras_with(
            result,
            connected_optional_match=result_extras.connected_optional_match,
            connected_match_join=result_extras.connected_match_join,
            query_graph=result_extras.query_graph,
            start_nodes_query=result.start_nodes_query,
            optional_reentry=result.optional_reentry,
            reentry_plan=result.reentry_plan,
            scope_stack=result_extras.scope_stack,
            logical_plan=effective_logical_plan,
            logical_plan_defer_reason=effective_defer_reason,
            logical_plan_defer_code=effective_defer_code,
        ),
    )
