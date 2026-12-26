"""CALL and GRAPH constructor lowering."""
from __future__ import annotations

from typing import Any, List, Mapping, Optional, Tuple, cast
from typing_extensions import Literal

from graphistry.compute.ast import ASTEdge, ASTNode, ASTObject
from graphistry.compute.chain import Chain
from graphistry.compute.gfql.cypher.ast import (
    CypherQuery,
    GraphBinding,
    GraphConstructor,
    ReturnClause,
)
from graphistry.compute.gfql.cypher.call_procedures import compile_cypher_call
from graphistry.compute.gfql.cypher.lowering_common import _unsupported
from graphistry.compute.gfql.cypher.lowering_expressions import (
    _expr_non_aggregate_match_aliases,
    _row_expr_arg,
    _validate_row_expr_scope,
)
from graphistry.compute.gfql.cypher.lowering_logical_plan import (
    _logical_plan_from_compiled_call,
    _logical_plan_route_for_query,
    _verify_selected_logical_plan,
)
from graphistry.compute.gfql.cypher.lowering_patterns import _alias_target
from graphistry.compute.gfql.cypher.lowering_row_stages import _lower_row_only_sequence_with_scope
from graphistry.compute.gfql.cypher.lowering_types import (
    CompiledCypherExecutionExtras,
    CompiledCypherQuery,
    CompiledGraphBinding,
    CompiledGraphResidualFilter,
    LoweredCypherMatch,
    _normalize_execution_extras,
)
from graphistry.compute.gfql.cypher.lowering_where import lower_match_query
from graphistry.compute.gfql.frontends.cypher.binder import FrontendBinder
from graphistry.compute.gfql.ir.compilation import PlanContext


def _cypher_return_output_names(clause: ReturnClause) -> Tuple[str, ...]:
    names: List[str] = []
    for item in clause.items:
        if item.expression.text == "*":
            raise _unsupported(
                "Cypher UNION does not yet support RETURN * branches in the local compiler",
                field="return",
                value=item.expression.text,
                line=item.span.line,
                column=item.span.column,
            )
        names.append(item.alias or item.expression.text)
    return tuple(names)


def _compile_call_query(
    query: CypherQuery,
    *,
    params: Optional[Mapping[str, Any]] = None,
) -> CompiledCypherQuery:
    if query.call is None:
        raise ValueError("Expected query.call for Cypher CALL compilation")
    if query.matches or query.where is not None or query.reentry_matches or any(
        where_clause is not None for where_clause in query.reentry_wheres
    ):
        raise _unsupported(
            "Cypher CALL is only supported in standalone or row-only local queries",
            field="call",
            value=query.call.procedure,
            line=query.call.span.line,
            column=query.call.span.column,
        )
    compiled_call = compile_cypher_call(query.call, params=params)
    is_bare_call = (
        not query.unwinds
        and not query.with_stages
        and query.order_by is None
        and query.skip is None
        and query.limit is None
        and len(query.return_.items) == 1
        and query.return_.items[0].expression.text == "*"
    )
    if compiled_call.result_kind == "graph":
        if not is_bare_call:
            raise _unsupported(
                "Graph-preserving Cypher CALL procedures are only supported as standalone local queries",
                field="call",
                value=query.call.procedure,
                line=query.call.span.line,
                column=query.call.span.column,
            )
        return CompiledCypherQuery(
            Chain([]),
            seed_rows=False,
            procedure_call=compiled_call,
        )
    if is_bare_call:
        return CompiledCypherQuery(
            Chain([]),
            seed_rows=False,
            procedure_call=compiled_call,
        )
    return _lower_row_only_sequence_with_scope(
        query,
        params=params,
        initial_row_columns={output.output_name for output in compiled_call.output_columns},
        seed_rows=False,
        procedure_call=compiled_call,
    )


# Current strict path: accept only residuals that filter one node/edge table.
# Row-shaped cases need an explicit eager boundary, not hidden materialization.
def _compile_graph_residual_filters(
    lowered: LoweredCypherMatch,
    *,
    alias_targets: Mapping[str, ASTObject],
    params: Optional[Mapping[str, Any]],
    line: int,
    column: int,
) -> Tuple[CompiledGraphResidualFilter, ...]:
    if lowered.row_where is None and not lowered.row_pre_filters:
        return ()

    unsupported_pre_filters = [op.function for op in lowered.row_pre_filters if op.function != "search_any"]
    if unsupported_pre_filters or lowered.row_where is None:
        raise _unsupported(
            "Cypher GRAPH constructors do not yet support pattern-predicate residuals inside GRAPH { }",
            field="graph_constructor",
            value=unsupported_pre_filters or "row_pre_filters",
            line=line,
            column=column,
        )

    expr = lowered.row_where
    expr_aliases = _expr_non_aggregate_match_aliases(
        expr.text,
        alias_targets=alias_targets,
        params=params,
        field="graph_constructor",
        line=expr.span.line,
        column=expr.span.column,
    )
    pre_filter_aliases = {
        cast(str, op.params.get("alias"))
        for op in lowered.row_pre_filters
        if isinstance(op.params.get("alias"), str)
    }
    aliases = expr_aliases | pre_filter_aliases
    if len(aliases) != 1:
        raise _unsupported(
            "Cypher GRAPH residual predicates must reference exactly one node or edge alias to be applied as graph masks",
            field="graph_constructor",
            value=expr.text,
            line=expr.span.line,
            column=expr.span.column,
        )

    alias = next(iter(aliases))
    target = alias_targets.get(alias)
    if isinstance(target, ASTNode):
        kind: Literal["node", "edge"] = "node"
        if not (
            len(lowered.query) == 1
            and isinstance(lowered.query[0], ASTNode)
            and lowered.query[0]._name == alias
        ):
            raise _unsupported(
                "Cypher GRAPH node residual predicates are only supported for single-node GRAPH MATCH masks",
                field="graph_constructor",
                value=expr.text,
                line=expr.span.line,
                column=expr.span.column,
            )
    elif isinstance(target, ASTEdge):
        kind = "edge"
    else:
        raise _unsupported(
            "Cypher GRAPH residual predicates must target a node or edge alias",
            field="graph_constructor",
            value=alias,
            line=expr.span.line,
            column=expr.span.column,
        )

    _validate_row_expr_scope(
        expr.text,
        alias_targets=alias_targets,
        active_match_alias=alias,
        allowed_match_aliases={alias},
        unwind_aliases=(),
        params=params,
        field="graph_constructor",
        line=expr.span.line,
        column=expr.span.column,
    )
    return (
        CompiledGraphResidualFilter(
            alias=alias,
            kind=kind,
            expr=_row_expr_arg(expr, params=params, alias_targets=alias_targets, field="graph_constructor"),
            pre_filters=tuple(lowered.row_pre_filters),
        ),
    )


def _compile_graph_constructor(
    constructor: GraphConstructor,
    *,
    params: Optional[Mapping[str, Any]] = None,
) -> CompiledCypherQuery:
    """Compile a GRAPH { ... } constructor body into a CompiledCypherQuery.

    Supports both MATCH-based constructors (subgraph extraction) and
    CALL-based constructors (graph-preserving procedure execution).
    """
    if not constructor.matches and constructor.call is None:
        raise _unsupported(
            "Graph constructor must contain at least one MATCH or CALL clause",
            field="graph_constructor",
            value="GRAPH { }",
            line=constructor.span.line,
            column=constructor.span.column,
        )

    if constructor.call is not None:
        # CALL-based constructor: compile the procedure call
        compiled_call = compile_cypher_call(constructor.call, params=params)
        if compiled_call.result_kind != "graph":
            raise _unsupported(
                "Only graph-preserving CALL procedures (with .write()) are allowed inside a graph constructor",
                field="graph_constructor",
                value=constructor.call.procedure,
                line=constructor.call.span.line,
                column=constructor.call.span.column,
            )
        call_logical_plan = _logical_plan_from_compiled_call(compiled_call)
        _verify_selected_logical_plan(call_logical_plan)
        return CompiledCypherQuery(
            Chain([]),
            seed_rows=False,
            procedure_call=compiled_call,
            execution_extras=_normalize_execution_extras(
                CompiledCypherExecutionExtras(logical_plan=call_logical_plan)
            ),
        )

    # MATCH-based constructor: lower match + where into a chain
    synthetic = CypherQuery(
        matches=constructor.matches,
        where=constructor.where,
        call=None,
        unwinds=(),
        with_stages=(),
        return_=ReturnClause(
            items=(),
            distinct=False,
            kind="return",
            span=constructor.span,
        ),
        order_by=None,
        skip=None,
        limit=None,
        row_sequence=(),
        trailing_semicolon=False,
        span=constructor.span,
        reentry_unwinds=(),
    )
    lowered = lower_match_query(synthetic, params=params, allow_cross_relationship_row_where=False)
    alias_targets = _alias_target(lowered.query)
    graph_residual_filters = _compile_graph_residual_filters(
        lowered,
        alias_targets=alias_targets,
        params=params,
        line=constructor.span.line,
        column=constructor.span.column,
    )
    constructor_bound_ir = FrontendBinder().bind(synthetic, PlanContext(), strict_name_resolution=True)
    (
        constructor_logical_plan,
        constructor_logical_plan_defer_reason,
        constructor_logical_plan_defer_code,
    ) = _logical_plan_route_for_query(
        synthetic,
        bound_ir=constructor_bound_ir,
        params=params,
        allow_unknown_match_aliases=True,
    )
    return CompiledCypherQuery(
        Chain(lowered.query, where=lowered.where),
        seed_rows=False,
        execution_extras=_normalize_execution_extras(
            CompiledCypherExecutionExtras(
                logical_plan=constructor_logical_plan,
                logical_plan_defer_reason=constructor_logical_plan_defer_reason,
                logical_plan_defer_code=constructor_logical_plan_defer_code,
            )
        ),
        graph_residual_filters=graph_residual_filters,
    )


def _compile_graph_bindings(
    bindings: Tuple[GraphBinding, ...],
    *,
    params: Optional[Mapping[str, Any]] = None,
) -> Tuple[CompiledGraphBinding, ...]:
    """Compile a sequence of GRAPH g = GRAPH { ... } bindings."""
    compiled: List[CompiledGraphBinding] = []
    for binding in bindings:
        compiled_query = _compile_graph_constructor(binding.constructor, params=params)
        use_ref = binding.constructor.use.ref if binding.constructor.use is not None else None
        compiled.append(CompiledGraphBinding(
            name=binding.name,
            chain=compiled_query.chain,
            procedure_call=compiled_query.procedure_call,
            use_ref=use_ref,
            logical_plan=compiled_query.logical_plan,
            logical_plan_defer_reason=compiled_query.logical_plan_defer_reason,
            graph_residual_filters=compiled_query.graph_residual_filters,
        ))
    return tuple(compiled)
