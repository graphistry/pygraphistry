"""Compiled-query, plan and stage dataclasses for Cypher lowering."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import AbstractSet, Any, Dict, List, Mapping, Optional, Set, Tuple
from typing_extensions import Literal

from graphistry.compute.ast import ASTCall, ASTObject
from graphistry.compute.chain import Chain
from graphistry.compute.gfql.cypher.ast import ExpressionText
from graphistry.compute.gfql.cypher.call_procedures import CompiledCypherProcedureCall
from graphistry.compute.gfql.cypher.reentry_plan import ReentryPlan
from graphistry.compute.gfql.cypher.shortest_path_guards import RequiredBindingsExistencePlan
from graphistry.compute.gfql.ir.bound_ir import ScopeFrame
from graphistry.compute.gfql.ir.logical_plan import LogicalPlan
from graphistry.compute.gfql.ir.query_graph import QueryGraph
from graphistry.compute.gfql.same_path_types import WhereComparison


@dataclass(frozen=True)
class LoweredCypherMatch:
    query: List[ASTObject]
    where: List[WhereComparison]
    row_where: Optional[ExpressionText] = None
    row_pre_filters: Tuple[ASTCall, ...] = ()


@dataclass(frozen=True)
class CompiledCypherPostProcessing:
    result_projection: Optional["ResultProjectionPlan"] = None
    empty_result_row: Optional[Dict[str, Any]] = None
    # Guard: empty_result_row may only null-extend a bound incoming row.
    empty_result_row_guard: Optional[RequiredBindingsExistencePlan] = None
    optional_null_fill: Optional["OptionalNullFillPlan"] = None
    optional_projection_row_guard: Optional["OptionalProjectionRowGuardPlan"] = None


@dataclass(frozen=True)
class CompiledCypherExecutionExtras:
    connected_optional_match: Optional["ConnectedOptionalMatchPlan"] = None
    connected_match_join: Optional["ConnectedMatchJoinPlan"] = None
    query_graph: Optional[QueryGraph] = None
    start_nodes_query: Optional["CompiledCypherQuery"] = None
    optional_reentry: bool = False
    reentry_plan: Optional[ReentryPlan] = None
    scope_stack: Tuple[ScopeFrame, ...] = ()
    logical_plan: Optional[LogicalPlan] = None
    logical_plan_defer_reason: Optional[str] = None
    logical_plan_defer_code: Optional[str] = None


@dataclass(frozen=True)
class CompiledGraphResidualFilter:
    """GRAPH WHERE expression left after normal chain-filter lowering.

    Example: ``GRAPH { MATCH (n) WHERE n.score > 1 OR n.score IS NULL }``.
    The OR cannot fit the Chain's simple node-filter map, but it still reads
    only node alias ``n``, so execution can mask the node table and stay in
    graph state without materializing joined match rows.
    """
    alias: str
    kind: Literal["node", "edge"]
    expr: str
    pre_filters: Tuple[ASTCall, ...] = ()


@dataclass(frozen=True)
class CompiledCypherQuery:
    chain: Chain
    seed_rows: bool = False
    procedure_call: Optional[CompiledCypherProcedureCall] = None
    post_processing: Optional[CompiledCypherPostProcessing] = None
    execution_extras: Optional[CompiledCypherExecutionExtras] = None
    graph_bindings: Tuple["CompiledGraphBinding", ...] = ()
    use_ref: Optional[str] = None
    graph_residual_filters: Tuple[CompiledGraphResidualFilter, ...] = ()

    @property
    def result_projection(self) -> Optional["ResultProjectionPlan"]:
        return None if self.post_processing is None else self.post_processing.result_projection

    @property
    def empty_result_row(self) -> Optional[Dict[str, Any]]:  # hygiene-ok: explicit-any -- result row values are of any type
        return None if self.post_processing is None else self.post_processing.empty_result_row

    @property
    def optional_null_fill(self) -> Optional["OptionalNullFillPlan"]:
        return None if self.post_processing is None else self.post_processing.optional_null_fill

    @property
    def optional_projection_row_guard(self) -> Optional["OptionalProjectionRowGuardPlan"]:
        return None if self.post_processing is None else self.post_processing.optional_projection_row_guard

    @property
    def start_nodes_query(self) -> Optional["CompiledCypherQuery"]:
        return None if self.execution_extras is None else self.execution_extras.start_nodes_query

    @property
    def optional_reentry(self) -> bool:
        return False if self.execution_extras is None else self.execution_extras.optional_reentry

    @property
    def reentry_plan(self) -> Optional[ReentryPlan]:
        return None if self.execution_extras is None else self.execution_extras.reentry_plan

    @property
    def logical_plan(self) -> Optional[LogicalPlan]:
        return None if self.execution_extras is None else self.execution_extras.logical_plan

    @property
    def logical_plan_defer_reason(self) -> Optional[str]:
        return None if self.execution_extras is None else self.execution_extras.logical_plan_defer_reason

    @property
    def logical_plan_defer_code(self) -> Optional[str]:
        return None if self.execution_extras is None else self.execution_extras.logical_plan_defer_code


@dataclass(frozen=True)
class CompiledCypherUnionQuery:
    branches: Tuple[CompiledCypherQuery, ...]
    union_kind: Literal["distinct", "all"]


@dataclass(frozen=True)
class CompiledGraphBinding:
    """A named graph binding: GRAPH g = GRAPH { ... } compiled to a chain or procedure call."""
    name: str
    chain: Chain
    procedure_call: Optional[CompiledCypherProcedureCall] = None
    use_ref: Optional[str] = None
    logical_plan: Optional[LogicalPlan] = None
    logical_plan_defer_reason: Optional[str] = None
    graph_residual_filters: Tuple[CompiledGraphResidualFilter, ...] = ()


@dataclass(frozen=True)
class CompiledCypherGraphQuery:
    """A query whose final result is a graph (from standalone GRAPH { })."""
    graph_bindings: Tuple[CompiledGraphBinding, ...]
    chain: Chain
    procedure_call: Optional[CompiledCypherProcedureCall] = None
    use_ref: Optional[str] = None
    logical_plan: Optional[LogicalPlan] = None
    logical_plan_defer_reason: Optional[str] = None
    graph_residual_filters: Tuple[CompiledGraphResidualFilter, ...] = ()


@dataclass(frozen=True)
class OptionalNullFillPlan:
    base_chain: Chain
    null_row: Dict[str, Any]
    alignment_chain: Chain
    alignment_projection: "ResultProjectionPlan"
    alignment_output_name: str


@dataclass(frozen=True)
class OptionalProjectionRowGuardPlan:
    base_chains: Tuple[Chain, ...]


def _normalize_post_processing(
    post_processing: CompiledCypherPostProcessing,
) -> Optional[CompiledCypherPostProcessing]:
    if (
        post_processing.result_projection is None
        and post_processing.empty_result_row is None
        and post_processing.optional_null_fill is None
        and post_processing.optional_projection_row_guard is None
    ):
        return None
    return post_processing


def _normalize_execution_extras(
    execution_extras: CompiledCypherExecutionExtras,
) -> Optional[CompiledCypherExecutionExtras]:
    if (
        execution_extras.connected_optional_match is None
        and execution_extras.connected_match_join is None
        and execution_extras.query_graph is None
        and execution_extras.start_nodes_query is None
        and execution_extras.optional_reentry is False
        and execution_extras.reentry_plan is None
        and execution_extras.scope_stack == ()
        and execution_extras.logical_plan is None
        and execution_extras.logical_plan_defer_reason is None
        and execution_extras.logical_plan_defer_code is None
    ):
        return None
    return execution_extras


def _execution_extras_with(
    compiled_query: CompiledCypherQuery,
    *,
    connected_optional_match: Optional["ConnectedOptionalMatchPlan"] = None,
    connected_match_join: Optional["ConnectedMatchJoinPlan"] = None,
    query_graph: Optional[QueryGraph] = None,
    start_nodes_query: Optional[CompiledCypherQuery] = None,
    optional_reentry: bool = False,
    reentry_plan: Optional[ReentryPlan] = None,
    scope_stack: Tuple[ScopeFrame, ...] = (),
    logical_plan: Optional[LogicalPlan] = None,
    logical_plan_defer_reason: Optional[str] = None,
    logical_plan_defer_code: Optional[str] = None,
) -> Optional[CompiledCypherExecutionExtras]:
    base = compiled_query.execution_extras or CompiledCypherExecutionExtras()
    return _normalize_execution_extras(
        replace(
            base,
            connected_optional_match=connected_optional_match,
            connected_match_join=connected_match_join,
            query_graph=query_graph,
            start_nodes_query=start_nodes_query,
            optional_reentry=optional_reentry,
            reentry_plan=reentry_plan,
            scope_stack=scope_stack,
            logical_plan=logical_plan,
            logical_plan_defer_reason=logical_plan_defer_reason,
            logical_plan_defer_code=logical_plan_defer_code,
        )
    )


@dataclass(frozen=True)
class ResultProjectionColumn:
    output_name: str
    kind: Literal["whole_row", "property", "expr"]
    source_name: Optional[str] = None


@dataclass(frozen=True)
class ResultProjectionPlan:
    alias: str
    table: Literal["nodes", "edges"]
    columns: Tuple[ResultProjectionColumn, ...]
    exclude_columns: Tuple[str, ...] = ()


@dataclass(frozen=True)
class _ProjectionPlan:
    source_alias: str
    table: str
    whole_row_output_names: List[str]
    whole_row_sources: Dict[str, str]
    clause_kind: str
    projection_items: List[Tuple[str, Any]]
    projection_columns: List[ResultProjectionColumn]
    available_columns: Set[str]
    projected_property_outputs: Dict[str, str]
    output_to_source_property: Dict[str, str]
    output_to_expr_source: Dict[str, str]
    all_source_aliases: Optional[Set[str]] = None


@dataclass(frozen=True)
class _AggregateSpec:
    source_text: str
    output_name: str
    func: str
    expr_text: Optional[str]
    distinct: bool
    span_line: int
    span_column: int


@dataclass(frozen=True)
class _PostAggregateExprPlan:
    output_name: str
    expr: ExpressionText
    span_line: int
    span_column: int


@dataclass(frozen=True)
class _StageColumnBinding:
    kind: Literal["property", "expr"]
    source_name: str


@dataclass(frozen=True)
class _StageScope:
    mode: Literal["match_alias", "row_columns"]
    alias_targets: Dict[str, ASTObject]
    active_alias: Optional[str]
    row_columns: Set[str]
    projected_columns: Dict[str, _StageColumnBinding]
    seed_rows: bool
    relationship_count: int
    allowed_match_aliases: Set[str] = field(default_factory=set)
    node_entity_columns: Set[str] = field(default_factory=set)


@dataclass(frozen=True)
class _BoundLoweringContext:
    params: Optional[Mapping[str, Any]]
    visible_aliases: AbstractSet[str]
    nullable_aliases: AbstractSet[str]
    entity_kinds: Mapping[str, Literal["node", "edge", "scalar"]]


@dataclass(frozen=True)
class _OptionalMatchArm:
    """One OPTIONAL MATCH arm: its chain, join keys, and new aliases."""
    chain: Chain
    shared_node_aliases: Tuple[str, ...]
    opt_only_aliases: Tuple[str, ...]


@dataclass(frozen=True)
class ConnectedOptionalMatchPlan:
    """Plan for 1 non-optional MATCH + N OPTIONAL MATCH left-outer-joins.

    Execution: run base_chain, then for each arm run its chain, left-outer-join
    onto the accumulated result, and finally dispatch post_join_chain for
    RETURN / ORDER BY / etc.
    """
    base_chain: Chain
    arms: Tuple[_OptionalMatchArm, ...]
    post_join_chain: Chain


@dataclass(frozen=True)
class ConnectedMatchJoinPlan:
    """Plan for a connected non-linear comma MATCH lowered through joined rows."""

    pattern_chains: Tuple[Chain, ...]
    pattern_shared_node_aliases: Tuple[Tuple[str, ...], ...]
    post_join_chain: Chain
    pattern_attach_prop_aliases: Tuple[Optional[Tuple[str, ...]], ...] = ()
