"""Plan without running, or trace one explicit execution of a GFQL query."""
from __future__ import annotations

from typing import TYPE_CHECKING, List, Literal, Optional, Tuple, TypedDict, Union, cast

import pandas as pd

from graphistry.Plottable import Plottable
from graphistry.Engine import EngineAbstractType, resolve_engine
from graphistry.compute.gfql.query_types import GFQLQuery
from .api import index_trace, show_indexes
from .policy import IndexPolicy, validate_index_policy
from .types import IndexDecisionCode, IndexTraceStep

if TYPE_CHECKING:
    from graphistry.compute.ast import ASTObject
    from graphistry.compute.chain import Chain
    from graphistry.compute.ComputeMixin import ComputeMixin
    from .wire import IndexOp


class GfqlExplainReport(TypedDict):
    engine: str
    index_policy: IndexPolicy
    resident_indexes: List[str]
    steps: List[IndexTraceStep]
    used_index: bool
    est_seed_cardinality: Optional[int]
    est_result_rows: Optional[int]
    chosen_direction: Optional[str]
    decision_reason: Optional[str]
    decision_code: Optional[IndexDecisionCode]
    error: Optional[str]


class GfqlPartialStep(TypedDict):
    op: Optional[str]
    decision_code: Optional[IndexDecisionCode]


class GfqlPartialProfile(TypedDict):
    """Best-effort diagnostics on a failed query, without a result or exception object."""
    engine: str
    index_policy: IndexPolicy
    error_type: str
    steps: List[GfqlPartialStep]


class GfqlPlan(TypedDict):
    executed: Literal[False]
    engine: str
    index_policy: IndexPolicy
    operations: List[List[str]]


def _labels(op: Union[ASTObject, Chain, Plottable, IndexOp]) -> List[str]:
    from graphistry.compute.ast import ASTCall, ASTEdge, ASTLet, ASTNode, ASTRef
    from graphistry.compute.chain import Chain

    if isinstance(op, ASTLet):
        return [item for name, value in op.bindings.items() for item in [f"let {name}", *_labels(value)]]
    if isinstance(op, (Chain, ASTRef)):
        prefix = [f"ref {op.ref}"] if isinstance(op, ASTRef) else []
        return prefix + [name for item in op.chain for name in _labels(item)]
    if isinstance(op, ASTNode):
        return ["node"]
    if isinstance(op, ASTEdge):
        return [op.direction]
    if isinstance(op, ASTCall):
        return [op.function]
    return [type(op).__name__]


def _operations(query: GFQLQuery) -> List[List[str]]:
    """Show chain operations without reading graph rows or deciding physical access."""
    from graphistry.compute.ast import ASTLet
    from graphistry.compute.gfql_validate import _coerce_non_string_query
    from graphistry.compute.gfql.cypher.lowering import CompiledCypherUnionQuery, compile_cypher_query
    from graphistry.compute.gfql.cypher.parser import parse_cypher
    from .cypher_ddl import looks_like_index_ddl, parse_index_ddl, split_leading_index_ddl
    from .wire import ShowIndexes, index_op_from_json, is_index_op, is_index_op_json

    if is_index_op(query):
        return [_labels(query)]
    if is_index_op_json(query):
        return [_labels(index_op_from_json(query))]
    if isinstance(query, str):
        prefix: List[List[str]] = []
        if looks_like_index_ddl(query):
            ops, rest = split_leading_index_ddl(query)
            if not ops:
                statement = parse_index_ddl(query)
                if statement is None:
                    raise ValueError("Expected a GFQL index statement")
                return [_labels(statement)]
            if (rest or len(ops) > 1) and any(isinstance(op, ShowIndexes) for op in ops):
                raise ValueError("SHOW GFQL INDEXES cannot be combined with other statements")
            prefix = [_labels(op) for op in ops]
            if not rest:
                return prefix
            query = rest
        compiled = compile_cypher_query(parse_cypher(query))
        branches = compiled.branches if isinstance(compiled, CompiledCypherUnionQuery) else (compiled,)
        for branch in branches:
            for binding in branch.graph_bindings:
                labels = [f"graph {binding.name}"]
                if binding.procedure_call:
                    labels.append(f"call {binding.procedure_call.procedure}")
                prefix.append(labels + _labels(binding.chain))
            calls = [f"call {branch.procedure_call.procedure}"] if branch.procedure_call else []
            prefix.append(calls + _labels(branch.chain))
        return prefix

    native = _coerce_non_string_query(query, where=None)
    native.validate()
    if isinstance(native, ASTLet):
        return [[f"let {name}", *_labels(value)] for name, value in native.bindings.items()]
    return [_labels(native)]


def gfql_explain(
    g: ComputeMixin,
    query: GFQLQuery,
    *,
    index_policy: IndexPolicy = "use",
    engine: EngineAbstractType = "auto",
    analyze: bool = False,
) -> Union[GfqlPlan, GfqlExplainReport]:
    if not isinstance(analyze, bool):
        raise TypeError("analyze must be a bool")
    if analyze:
        return _run(g, query, index_policy, engine, capture_error=True)[1]
    return GfqlPlan(
        executed=False,
        engine=resolve_engine(engine, g).value,
        index_policy=validate_index_policy(index_policy) or "use",
        operations=_operations(query),
    )


def gfql_profile(
    g: ComputeMixin, query: GFQLQuery, *, index_policy: IndexPolicy = "use",
    engine: EngineAbstractType = "auto",
) -> Tuple[Union[Plottable, pd.DataFrame], GfqlExplainReport]:
    result, report = _run(g, query, index_policy, engine, capture_error=False)
    if result is None:
        raise RuntimeError("GFQL returned no result while profiling")
    report["steps"] = _profile_steps(report["steps"])
    return result, report


def _profile_steps(steps: List[IndexTraceStep]) -> List[IndexTraceStep]:
    # Legacy analysis calls every served optimization an index, even without index access.
    events: List[IndexTraceStep] = []
    for step in steps:
        if step.get("op") == "fast_path":
            step = step.copy()
            step.pop("path", None)
            step.pop("decision_code", None)
        events.append(step)
    return events


def _run(
    g: ComputeMixin, query: GFQLQuery, index_policy: IndexPolicy,
    engine: EngineAbstractType, *, capture_error: bool,
) -> Tuple[Optional[Union[Plottable, pd.DataFrame]], GfqlExplainReport]:
    resolved_policy: IndexPolicy = validate_index_policy(index_policy) or "use"
    eng = resolve_engine(engine, g)
    resident = show_indexes(g, engine=engine)
    with index_trace() as steps:
        try:
            result = g.gfql(query, engine=engine, index_policy=resolved_policy)
            error = None
        except Exception as ex:
            if not capture_error:
                try:
                    partial = GfqlPartialProfile(
                        engine=eng.value, index_policy=resolved_policy,
                        error_type=type(ex).__name__,
                        steps=[GfqlPartialStep(op=s.get("op"), decision_code=s.get("decision_code"))
                               for s in _profile_steps(steps)],
                    )
                    ex.gfql_partial_profile = partial  # type: ignore[attr-defined]
                except Exception:
                    # A second allocation failure or a read-only exception must not mask the cause.
                    pass
                raise
            result = None
            error = f"{type(ex).__name__}: {ex}"
    index_steps = [s for s in steps if s.get("op") != "fast_path"]  # a served fast path is not an index
    used_index = any(s.get("path") == "index" for s in index_steps)
    # Surface the planner's cost signal at the top level (LP1): prefer the step that
    # actually took the index, else the last decision. `est_seed_cardinality` = number
    # of seeds; `est_result_rows` = estimated fanout (Σ seed degree, free from CSR).
    selected = [s for s in index_steps if s.get("path") == "index"]
    if selected:
        last = selected[-1]
    else:
        mismatches = [s for s in index_steps if s.get("decision_code") == "engine_mismatch"]
        last = mismatches[-1] if mismatches else (index_steps[-1] if index_steps else {})
    if resolved_policy == "off":
        last = {"decision_reason": "policy=off", **last, "decision_code": "policy_off"}
    resident_names = cast(List[str], resident["name"].tolist() if len(resident) else [])
    return result, {
        "engine": eng.value,
        "index_policy": resolved_policy,
        "resident_indexes": resident_names,
        "steps": list(steps),
        "used_index": used_index,
        "est_seed_cardinality": cast(Optional[int], last.get("frontier_n")),
        "est_result_rows": cast(Optional[int], last.get("est_result_rows")),
        "chosen_direction": cast(Optional[str], last.get("direction")),
        "decision_reason": cast(Optional[str], last.get("decision_reason")),
        "decision_code": last.get("decision_code"),
        "error": error,
    }
