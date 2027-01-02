"""gfql_explain — answer "did/would my query use the index?" honestly.

Seeded queries are cheap once indexed, so explain *executes* the query under a
decision trace and reports the real per-hop index-vs-scan path (plus resident
indexes). This makes "it silently scanned" detectable and assertable rather than
a mystery — the top human-factors need from the design review.
"""
from __future__ import annotations

from contextlib import nullcontext
import time
from typing import (
    TYPE_CHECKING,
    List,
    Optional,
    TypedDict,
    cast,
)

from graphistry.Engine import Engine, EngineAbstractType, POLARS_ENGINES, resolve_engine
from graphistry.compute.gfql.lazy._plan_trace import (
    EnginePlanEntry as EnginePlanEntry,
    LazySummary,
    _polars_plan_trace,
)
from graphistry.compute.gfql.query_types import GFQLQuery
from graphistry.compute.lazy_frames import is_lazy
from .api import index_trace, show_indexes
from .policy import IndexPolicy, validate_index_policy
from .types import IndexDecisionCode, IndexTraceStep

if TYPE_CHECKING:
    from graphistry.compute.ComputeMixin import ComputeMixin


class _GfqlExplainEnginePlans(TypedDict, total=False):
    lazy_summary: LazySummary
    engine_plans: List[EnginePlanEntry]
    total_ms: float
    collect_ms: float


class GfqlExplainReport(_GfqlExplainEnginePlans):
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


def gfql_explain(
    g: ComputeMixin,
    query: GFQLQuery,
    *,
    index_policy: IndexPolicy = "use",
    engine: EngineAbstractType = "auto",
    include_engine_plans: bool = False,
) -> GfqlExplainReport:
    resolved_policy: IndexPolicy = validate_index_policy(index_policy) or "use"
    eng = resolve_engine(engine, g)
    resident = show_indexes(g, engine=engine)
    summary: Optional[LazySummary] = None
    if include_engine_plans and eng == Engine.POLARS:
        summary = {
            "nodes_lazy": is_lazy(g._nodes), "edges_lazy": is_lazy(g._edges),
            "collect_count": 0, "engines": [], "off_engine_calls": [],
        }
    trace = (
        _polars_plan_trace(prefer_gpu=eng == Engine.POLARS_GPU, summary=summary)
        if include_engine_plans and eng in POLARS_ENGINES
        else nullcontext(None)
    )
    with index_trace() as steps, trace as traced:
        start = time.perf_counter() if include_engine_plans else None
        try:
            g.gfql(query, engine=engine, index_policy=resolved_policy)
            error = None
        except Exception as ex:  # report, don't raise — explain is diagnostic
            error = f"{type(ex).__name__}: {ex}"
        total_ms = (time.perf_counter() - start) * 1000.0 if start is not None else None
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
    report: GfqlExplainReport = {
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
    if total_ms is not None:
        engine_plans = traced if traced is not None else []
        report["engine_plans"] = engine_plans
        report["total_ms"] = total_ms
        report["collect_ms"] = sum(entry["elapsed_ms"] for entry in engine_plans)
        if summary is not None:
            report["lazy_summary"] = summary
    return report
