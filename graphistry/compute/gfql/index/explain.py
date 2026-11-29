"""gfql_explain — answer "did/would my query use the index?" honestly.

Seeded queries are cheap once indexed, so explain *executes* the query under a
decision trace and reports the real per-hop index-vs-scan path (plus resident
indexes). This makes "it silently scanned" detectable and assertable rather than
a mystery — the top human-factors need from the design review.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional, TypedDict, cast

from graphistry.Engine import EngineAbstractType, resolve_engine
from graphistry.compute.gfql.query_types import GFQLQuery
from .api import index_trace, show_indexes
from .policy import IndexPolicy, validate_index_policy
from .types import IndexDecisionCode, IndexTraceStep

if TYPE_CHECKING:
    from graphistry.compute.ComputeMixin import ComputeMixin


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


def gfql_explain(
    g: ComputeMixin,
    query: GFQLQuery,
    *,
    index_policy: IndexPolicy = "use",
    engine: EngineAbstractType = "auto",
) -> GfqlExplainReport:
    resolved_policy: IndexPolicy = validate_index_policy(index_policy) or "use"
    eng = resolve_engine(engine, g)
    resident = show_indexes(g, engine=engine)
    with index_trace() as steps:
        try:
            g.gfql(query, engine=engine, index_policy=resolved_policy)
            error = None
        except Exception as ex:  # report, don't raise — explain is diagnostic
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
        # A later internal scan can be un-coverable even when an earlier requested
        # hop already explains why its resident index was declined. Keep that useful
        # engine-mismatch diagnosis at the report level.
        mismatches = [s for s in index_steps if s.get("decision_code") == "engine_mismatch"]
        last = mismatches[-1] if mismatches else (index_steps[-1] if index_steps else {})
    if resolved_policy == "off":
        last = {"decision_reason": "policy=off", **last, "decision_code": "policy_off"}
    resident_names = cast(List[str], resident["name"].tolist() if len(resident) else [])
    return {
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
