"""Index coverage and unused-adjacency diagnostics for single-hop scan lanes."""
from __future__ import annotations

from typing import Optional, Sequence

from graphistry.Engine import Engine
from graphistry.Plottable import Plottable

from . import api as _index_api
from .registry import EDGE_IN_ADJ, EDGE_OUT_ADJ
from .types import AdjacencyIndexKind, HopDirection, IndexTraceStep


def resident_index_may_serve_hop(g: Plottable, direction: HopDirection, engine: Engine) -> bool:
    """Whether a resident index could serve one hop in ``direction``: both adjacencies it needs, or any filter index."""
    registry = _index_api.get_registry(g)
    src, dst = g._source, g._destination
    if registry.is_empty() or g._edges is None or src is None or dst is None:
        return False
    if registry.node_props or registry.edge_props or registry.node_type_segments:
        return True
    kinds: Sequence[AdjacencyIndexKind]
    if direction == "forward":
        kinds = (EDGE_OUT_ADJ,)
    elif direction == "reverse":
        kinds = (EDGE_IN_ADJ,)
    else:
        kinds = (EDGE_OUT_ADJ, EDGE_IN_ADJ)
    return all(registry.get_valid(kind, g._edges, (src, dst), engine) is not None for kind in kinds)


def index_may_serve_hop(g: Plottable, direction: HopDirection, engine: Engine) -> bool:
    """Whether ``g``'s index policy and resident indexes allow an index to serve one hop in ``direction``."""
    policy = _index_api.get_index_policy(g)
    if policy == "force":
        return True
    if policy == "auto":
        return not _index_api.get_registry(g).is_empty()
    if policy == "use":
        return resident_index_may_serve_hop(g, direction, engine)
    return False


def record_unused_adjacency(
    g: Plottable,
    direction: HopDirection,
    engine: Engine,
    *,
    hops: int = 1,
    min_step_index: Optional[int] = None,
) -> None:
    """Explain a scan taken although an adjacency index is resident (wrong engine, stale, or one side only)."""
    steps = _index_api._get_trace_steps()
    if steps is None or _index_api.get_index_policy(g) == "off":
        return
    if min_step_index is not None and any(
        step.get("op") == "hop"
        and step.get("direction") == direction
        and step.get("engine") == engine.value
        for step in steps[min_step_index:]
    ):
        return
    registry = _index_api.get_registry(g)
    if not (registry.has(EDGE_OUT_ADJ) or registry.has(EDGE_IN_ADJ)):
        return
    raw_mismatch = _index_api._engine_mismatch_reason(registry, direction, engine)
    mismatch = raw_mismatch.strip() if isinstance(raw_mismatch, str) else ""
    step: IndexTraceStep = {
        "op": "hop",
        "direction": direction,
        "hops": hops,
        "engine": engine.value,
        "path": "scan",
        "decision_reason": mismatch if mismatch else "query not index-coverable",
        "decision_code": "engine_mismatch" if mismatch else "not_index_coverable",
    }
    _index_api._record(step)
