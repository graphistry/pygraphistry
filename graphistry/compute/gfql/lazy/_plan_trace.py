"""Opt-in diagnostics for GFQL-owned Polars collections."""
from __future__ import annotations

import asyncio
import re
from contextlib import contextmanager
from contextvars import ContextVar
from threading import current_thread
from time import perf_counter
from typing import TYPE_CHECKING, Iterator, List, Literal, Optional, Protocol, Tuple, TypedDict, Union

from typing_extensions import NotRequired

if TYPE_CHECKING:
    import polars as pl
    from graphistry.Engine import Engine
    from graphistry.compute.gfql.lazy import PolarsCollectEngine


EnginePlanOp = Literal["collect", "collect_all"]
EnginePlanOutputShape = Optional[Union[Tuple[int, int], List[Tuple[int, int]]]]


class ScanInfo(TypedDict):
    source: str
    projected_columns: Optional[int]
    total_columns: Optional[int]
    has_selection: bool


class OffEngineCall(TypedDict):
    function: str
    engine: str
    after_collects: int


class LazySummary(TypedDict):
    nodes_lazy: bool
    edges_lazy: bool
    collect_count: int
    engines: List[str]
    off_engine_calls: List[OffEngineCall]


class EnginePlanEntry(TypedDict):
    op: EnginePlanOp
    elapsed_ms: float
    output_shape: EnginePlanOutputShape
    engine: str
    plan: str
    site: NotRequired[str]
    scans: NotRequired[List[ScanInfo]]


def _scan_info(plan: str) -> List[ScanInfo]:
    """Read only scan-local annotations, never a FILTER above the scan or a sibling plan."""
    scans: List[ScanInfo] = []
    current: Optional[ScanInfo] = None
    for line in plan.splitlines():
        text = line.strip()
        source = re.match(r"(Parquet|Csv|Ipc|NDJson) SCAN ", text, re.IGNORECASE)
        if source:
            current = {
                "source": source[1].lower(), "projected_columns": None,
                "total_columns": None, "has_selection": False,
            }
            scans.append(current)
        elif current is not None:
            projection = re.fullmatch(r"PROJECT ([0-9]{1,10}|[*])/([0-9]{1,10}) COLUMNS", text)
            if projection:
                total = int(projection[2])
                current["total_columns"] = total
                current["projected_columns"] = total if projection[1] == "*" else int(projection[1])
            elif text.startswith("SELECTION:"):
                current["has_selection"] = True
            else:
                current = None
    return scans


class _ExplainableLazyFrame(Protocol):
    def explain(self, **kwargs: Union[bool, str]) -> str: ...


def _engine_name(engine: Optional[Union[str, "pl.GPUEngine"]]) -> str:
    if engine is None:
        return "in-memory"
    return engine if isinstance(engine, str) else "gpu"


def _extract_lazyframe_plan(
    lf: Union["pl.LazyFrame", _ExplainableLazyFrame],
    engine_name: str,
    prefer_gpu: bool,
) -> str:
    if prefer_gpu or engine_name == "gpu":
        try:
            res = lf.explain(engine="gpu", optimized=True)
            return res if isinstance(res, str) else str(res)
        except TypeError:
            try:
                res = lf.explain(engine="gpu")
                return res if isinstance(res, str) else str(res)
            except Exception:
                pass
        except Exception:
            pass
    try:
        res = lf.explain(optimized=True)
        return res if isinstance(res, str) else str(res)
    except TypeError:
        try:
            res = lf.explain()
            return res if isinstance(res, str) else str(res)
        except Exception:
            return ""
    except Exception:
        return ""


def _task_id() -> Optional[int]:
    try:
        task = asyncio.current_task()
    except RuntimeError:  # No running event loop in synchronous queries.
        return None
    return id(task) if task is not None else None


class _Recorder:
    def __init__(self, prefer_gpu: bool, summary: Optional[LazySummary]) -> None:
        self.summary = summary
        self.entries: List[EnginePlanEntry] = []
        self.prefer_gpu = prefer_gpu
        self.thread = current_thread()
        self.task_id = _task_id()
        self.active = True

    def owns_context(self) -> bool:
        # asyncio tasks and to_thread can inherit the same mutable ContextVar value.
        return self.active and self.thread is current_thread() and self.task_id == _task_id()

    @contextmanager
    def measure(
        self, op: EnginePlanOp, frames: List[pl.LazyFrame],
        engine: Optional[Union[PolarsCollectEngine, pl.GPUEngine]], site: str,
    ) -> Iterator[EnginePlanEntry]:
        # A bare CPU collect delegates to Polars. Its default depends on version and affinity.
        name = "auto" if engine is None and self.summary is not None else _engine_name(engine)
        plans = (_extract_lazyframe_plan(lf, name, self.prefer_gpu) for lf in frames)
        entry: EnginePlanEntry = {
            "op": op, "engine": name, "plan": "\n---\n".join(filter(None, plans)),
            "elapsed_ms": 0.0, "output_shape": None,
        }
        if self.summary is not None:
            entry["site"] = site
        start = perf_counter()
        try:
            yield entry
        finally:
            entry["elapsed_ms"] = (perf_counter() - start) * 1000.0
            self.entries.append(entry)


_RECORDER: ContextVar[Optional[_Recorder]] = ContextVar("gfql_plan_recorder", default=None)


def _record_off_engine_call(function: str, engine: Engine) -> None:
    recorder = _RECORDER.get()
    if recorder is not None and recorder.summary is not None and recorder.owns_context():
        recorder.summary["off_engine_calls"].append({
            "function": function, "engine": engine.value, "after_collects": len(recorder.entries),
        })


@contextmanager
def _polars_plan_trace(
    prefer_gpu: bool = False, summary: Optional[LazySummary] = None,
) -> Iterator[List[EnginePlanEntry]]:
    recorder = _Recorder(prefer_gpu, summary)
    token = _RECORDER.set(recorder)
    try:
        yield recorder.entries
    finally:
        recorder.active = False
        _RECORDER.reset(token)
    if summary is not None:
        summary["collect_count"] = len(recorder.entries)
        summary["engines"] = list(dict.fromkeys(entry["engine"] for entry in recorder.entries))
        for entry in recorder.entries:
            entry["scans"] = _scan_info(entry["plan"])
