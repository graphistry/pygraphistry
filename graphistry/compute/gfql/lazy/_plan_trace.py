"""Opt-in diagnostics for GFQL-owned Polars collections."""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
from threading import current_thread
from time import perf_counter
from typing import TYPE_CHECKING, Iterator, List, Literal, Optional, Protocol, Tuple, TypedDict, Union

if TYPE_CHECKING:
    import polars as pl
    from graphistry.compute.gfql.lazy import PolarsCollectEngine


EnginePlanOp = Literal["collect", "collect_all"]
EnginePlanOutputShape = Optional[Union[Tuple[int, int], List[Tuple[int, int]]]]


class EnginePlanEntry(TypedDict):
    op: EnginePlanOp
    elapsed_ms: float
    output_shape: EnginePlanOutputShape
    engine: str
    plan: str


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
    def __init__(self, prefer_gpu: bool) -> None:
        self.entries: List[EnginePlanEntry] = []
        self.prefer_gpu = prefer_gpu
        self.thread = current_thread()
        self.task_id = _task_id()
        self.active = True

    def owns_context(self) -> bool:
        # asyncio tasks and to_thread can inherit the same mutable ContextVar value.
        return self.active and self.thread is current_thread() and self.task_id == _task_id()

    def collect(
        self, lf: pl.LazyFrame, engine: Optional[Union[PolarsCollectEngine, pl.GPUEngine]],
    ) -> pl.DataFrame:
        with self.measure("collect", [lf], engine) as entry:
            result = lf.collect(engine=engine) if engine is not None else lf.collect()
            entry["output_shape"] = result.shape
            return result

    @contextmanager
    def measure(
        self, op: EnginePlanOp, frames: List[pl.LazyFrame],
        engine: Optional[Union[PolarsCollectEngine, pl.GPUEngine]],
    ) -> Iterator[EnginePlanEntry]:
        name = _engine_name(engine)
        plans = (_extract_lazyframe_plan(lf, name, self.prefer_gpu) for lf in frames)
        entry: EnginePlanEntry = {
            "op": op, "engine": name, "plan": "\n---\n".join(filter(None, plans)),
            "elapsed_ms": 0.0, "output_shape": None,
        }
        start = perf_counter()
        try:
            yield entry
        finally:
            entry["elapsed_ms"] = (perf_counter() - start) * 1000.0
            self.entries.append(entry)


_RECORDER: ContextVar[Optional[_Recorder]] = ContextVar("gfql_plan_recorder", default=None)


@contextmanager
def _polars_plan_trace(prefer_gpu: bool = False) -> Iterator[List[EnginePlanEntry]]:
    recorder = _Recorder(prefer_gpu)
    token = _RECORDER.set(recorder)
    try:
        yield recorder.entries
    finally:
        recorder.active = False
        _RECORDER.reset(token)
