"""gfql_explain — answer "did/would my query use the index?" honestly.

Seeded queries are cheap once indexed, so explain *executes* the query under a
decision trace and reports the real per-hop index-vs-scan path (plus resident
indexes). This makes "it silently scanned" detectable and assertable rather than
a mystery — the top human-factors need from the design review.
"""
from __future__ import annotations

from contextlib import contextmanager
import importlib
import threading
import time
from typing import (
    TYPE_CHECKING,
    Callable,
    Iterable,
    Iterator,
    List,
    Literal,
    Mapping,
    Optional,
    Protocol,
    Tuple,
    TypedDict,
    TypeVar,
    Union,
    cast,
    runtime_checkable,
)

from graphistry.Engine import Engine, EngineAbstractType, POLARS_ENGINES, resolve_engine
from graphistry.compute.gfql.query_types import GFQLQuery
from .api import index_trace, show_indexes
from .policy import IndexPolicy, validate_index_policy
from .types import IndexDecisionCode, IndexTraceStep

if TYPE_CHECKING:
    from graphistry.compute.ComputeMixin import ComputeMixin


EnginePlanOp = Literal["collect", "collect_all"]
EnginePlanOutputShape = Optional[Union[Tuple[int, int], List[Tuple[int, int]]]]


class EnginePlanEntry(TypedDict):
    op: EnginePlanOp
    elapsed_ms: float
    output_shape: EnginePlanOutputShape
    engine: str
    plan: str


class _GfqlExplainEnginePlans(TypedDict, total=False):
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


@runtime_checkable
class _HasShape(Protocol):
    @property
    def shape(self) -> Tuple[int, int]: ...


@runtime_checkable
class _ExplainableLazyFrame(Protocol):
    def explain(self, **kwargs: Union[bool, str]) -> str: ...


_TArg = TypeVar("_TArg")
_CollectResult = Union[_HasShape, List[_HasShape], _ExplainableLazyFrame, None]


class _PolarsLazyFrameCls(Protocol):
    collect: Callable[..., _CollectResult]


@runtime_checkable
class _PolarsModule(Protocol):
    LazyFrame: _PolarsLazyFrameCls
    collect_all: Callable[..., _CollectResult]


class _PolarsTraceLocal(threading.local):
    def __init__(self) -> None:
        super().__init__()
        self.stack: List[Tuple[List[EnginePlanEntry], bool]] = []
        self.in_collect_all: int = 0


_POLARS_TRACE_LOCK = threading.Lock()
_POLARS_TRACE_REFCOUNT = 0
_ORIG_LF_COLLECT: Optional[Callable[..., _CollectResult]] = None
_ORIG_COLLECT_ALL: Optional[Callable[..., _CollectResult]] = None
_POLARS_TRACE_LOCAL = _PolarsTraceLocal()


def _is_polars_gpu_engine(value: _TArg) -> bool:
    try:
        from polars import GPUEngine

        return isinstance(value, GPUEngine)
    except Exception:
        return False


def _resolve_collect_engine(kwargs: Mapping[str, _TArg]) -> str:
    eng_arg = kwargs.get("engine")
    if eng_arg is not None:
        if isinstance(eng_arg, str):
            return eng_arg
        if _is_polars_gpu_engine(eng_arg):
            return "gpu"
        return str(eng_arg)
    if kwargs.get("streaming") is True:
        return "streaming"
    return "in-memory"


def _extract_lazyframe_plan(
    lf: _ExplainableLazyFrame,
    engine_name: str,
    prefer_gpu: bool,
) -> str:
    if not isinstance(lf, _ExplainableLazyFrame):
        return ""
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


def _extract_df_shape(result: _CollectResult) -> Optional[Tuple[int, int]]:
    if isinstance(result, _HasShape):
        shape = result.shape
        if (
            isinstance(shape, tuple)
            and len(shape) == 2
            and isinstance(shape[0], int)
            and isinstance(shape[1], int)
        ):
            return (shape[0], shape[1])
    return None


def _traced_lf_collect(
    self_lf: _ExplainableLazyFrame,
    *args: _TArg,
    **kwargs: _TArg,
) -> _CollectResult:
    orig = _ORIG_LF_COLLECT
    assert orig is not None
    stack = _POLARS_TRACE_LOCAL.stack
    if not stack or _POLARS_TRACE_LOCAL.in_collect_all > 0:
        return orig(self_lf, *args, **kwargs)
    entries, prefer_gpu = stack[-1]
    engine_name = _resolve_collect_engine(kwargs)
    plan = _extract_lazyframe_plan(self_lf, engine_name, prefer_gpu)
    t0 = time.perf_counter()
    output_shape: EnginePlanOutputShape = None
    try:
        result = orig(self_lf, *args, **kwargs)
        output_shape = _extract_df_shape(result)
        return result
    finally:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        entries.append({
            "op": "collect",
            "elapsed_ms": elapsed_ms,
            "output_shape": output_shape,
            "engine": engine_name,
            "plan": plan,
        })


def _traced_collect_all(
    lazy_frames: Iterable[_ExplainableLazyFrame],
    *args: _TArg,
    **kwargs: _TArg,
) -> _CollectResult:
    orig = _ORIG_COLLECT_ALL
    assert orig is not None
    stack = _POLARS_TRACE_LOCAL.stack
    if not stack:
        return orig(lazy_frames, *args, **kwargs)
    entries, prefer_gpu = stack[-1]
    frames = list(lazy_frames)
    engine_name = _resolve_collect_engine(kwargs)
    plans = [
        p
        for p in (_extract_lazyframe_plan(lf, engine_name, prefer_gpu) for lf in frames)
        if p
    ]
    combined_plan = "\n---\n".join(plans)
    prev_depth = _POLARS_TRACE_LOCAL.in_collect_all
    _POLARS_TRACE_LOCAL.in_collect_all = prev_depth + 1
    t0 = time.perf_counter()
    output_shape: EnginePlanOutputShape = None
    try:
        result = orig(frames, *args, **kwargs)
        if isinstance(result, list):
            shapes: List[Tuple[int, int]] = []
            for item in result:
                item_shape = _extract_df_shape(item)
                if item_shape is not None:
                    shapes.append(item_shape)
            output_shape = shapes
        return result
    finally:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _POLARS_TRACE_LOCAL.in_collect_all = prev_depth
        entries.append({
            "op": "collect_all",
            "elapsed_ms": elapsed_ms,
            "output_shape": output_shape,
            "engine": engine_name,
            "plan": combined_plan,
        })


def _load_polars_module() -> Optional[_PolarsModule]:
    try:
        mod = importlib.import_module("polars")
    except ImportError:
        return None
    return mod if isinstance(mod, _PolarsModule) else None


@contextmanager
def _polars_plan_trace(prefer_gpu: bool = False) -> Iterator[List[EnginePlanEntry]]:
    """Trace Polars LazyFrame.collect and pl.collect_all calls on this thread."""
    global _POLARS_TRACE_REFCOUNT, _ORIG_LF_COLLECT, _ORIG_COLLECT_ALL
    entries: List[EnginePlanEntry] = []
    pl = _load_polars_module()
    if pl is None:
        yield entries
        return

    stack = _POLARS_TRACE_LOCAL.stack
    stack.append((entries, prefer_gpu))
    with _POLARS_TRACE_LOCK:
        if _POLARS_TRACE_REFCOUNT == 0:
            _ORIG_LF_COLLECT = pl.LazyFrame.collect
            _ORIG_COLLECT_ALL = pl.collect_all
            pl.LazyFrame.collect = _traced_lf_collect
            pl.collect_all = _traced_collect_all
        _POLARS_TRACE_REFCOUNT += 1
    try:
        yield entries
    finally:
        stack.pop()
        with _POLARS_TRACE_LOCK:
            _POLARS_TRACE_REFCOUNT -= 1
            if _POLARS_TRACE_REFCOUNT == 0:
                if _ORIG_LF_COLLECT is not None:
                    pl.LazyFrame.collect = _ORIG_LF_COLLECT
                if _ORIG_COLLECT_ALL is not None:
                    pl.collect_all = _ORIG_COLLECT_ALL
                _ORIG_LF_COLLECT = None
                _ORIG_COLLECT_ALL = None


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
    engine_plans: Optional[List[EnginePlanEntry]] = None
    total_ms: Optional[float] = None
    if include_engine_plans:
        if eng in POLARS_ENGINES:
            with index_trace() as steps, _polars_plan_trace(
                prefer_gpu=(eng == Engine.POLARS_GPU)
            ) as traced_plans:
                t0 = time.perf_counter()
                try:
                    g.gfql(query, engine=engine, index_policy=resolved_policy)
                    error = None
                except Exception as ex:  # report, don't raise — explain is diagnostic
                    error = f"{type(ex).__name__}: {ex}"
                total_ms = (time.perf_counter() - t0) * 1000.0
            engine_plans = traced_plans
        else:
            with index_trace() as steps:
                t0 = time.perf_counter()
                try:
                    g.gfql(query, engine=engine, index_policy=resolved_policy)
                    error = None
                except Exception as ex:  # report, don't raise — explain is diagnostic
                    error = f"{type(ex).__name__}: {ex}"
                total_ms = (time.perf_counter() - t0) * 1000.0
            engine_plans = []
    else:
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
    if engine_plans is not None and total_ms is not None:
        report["engine_plans"] = engine_plans
        report["total_ms"] = total_ms
        report["collect_ms"] = sum(entry["elapsed_ms"] for entry in engine_plans)
    return report
