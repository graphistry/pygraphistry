"""Lazy / deferred GFQL execution framework.

Lazy engines build a deferred plan and execute it once on a chosen **execution target**
(CPU / GPU now; remote backends later). This package is the shared framework — the target
abstraction + collect-once helpers — that each lazy backend (``lazy/engine/polars``, future
``lazy/engine/duckdb``) plugs into. Per-backend *lowering* lives under
``lazy/engine/<backend>/`` and is NOT shared (polars builds ``pl.LazyFrame``, DuckDB would
build relations).

Design (from the GPU benchmark + architecture review): ``engine='polars'`` and
``engine='polars-gpu'`` are ONE lazy polars engine with two ``.collect()`` targets, not two
engines. The win requires ONE plan collected ONCE (transfer-once, fused) — per-op eager
collect loses on GPU (repeated H2D) — so backends accumulate a plan and call
:func:`collect` / :func:`collect_all` at the materialization boundary, on the active target.
"""
from __future__ import annotations

import contextvars
import logging
import re
import threading
from dataclasses import dataclass
from enum import Enum
from types import TracebackType
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Dict, FrozenSet, List, Optional, Set, Tuple, Type, Union
from typing_extensions import Literal

from graphistry.compute.gfql.lazy._plan_trace import _RECORDER
from graphistry.compute.gfql.polars_compat import named_collect_engines_supported_here
from graphistry.compute.gfql.cache_registry import (
    register_exempt as _register_exempt,
    register_process_singleton as _register_process_singleton,
)

if TYPE_CHECKING:
    import polars as pl


class ExecutionTarget(Enum):
    CPU = "cpu"
    GPU = "gpu"  # polars GPU backend (cudf_polars)


class CollectProfile(Enum):
    RESIDENT = "resident"
    OUT_OF_CORE = "out-of-core"


_TARGET: "contextvars.ContextVar[ExecutionTarget]" = contextvars.ContextVar(
    "gfql_lazy_target", default=ExecutionTarget.CPU
)


def active_target() -> ExecutionTarget:
    return _TARGET.get()


_COLLECT_PROFILE: "contextvars.ContextVar[CollectProfile]" = contextvars.ContextVar(
    "gfql_collect_profile", default=CollectProfile.RESIDENT
)


def collect_profile() -> CollectProfile:
    return _COLLECT_PROFILE.get()


class collect_profile_mode:
    """Context manager selecting a collect profile for an enclosed GFQL query."""

    def __init__(self, profile: CollectProfile) -> None:
        self._profile = profile
        self._token: Optional[contextvars.Token] = None

    def __enter__(self) -> "collect_profile_mode":
        self._token = _COLLECT_PROFILE.set(self._profile)
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_value: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> None:
        if self._token is not None:
            _COLLECT_PROFILE.reset(self._token)


class target_mode:
    """Context manager selecting the execution target for an enclosed lazy run."""

    def __init__(self, target: ExecutionTarget) -> None:
        self._target = target
        self._token: Optional[contextvars.Token] = None

    def __enter__(self) -> "target_mode":
        self._token = _TARGET.set(self._target)
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._token is not None:
            _TARGET.reset(self._token)


import os as _os

# --- polars execution config -----------------------------------------------------
# Two knobs, each resolved LIVE at call time (not frozen at import), in order:
# (1) Python override (set_*, None = unset) > (2) env var > (3) default.
# NOTE: overrides are PROCESS-GLOBAL module state (unlike _TARGET, a ContextVar that
# target_mode sets transiently) — a startup-time global default, not per-request/thread;
# a concurrent set_cpu_streaming() affects all in-flight GFQL queries in the process.
_cpu_streaming_override: Optional[bool] = None
_gpu_executor_override: "Optional[GpuExecutor]" = None
_row_finish_streaming_min_edge_rows_override: Dict[RowFinishShape, int] = {}
_register_exempt(
    "_row_finish_streaming_min_edge_rows_override",
    "A user setting, not a memo: clearing caches must not undo it.",
)

#: Valid cudf-polars GPU collect executors (public; see :func:`set_gpu_executor`).
GPU_EXECUTORS = ("in-memory", "streaming")
GpuExecutor = Literal["in-memory", "streaming"]
CpuCollectEngine = Literal["in-memory", "streaming"]
PolarsCollectEngine = Literal["auto", "in-memory", "streaming", "gpu"]
RowFinishShape = Literal[
    "projection",
    "group-count",
    "group-count-distinct",
    "keyless",
    "other",
]
RowFinishThreadBand = Literal["low", "high"]


class CpuCollectSite(Enum):
    """Kinds of CPU collect sites; kinds absent from the policy use Polars' default."""

    DEFAULT = "default"
    CHAIN = "chain"
    VARIABLE_LENGTH = "variable-length"
    ROW_FINISH = "row-finish"


@dataclass(frozen=True)
class CpuCollectSitePolicy:
    profile: CollectProfile
    site: CpuCollectSite
    min_version: Tuple[int, int]
    max_version: Optional[Tuple[int, int]]
    engine: CpuCollectEngine
    verified_versions: Tuple[str, ...]
    issue_ref: str


# guard-ok: comment-block -- per-site measurements and version provenance are policy inputs.
# Measured at 1.44.2 (1.x: no material engine effect) and 2.0.0 (2.0.0: selected sites win); 1.29.0 lane-tested only.
# CHAIN covers q5-q7, q9-20k, q10; VARIABLE_LENGTH covers the measured variable-length cases;
# ROW_FINISH covers measured one-hop cases and varlen 1m. Degrees, hop, and Cartesian stay default.
# These are workarounds for measured 2.0.0 behavior; remeasure each new Polars minor and add an
# upper bound only after evidence says a later release no longer benefits.
CPU_COLLECT_SITE_POLICIES: Tuple[CpuCollectSitePolicy, ...] = (
    CpuCollectSitePolicy(
        CollectProfile.RESIDENT, CpuCollectSite.CHAIN, (2, 0), None, "in-memory", ("2.0.0",), "#2472",
    ),
    CpuCollectSitePolicy(
        CollectProfile.RESIDENT, CpuCollectSite.VARIABLE_LENGTH, (2, 0), None, "in-memory", ("2.0.0",), "#2472",
    ),
    CpuCollectSitePolicy(
        CollectProfile.RESIDENT, CpuCollectSite.ROW_FINISH, (2, 0), None, "in-memory", ("2.0.0",), "#2472",
    ),
)

_ROW_FINISH_SHAPE_PROJECTION: RowFinishShape = "projection"
_ROW_FINISH_SHAPE_GROUP_COUNT: RowFinishShape = "group-count"
_ROW_FINISH_SHAPE_GROUP_COUNT_DISTINCT: RowFinishShape = "group-count-distinct"
_ROW_FINISH_SHAPE_KEYLESS: RowFinishShape = "keyless"
_ROW_FINISH_SHAPE_OTHER: RowFinishShape = "other"
_ROW_FINISH_STREAMING_SHAPES: FrozenSet[RowFinishShape] = frozenset({_ROW_FINISH_SHAPE_GROUP_COUNT})
_ROW_FINISH_THREAD_BAND_HIGH_MIN: int = 24
# Smallest resident edge table at which a streaming finish pays, per thread band and result shape.
CPU_ROW_FINISH_STREAMING_MIN_EDGE_ROWS: Dict[Tuple[RowFinishThreadBand, RowFinishShape], int] = {
    ("low", _ROW_FINISH_SHAPE_GROUP_COUNT): 3_000_000,
    ("high", _ROW_FINISH_SHAPE_GROUP_COUNT): 1_000_000,
}


def _polars_thread_pool_size() -> int:
    """Polars' CPU thread-pool size for the ROW_FINISH thread band (read once per decision)."""
    import polars as pl
    return int(pl.thread_pool_size())


def cpu_row_finish_thread_band(threads: int) -> RowFinishThreadBand:
    """Thread band for the ROW_FINISH threshold table: 24 or more threads is the high band."""
    return "high" if threads >= _ROW_FINISH_THREAD_BAND_HIGH_MIN else "low"


def cpu_row_finish_streaming_min_edge_rows(
    shape: RowFinishShape, threads: Optional[int] = None
) -> int:
    """Resident edge-row threshold for one ROW_FINISH streaming shape and thread band."""
    if shape not in _ROW_FINISH_STREAMING_SHAPES:
        raise ValueError(
            "row-finish streaming edge-row threshold is defined only for streaming shapes "
            f"{sorted(_ROW_FINISH_STREAMING_SHAPES)}, got {shape!r}"
        )
    override = _row_finish_streaming_min_edge_rows_override.get(shape)
    if override is not None:
        return override
    band = cpu_row_finish_thread_band(_polars_thread_pool_size() if threads is None else threads)
    return CPU_ROW_FINISH_STREAMING_MIN_EDGE_ROWS[(band, shape)]


def set_cpu_row_finish_streaming_min_edge_rows(
    shape: RowFinishShape, value: Optional[int]
) -> None:
    """Override one streaming shape's ROW_FINISH edge-row threshold; ``None`` restores the table."""
    if shape not in _ROW_FINISH_STREAMING_SHAPES:
        raise ValueError(
            "row-finish streaming edge-row threshold is defined only for streaming shapes "
            f"{sorted(_ROW_FINISH_STREAMING_SHAPES)}, got {shape!r}"
        )
    if value is None:
        _row_finish_streaming_min_edge_rows_override.pop(shape, None)
        return
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("row-finish streaming edge-row threshold must be a non-negative int or None")
    _row_finish_streaming_min_edge_rows_override[shape] = value


def cpu_streaming() -> bool:
    """Does the CPU polars collect use the STREAMING executor? (default off)

    Streaming is faster + more stable on big traversal joins, parity-identical; the
    end-to-end chain dilutes the gain, since forward/backward/combine overhead is
    unaffected. Opt-in because small/interactive sizes REGRESS from streaming overhead.
    Resolution: :func:`set_cpu_streaming` override > ``$GFQL_POLARS_CPU_STREAMING`` (``"1"``) > ``False``.
    """
    if _cpu_streaming_override is not None:
        return _cpu_streaming_override
    return _os.environ.get("GFQL_POLARS_CPU_STREAMING", "0") == "1"


def set_cpu_streaming(value: Optional[bool]) -> None:
    """Enable/disable the CPU streaming-collect from Python. ``None`` resets to env/default."""
    global _cpu_streaming_override
    _cpu_streaming_override = None if value is None else bool(value)


@lru_cache(maxsize=1)
def _polars_major_minor() -> Optional[Tuple[int, int]]:
    import polars as pl
    match = re.match(r"^(\d+)\.(\d+)", pl.__version__)
    return (int(match.group(1)), int(match.group(2))) if match is not None else None


_register_process_singleton(
    _polars_major_minor,
    "Installed Polars version is fixed for the process; resolving it once is correct.",
)


def _policy_engine(
    site: CpuCollectSite, profile: CollectProfile = CollectProfile.RESIDENT,
) -> Optional[CpuCollectEngine]:
    version = _polars_major_minor()
    if version is None:
        return None
    for policy in CPU_COLLECT_SITE_POLICIES:
        if policy.profile != profile or policy.site != site or version < policy.min_version:
            continue
        if policy.max_version is None or version < policy.max_version:
            return policy.engine
    return None


def _cpu_collect_engine(
    site: CpuCollectSite = CpuCollectSite.DEFAULT,
    engine: Optional[PolarsCollectEngine] = None,
) -> Optional[PolarsCollectEngine]:
    return _cpu_collect_engine_impl(site, engine)


def _row_finish_streams(
    site: CpuCollectSite,
    profile: CollectProfile,
    known_rows: Optional[int],
    shape_key: Optional[RowFinishShape],
) -> bool:
    """Whether ROW_FINISH selects streaming for the shape, thread band and resident row count."""
    if site is not CpuCollectSite.ROW_FINISH or profile is not CollectProfile.RESIDENT:
        return False
    version = _polars_major_minor()
    if version is None or version < (2, 2):
        return False
    if known_rows is None or shape_key not in _ROW_FINISH_STREAMING_SHAPES:
        return False
    return known_rows >= cpu_row_finish_streaming_min_edge_rows(shape_key)


def _cpu_collect_engine_impl(
    site: CpuCollectSite = CpuCollectSite.DEFAULT,
    engine: Optional[PolarsCollectEngine] = None,
    *,
    known_rows: Optional[int] = None,
    shape_key: Optional[RowFinishShape] = None,
) -> Optional[PolarsCollectEngine]:
    """Resolve explicit engine, overrides, site policy, and the ROW_FINISH size/shape rule."""
    if engine is not None:
        return engine
    profile = collect_profile()
    if profile == CollectProfile.OUT_OF_CORE:
        return _policy_engine(site, profile) or "streaming"
    if cpu_streaming():
        return "streaming"
    if _row_finish_streams(site, profile, known_rows, shape_key):
        return "streaming"
    return _policy_engine(site, profile)


_collect_logger = logging.getLogger(__name__)
_collect_log_lock = threading.Lock()
_logged_collect_choices: Set[Tuple[CollectProfile, CpuCollectSite, str]] = set()
_register_exempt(
    "_logged_collect_choices",
    "Debug log deduplication must persist across cache clears to remain once per process.",
)


def _log_collect_choice(
    site: CpuCollectSite,
    engine: Optional[Union[PolarsCollectEngine, "pl.GPUEngine"]],
    profile: Optional[CollectProfile] = None,
) -> None:
    version = _polars_major_minor()
    version_label = "%d.%d" % version if version is not None else "unknown"
    engine_label = "polars-default" if engine is None else (engine if isinstance(engine, str) else "gpu")
    resolved_profile = collect_profile() if profile is None else profile
    choice = (resolved_profile, site, engine_label)
    with _collect_log_lock:
        if choice in _logged_collect_choices:
            return
        _logged_collect_choices.add(choice)
        _collect_logger.debug(
            "GFQL Polars collect profile=%s site=%s version=%s engine=%s",
            resolved_profile.value, site.value, version_label, engine_label,
        )


def _collect_engine(
    target: ExecutionTarget,
    site: CpuCollectSite,
    engine: Optional[PolarsCollectEngine],
    *,
    known_rows: Optional[int] = None,
    shape_key: Optional[RowFinishShape] = None,
) -> Optional[Union[PolarsCollectEngine, "pl.GPUEngine"]]:
    """Resolve explicit engine, GPU target, CPU streaming override, site policy, then default.

    CPU streaming and site policies affect CPU-target collects only; GPU keeps its existing
    executor and fallback behavior.
    """
    resolved: Optional[Union[PolarsCollectEngine, "pl.GPUEngine"]]
    if target == ExecutionTarget.CPU:
        if known_rows is None or shape_key is None:
            resolved = _cpu_collect_engine(site, engine)
        else:
            resolved = _cpu_collect_engine_impl(
                site, engine, known_rows=known_rows, shape_key=shape_key
            )
    elif engine is not None:
        resolved = engine
    else:
        resolved = _engine_for(target)
    _log_collect_choice(site, resolved)
    return resolved


def gpu_executor() -> GpuExecutor:
    """cudf-polars GPU collect executor: ``'in-memory'`` (default) or ``'streaming'``.

    'in-memory' is fast + stable for results fitting device memory (the GFQL regime — see
    :func:`_engine_for`); 'streaming' is the opt-in escape hatch for larger-than-device results
    (in-memory would OOM), slower/less stable on small work. ONLY these two values are accepted
    (``GPU_EXECUTORS``); a size-aware 'auto' is a possible future addition but NOT selectable
    today (``set_gpu_executor('auto')`` raises).
    Resolution: :func:`set_gpu_executor` override > ``$GFQL_POLARS_GPU_EXECUTOR`` > ``'in-memory'``
    (an invalid env value also resolves to 'in-memory').
    """
    if _gpu_executor_override is not None:
        return _gpu_executor_override
    raw = _os.environ.get("GFQL_POLARS_GPU_EXECUTOR", "in-memory").strip().lower()
    return "streaming" if raw == "streaming" else "in-memory"


def set_gpu_executor(value: Optional[str]) -> None:
    """Select the GPU collect executor from Python (``'in-memory'`` | ``'streaming'``).

    ``None`` resets to env/default; an invalid value raises ``ValueError`` (the Python
    setter is strict, unlike the env path which falls back to 'in-memory')."""
    global _gpu_executor_override
    if value is None:
        _gpu_executor_override = None
        return
    v = value.strip().lower()
    if v not in GPU_EXECUTORS:
        raise ValueError(f"gpu_executor must be one of {GPU_EXECUTORS}, got {value!r}")
    _gpu_executor_override = "streaming" if v == "streaming" else "in-memory"


# --- off-engine call() modality policy -------------------------------------------
# A GFQL call() may run a Plottable-method ANALYTIC (umap/hypergraph/compute_cugraph/
# compute_igraph/layout_*/collapse/...) with NO native polars impl, ever — it runs eagerly on
# pandas/cuDF. Under engine='polars'|'polars-gpu' this knob decides:
#   'auto' (default): BRIDGE — run off-engine on pandas (polars) / cuDF (polars-gpu), coerce
#          back to polars losslessly (Arrow), warn once per (process, function).
#   'strict': DECLINE with NotImplementedError — benchmark integrity (no hidden modality
#          switch) or a hard memory ceiling.
# DELIBERATELY distinct from CHAIN traversal/filter/row ops, which stay parity-or-NIE (a bridge
# there would hide a missing impl + cheat a benchmark). Mirrors the
# GRAPHISTRY_CUDF_SAME_PATH_MODE auto/strict precedent.
_call_mode_override: "Optional[CallMode]" = None

#: Valid off-engine call() modality modes (public; see :func:`set_call_mode`).
CALL_MODES = ("auto", "strict")
CallMode = Literal["auto", "strict"]


def call_mode() -> CallMode:
    """Off-engine ``call()`` analytic policy under a polars engine: ``'auto'`` | ``'strict'``.

    ``'auto'`` (default) bridges an analytic with no native polars impl (umap / hypergraph /
    compute_cugraph / ...) to pandas/cuDF, runs it, and coerces the result back to polars
    losslessly (warn once per function). ``'strict'`` declines with ``NotImplementedError``
    (no hidden modality switch — for benchmarking / a hard memory ceiling).
    Resolution: :func:`set_call_mode` override > ``$GFQL_POLARS_CALL_MODE`` > ``'auto'``
    (an invalid env value also resolves to 'auto').
    """
    if _call_mode_override is not None:
        return _call_mode_override
    raw = _os.environ.get("GFQL_POLARS_CALL_MODE", "auto").strip().lower()
    return "strict" if raw == "strict" else "auto"


def set_call_mode(value: Optional[str]) -> None:
    """Select the off-engine call() policy from Python (``'auto'`` | ``'strict'``).

    ``None`` resets to env/default; an invalid value raises ``ValueError`` (the Python
    setter is strict, unlike the env path which falls back to 'auto')."""
    global _call_mode_override
    if value is None:
        _call_mode_override = None
        return
    v = value.strip().lower()
    if v not in CALL_MODES:
        raise ValueError(f"call_mode must be one of {CALL_MODES}, got {value!r}")
    _call_mode_override = "strict" if v == "strict" else "auto"


# Public surface. Explicit (no dedicated types.py): the quasi-public types
# (ExecutionTarget/GpuExecutor/CallMode + tuples) are few and co-located with their
# validators/accessors; a types module is deferred until a 2nd lazy backend (duckdb)
# needs to share ExecutionTarget (mirrors the lazy-restructure defer).
__all__ = [
    "ExecutionTarget", "active_target", "target_mode",
    "CollectProfile", "collect_profile", "collect_profile_mode",
    "collect", "collect_cpu", "collect_all",
    "GpuExecutor", "GPU_EXECUTORS", "gpu_executor", "set_gpu_executor",
    "CallMode", "CALL_MODES", "call_mode", "set_call_mode",
    "cpu_streaming", "set_cpu_streaming",
    "RowFinishShape", "RowFinishThreadBand",
    "CpuCollectSite", "CpuCollectSitePolicy", "CPU_COLLECT_SITE_POLICIES",
    "CPU_ROW_FINISH_STREAMING_MIN_EDGE_ROWS",
    "cpu_row_finish_thread_band",
    "cpu_row_finish_streaming_min_edge_rows", "set_cpu_row_finish_streaming_min_edge_rows",
    "polars_gpu_available",
]


@lru_cache(maxsize=1)
def polars_gpu_available() -> bool:
    """Is the cudf-polars GPU execution target GENUINELY usable in this process?

    A real probe, not a package listing: polars must import, cudf and cudf_polars must be
    installed, AND a tiny lazy plan must actually collect on the GPU engine built by
    :func:`_engine_for` (``raise_on_fail=True``, same engine the real collects use). The
    collect step is what makes it honest — a box with the RAPIDS wheels installed but a
    broken driver/toolchain (e.g. missing libnvrtc: kernels fail while imports succeed)
    returns False here instead of failing mid-query. Any exception, from import through
    collect, means False; this function never raises.

    Used by the ``engine='auto'`` cuDF-frame guard in ``gfql_unified.py`` to decide
    whether the native lazy polars engine on its GPU target can serve a cudf-frame graph.
    """
    import importlib.util
    try:
        if importlib.util.find_spec("cudf") is None:
            return False
        if importlib.util.find_spec("cudf_polars") is None:
            return False
        import polars as pl
    except Exception:
        return False
    try:
        eng = _engine_for(ExecutionTarget.GPU)
        if eng is None:  # unreachable (GPU target always builds an engine); keeps typing honest
            return False
        out = pl.LazyFrame({"x": [1, 2]}).select(pl.col("x").sum()).collect(engine=eng)
        return bool(out.item() == 3)
    except Exception:
        return False


_register_process_singleton(
    polars_gpu_available,
    "GPU usability is a property of the installed environment and hardware, not of any "
    "caller input; one probe per process is correct, and re-probing would add a device "
    "round trip to every engine=auto call on a cudf-frame graph.",
)


def _engine_for(target: ExecutionTarget) -> "Optional[pl.GPUEngine]":
    """Polars collect engine for a target. ``None`` = default (CPU streaming/in-mem).

    GPU uses the cudf-polars IN-MEMORY executor, not the default streaming `engine="gpu"`
    (`DefaultSingletonEngine`): GFQL results fit device memory — the in-memory regime — and it
    is FASTER (semijoin 1.33×, antijoin 2.58×, unique 1.49× @10M) and STABLE (streaming spiked
    bimodally to ~1 s on the same semijoin; in-memory holds ~30 ms). ``raise_on_fail=True`` is
    the NO-CHEATING contract for the GPU target: any non-GPU-executable plan node RAISES —
    never silently run on CPU and reported as GPU. (raise_on_fail=False looked honest — the
    fallback stays in Polars, not a pandas bridge — but it makes polars-gpu indistinguishable
    from polars whenever the plan isn't fully GPU-capable, mislabeling CPU work as GPU; hard
    raise forces the truth: polars-gpu is GPU-or-error, use polars for CPU.) Larger-than-device
    inputs OOM rather than stream — acceptable (in-scope gfql graphs fit); revisit if that changes."""
    if target == ExecutionTarget.GPU:
        import polars as pl
        # RAPIDS/cudf_polars-not-installed is checked at the chain dispatch (pre-coercion) so
        # engine='polars-gpu' gets a clean install error there; here we only build the engine —
        # a genuinely non-GPU-capable plan is reported via _gpu_raise. Executor defaults to
        # in-memory; GFQL_POLARS_GPU_EXECUTOR=streaming opts into streaming for
        # larger-than-device results (see gpu_executor()).
        executor = gpu_executor()
        return pl.GPUEngine(executor=executor, raise_on_fail=True)
    return None


def _gpu_raise(exc: Exception) -> "NotImplementedError":
    """Translate a cudf-polars GPU failure (raise_on_fail=True, non-GPU-executable plan node)
    into the NO-CHEATING error: a clear NotImplementedError chained from the polars error
    (not a cryptic ComputeError), pointing at the CPU engine."""
    return NotImplementedError(
        "GFQL engine='polars-gpu': this query plan is not fully GPU-executable on the "
        "installed cudf-polars (NO-CHEATING: we raise rather than silently run it on CPU "
        "and call it a GPU result). Rerun with engine='polars' for native CPU execution. "
        f"Underlying GPU error: {type(exc).__name__}: {exc}"
    )


def _accepted_engine(
    target: ExecutionTarget, engine: Optional[Union[PolarsCollectEngine, "pl.GPUEngine"]],
) -> Optional[Union[PolarsCollectEngine, "pl.GPUEngine"]]:
    """``engine`` as this Polars release accepts it: names are dropped where they are not accepted."""
    if not isinstance(engine, str) or named_collect_engines_supported_here():
        return engine
    return None if target == ExecutionTarget.CPU else _engine_for(target)


def collect(
    lf: "pl.LazyFrame",
    *,
    site: CpuCollectSite = CpuCollectSite.DEFAULT,
    engine: Optional[PolarsCollectEngine] = None,
    known_rows: Optional[int] = None,
    shape_key: Optional[RowFinishShape] = None,
) -> "pl.DataFrame":
    """Collect on the active target using the centralized policy."""
    target = active_target()
    eng = _accepted_engine(target, _collect_engine(target, site, engine, known_rows=known_rows, shape_key=shape_key))
    recorder = _RECORDER.get()
    try:
        if recorder is not None and recorder.owns_context():
            with recorder.measure("collect", [lf], eng, site.value) as entry:
                result = lf.collect(engine=eng) if eng is not None else lf.collect()
                entry["output_shape"] = result.shape
                return result
        return lf.collect(engine=eng) if eng is not None else lf.collect()
    except NotImplementedError:
        raise
    except Exception as ex:
        if target == ExecutionTarget.GPU and eng is not None:
            raise _gpu_raise(ex) from ex
        raise


def collect_active(
    lf: "pl.LazyFrame",
    *,
    site: CpuCollectSite = CpuCollectSite.DEFAULT,
    engine: Optional[PolarsCollectEngine] = None,
) -> "pl.DataFrame":
    """Collect with the active execution target's engine."""
    return collect(lf, site=site, engine=engine)


def _collect_default(lf: pl.LazyFrame, site: Literal["columns", "to-pandas"]) -> pl.DataFrame:
    """Trace an existing bare collect without applying GFQL's engine selection policy."""
    recorder = _RECORDER.get()
    if recorder is None or recorder.summary is None or not recorder.owns_context():
        return lf.collect()
    with recorder.measure("collect", [lf], None, site) as entry:
        result = lf.collect()
        entry["output_shape"] = result.shape
        return result


def collect_cpu(
    lf: "pl.LazyFrame",
    *,
    site: CpuCollectSite = CpuCollectSite.DEFAULT,
    engine: Optional[PolarsCollectEngine] = None,
) -> "pl.DataFrame":
    """Collect on CPU without consulting the active target or GPU engine.

    Precedence: explicit engine > CPU streaming override > CPU site policy > Polars default.
    Use for inputs that were CPU-collected directly before the shared target-aware helper.
    """
    eng = _cpu_collect_engine(site, engine)
    _log_collect_choice(site, eng)
    accepted = _accepted_engine(ExecutionTarget.CPU, eng)
    recorder = _RECORDER.get()
    if recorder is not None and recorder.owns_context():
        with recorder.measure("collect", [lf], accepted, site.value) as entry:
            result = lf.collect(engine=accepted) if accepted is not None else lf.collect()
            entry["output_shape"] = result.shape
            return result
    return lf.collect(engine=accepted) if accepted is not None else lf.collect()


def collect_all(
    lfs: "List[pl.LazyFrame]",
    *,
    site: CpuCollectSite = CpuCollectSite.DEFAULT,
    engine: Optional[PolarsCollectEngine] = None,
) -> "List[pl.DataFrame]":
    """Collect several LazyFrames in one CPU pass; GPU targets collect each frame separately
    with the active GPU engine because cuDF-Polars ``collect_all`` does not accept that engine."""
    import polars as pl
    target = active_target()
    eng = _accepted_engine(target, _collect_engine(target, site, engine))
    if target == ExecutionTarget.GPU and eng is not None:
        # Keep GPU engine per frame; collect_all is rejected on cuDF-Polars (#2523). # guard-ok: issue-rationale -- owner request
        return [collect(lf, site=site, engine=engine) for lf in lfs]
    recorder = _RECORDER.get()
    try:
        if recorder is not None and recorder.owns_context():
            with recorder.measure("collect_all", lfs, eng, site.value) as entry:
                results = pl.collect_all(lfs, engine=eng) if eng is not None else pl.collect_all(lfs)
                entry["output_shape"] = [df.shape for df in results]
                return results
        if eng is not None:
            return pl.collect_all(lfs, engine=eng)
        return pl.collect_all(lfs)
    except TypeError:
        # older signature without engine= — collect individually on target
        pass
    except NotImplementedError:  # pragma: no cover  # GPU-target collect (no GPU in CI)
        raise
    except Exception as ex:  # pragma: no cover  # GPU-target collect (no GPU in CI)
        if target == ExecutionTarget.GPU and eng is not None:
            raise _gpu_raise(ex) from ex
        raise
    return [collect(lf, site=site, engine=engine) for lf in lfs]
