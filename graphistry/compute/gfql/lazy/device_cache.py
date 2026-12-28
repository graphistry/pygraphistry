"""Keep the columns of tables the user chose on the GPU between GFQL queries (prototype).

``g.gfql_keep_on_gpu(max_bytes=...)`` registers the node and edge columns of a polars graph. cudf-polars copies a
table to the device in one place, ``DataFrameScan.do_evaluate``; a wrapper there serves a registered column from
the copy made on first use. A column is recognised by its host buffers, so a renamed or selected column is the same
column, and any other column uploads as it does without this module. Nothing is ever answered differently or on
the CPU. The wrapper is installed only for cudf-polars versions whose method has been checked, and calls straight
through outside the active GFQL context. A session is bound to its original CUDA device.

``gfql(..., gpu_keep=...)`` chooses per query, through a context variable: None serves the graph's kept tables,
``"off"`` serves nothing, ``GpuKeep(max_bytes=...)`` keeps tables for that query only and frees them on the way out.
"""
from __future__ import annotations

import contextlib
import copy
import importlib
import inspect
import threading
import weakref
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Callable, Dict, Iterator, List, NamedTuple, Optional, Sequence, Tuple, Type, Union

from typing_extensions import Literal, Protocol

from graphistry.compute.gfql.cache_registry import register_exempt

if TYPE_CHECKING:
    import polars as pl
    import pyarrow as pa

    from graphistry.Plottable import Plottable

CHECKED_CUDF_POLARS = ("26.10.02", "26.12.00")
_PARAMETERS = (["schema", "df", "projection", "context"], ["cls", "schema", "df", "projection", "context"])
_BODY_MARKERS = ("df.select(projection)", "DataFrame.from_polars(", "len(schema) == 0")
#: dtypes whose Arrow export is a view of the column's own buffers; others are never held
_VIEWABLE = ("Int", "UInt", "Float", "Boolean", "Date", "Datetime", "Duration", "Time", "String", "Binary", "Decimal")

class CudaStream(Protocol):
    """Opaque CUDA stream passed through cudf-polars."""

    def synchronize(self) -> None: ...


class _DeviceColumn(Protocol):
    def copy(self) -> "_DeviceColumn": ...
    def rename(self, name: str) -> "_DeviceColumn": ...


class DeviceFrame(Protocol):
    """Opaque device-resident frame returned by cudf-polars."""

    stream: CudaStream
    columns: Sequence[_DeviceColumn]


class MemoryResource(Protocol):
    """Opaque RMM DeviceMemoryResource."""


class ScanClass(Protocol):
    """cudf-polars DataFrameScan class carrying ``do_evaluate``."""

    do_evaluate: Callable[..., DeviceFrame]


ColumnKey = Tuple[str, Tuple[Tuple[int, int, Tuple[Tuple[int, int], ...]], ...]]
#: a one-column device frame or an assembled one: cudf-polars objects, opaque here; the bool says it will be held
Upload = Callable[["pl.Series", CudaStream, bool], DeviceFrame]
Assemble = Callable[[List[Tuple[str, DeviceFrame]], CudaStream], DeviceFrame]


class _Context(Protocol):
    def get_cuda_stream(self) -> CudaStream: ...


def column_key(series: "pl.Series") -> Tuple[Optional[ColumnKey], List["pa.Array"]]:
    """(identity of the column's host buffers, the Arrow views that name them), or (None, []).

    A slice shares its parent's buffers, so each chunk's offset and length are part of the key. The views are
    returned so that a registered key's buffers can be held: a live address cannot belong to another column."""
    import polars as pl

    dtype = str(series.dtype)
    if not dtype.startswith(_VIEWABLE):
        return None, []
    chunks, views = [], []
    for chunk in series.get_chunks():
        view = chunk.to_arrow(compat_level=pl.CompatLevel.newest())  # newest keeps strings as views
        buffers = tuple((0, 0) if buffer is None else (buffer.address, buffer.size) for buffer in view.buffers())
        chunks.append((view.offset, len(view), buffers))
        views.append(view)
    return (dtype, tuple(chunks)), views


def _retained_bytes(series: "pl.Series") -> int:
    """Estimate retained column data, excluding allocator overhead and query temporaries."""
    import polars as pl

    size = int(series.estimated_size())
    if series.dtype in (pl.String, pl.Binary):
        # Empty values still require offsets. Budget for wide offsets and the terminal entry.
        return size + 8 * (len(series) + 1)
    if series.dtype == pl.Boolean:
        # Allow one byte per value even when the host stores packed bits.
        validity = (len(series) + 7) // 8 if series.null_count() else 0
        return max(size, len(series) + validity)
    return size


class DeviceColumnCache:
    """Device copies of registered host columns within an estimated data budget."""

    def __init__(self, max_bytes: int, upload: Upload, assemble: Assemble) -> None:
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
            raise ValueError(f"max_bytes must be positive and integral, got {max_bytes!r}")
        self.max_bytes = max_bytes
        self._upload = upload
        self._assemble = assemble
        self._lock = threading.RLock()  # two queries must not upload one column twice or pass the budget together
        self._kept: Dict[ColumnKey, Tuple["pl.Series", List["pa.Array"]]] = {}
        self._held: Dict[ColumnKey, DeviceFrame] = {}
        self.stats: Dict[str, int] = {
            "kept_columns": 0, "unkeepable_columns": 0, "held_columns": 0, "held_bytes": 0,
            "hits": 0, "uploads_held": 0, "uploads_not_kept": 0, "over_budget": 0, "out_of_memory": 0}

    def keep(self, frame: "pl.DataFrame") -> None:
        """Register every column of ``frame``; nothing is uploaded until a query reads it."""
        for name in frame.columns:
            series = frame.get_column(name)
            key, views = column_key(series)
            if key is None or column_key(series)[0] != key:  # an export that copies would never match again
                self.stats["unkeepable_columns"] += 1
                continue
            self._kept[key] = (series, views)
        self.stats["kept_columns"] = len(self._kept)

    def release(self) -> None:
        with self._lock:  # an upload in flight must not add a copy after this
            self._held.clear()
            self._kept.clear()
            self.stats.update(kept_columns=0, held_columns=0, held_bytes=0)

    def serve(self, frame: "pl.DataFrame", names: List[str], stream: CudaStream) -> Optional[DeviceFrame]:
        """The device frame for ``names`` of ``frame``, or None when none of them is a kept column."""
        columns = [frame.get_column(name) for name in names]
        keys = [column_key(series)[0] for series in columns]
        if not any(key in self._kept for key in keys if key is not None):
            return None
        with self._lock:
            return self._serve_kept(names, columns, keys, stream)

    def _serve_kept(
        self, names: List[str], columns: List["pl.Series"], keys: List[Optional[ColumnKey]], stream: CudaStream,
    ) -> Optional[DeviceFrame]:
        parts: List[Tuple[str, DeviceFrame]] = []
        hits = 0
        for name, series, key in zip(names, columns, keys):
            device = self._held.get(key) if key is not None else None
            if device is not None:
                hits += 1
            else:
                refused = self._why_not_held(key, series)
                try:
                    device = self._upload(series, stream, refused is None)
                except MemoryError:
                    self.stats["out_of_memory"] += 1
                    return None  # the plain upload then runs, and raises if it cannot fit either
                if key is not None and refused is None:
                    self._hold(key, series, device)
                else:
                    self.stats[refused or "uploads_not_kept"] += 1
            parts.append((name, device))
        result = self._assemble(parts, stream)
        self.stats["hits"] += hits
        return result

    def _why_not_held(self, key: Optional[ColumnKey], series: "pl.Series") -> Optional[str]:
        """None to hold this column, else the counter that says why not."""
        if key is None or key not in self._kept:
            return "uploads_not_kept"
        if self.stats["held_bytes"] + _retained_bytes(series) > self.max_bytes:
            return "over_budget"
        return None

    def _hold(self, key: ColumnKey, series: "pl.Series", device: DeviceFrame) -> None:
        self._held[key] = device
        self.stats["uploads_held"] += 1
        self.stats["held_columns"] += 1
        self.stats["held_bytes"] += _retained_bytes(series)


class Backend(NamedTuple):
    """What a real GPU supplies; tests pass their own."""

    scan_class: Type[ScanClass]
    version: str
    upload: Upload
    assemble: Assemble


# RMM shares its current resource across sessions, so per-cache locks cannot protect a swap.
_RESOURCE_LOCK = threading.RLock()


def cudf_backend(memory_resource: Optional[MemoryResource] = None) -> Backend:
    """The cudf-polars calls. Held columns are allocated from ``memory_resource``, else from the RMM resource that
    is current now (so a cap set on it applies); any other upload uses the query's own resource."""
    import polars as pl
    import rmm
    cudf_polars = importlib.import_module("cudf_polars")
    DataFrame = importlib.import_module("cudf_polars.containers").DataFrame
    DataFrameScan = importlib.import_module("cudf_polars.dsl.ir").DataFrameScan

    runtime = importlib.import_module("cupy.cuda.runtime")
    device_id = runtime.getDevice()

    def check_device() -> None:
        if runtime.getDevice() != device_id:
            raise ValueError("kept columns belong to another CUDA device")

    with _RESOURCE_LOCK:
        resource = memory_resource if memory_resource is not None else rmm.mr.get_current_device_resource()

    def upload(series: "pl.Series", stream: CudaStream, hold: bool) -> DeviceFrame:
        with _RESOURCE_LOCK:
            check_device()
            if not hold:
                return DataFrame.from_polars(pl.DataFrame([series]), stream=stream)
            previous = rmm.mr.get_current_device_resource()
            rmm.mr.set_current_device_resource(resource)
            try:
                device = DataFrame.from_polars(pl.DataFrame([series]), stream=stream)
                device.stream.synchronize()  # later queries read it on other streams
                return device
            finally:
                rmm.mr.set_current_device_resource(previous)

    def assemble(parts: List[Tuple[str, DeviceFrame]], stream: CudaStream) -> DeviceFrame:
        with _RESOURCE_LOCK:
            check_device()
            return DataFrame([one.columns[0].copy().rename(name) for name, one in parts], stream=stream)

    return Backend(DataFrameScan, str(cudf_polars.__version__), upload, assemble)


@dataclass(frozen=True)
class GpuKeep:
    """Keep columns for one query. ``max_bytes`` budgets estimated retained data.

    Use ``g.gfql_keep_on_gpu(max_bytes=...)`` to reuse columns across queries.
    """

    max_bytes: int
    scope: Literal["query", "session"] = "query"
    memory_resource: Optional[MemoryResource] = None


GpuKeepSetting = Optional[Union[GpuKeep, Literal["off"]]]
EngineSetting = Union[str, Enum]


_WRAPPED: "weakref.WeakSet[Type[ScanClass]]" = weakref.WeakSet()
register_exempt("_WRAPPED", "Which classes carry the wrapper; forgetting one would wrap it twice.")


@dataclass
class _QueryScope:
    caches: Optional[Tuple[DeviceColumnCache, ...]]


_ACTIVE: ContextVar[Optional[_QueryScope]] = ContextVar("gfql_gpu_keep", default=None)


def _active_caches() -> Optional[Tuple[DeviceColumnCache, ...]]:
    scope = _ACTIVE.get()
    return scope.caches if scope is not None else None


_INSTALL_LOCK = threading.Lock()


def unsupported_reason(scan_class: Type[ScanClass], version: str) -> Optional[str]:
    """Why the wrapper must not be installed, or None."""
    if version not in CHECKED_CUDF_POLARS:
        return f"cudf-polars {version} has not been checked (checked: {', '.join(CHECKED_CUDF_POLARS)})"
    method = inspect.getattr_static(scan_class, "do_evaluate", None)
    if method is None:
        return "DataFrameScan has no do_evaluate"
    function = inspect.unwrap(method.__func__ if isinstance(method, classmethod) else method)
    parameters = list(inspect.signature(function).parameters)
    if parameters not in _PARAMETERS:
        return f"DataFrameScan.do_evaluate takes {parameters}"
    source = inspect.getsource(function)
    missing = [marker for marker in _BODY_MARKERS if marker not in source]
    return f"DataFrameScan.do_evaluate has changed: no {missing[0]!r}" if missing else None


def _serve_from_caches(frame: "pl.DataFrame", names: List[str], stream: CudaStream) -> Optional[DeviceFrame]:
    """A live cache's device frame for this scan, or None. ``gfql_explain`` sees one step per scan."""
    from graphistry.compute.gfql.index.api import record_fast_path_decision

    active = _active_caches()
    for cache in active or ():
        before = cache.stats["hits"]
        served = cache.serve(frame, names, stream)
        if served is not None:
            reason = f"{cache.stats['hits'] - before} of {len(names)} scanned columns were already held"
            record_fast_path_decision(path="device_cache", served=True, reason=reason, engine="polars-gpu")
            return served
    record_fast_path_decision(path="device_cache", served=False, reason="no scanned column is kept", engine="polars-gpu")
    return None


def install(scan_class: Type[ScanClass]) -> None:
    """Wrap ``scan_class.do_evaluate`` once. With nothing to serve from it only calls the original."""
    with _INSTALL_LOCK:
        if scan_class in _WRAPPED:
            return
        original = inspect.getattr_static(scan_class, "do_evaluate").__get__(None, scan_class)

        def do_evaluate(
            cls: Type[ScanClass], schema: Dict[str, "pl.DataType"], df: "pl.DataFrame",
            projection: Optional[Tuple[str, ...]], *, context: _Context,
        ) -> DeviceFrame:
            active = _active_caches()
            if active and len(schema):
                import polars as pl

                frame = df if isinstance(df, pl.DataFrame) else pl.DataFrame._from_pydf(df)
                names = list(projection) if projection is not None else frame.columns
                served = _serve_from_caches(frame, names, context.get_cuda_stream())
                if served is not None:
                    return served
            return original(schema, df, projection, context=context)

        type(scan_class).__setattr__(scan_class, "do_evaluate", classmethod(do_evaluate))
        _WRAPPED.add(scan_class)


def _owned(frame: "pl.DataFrame") -> "pl.DataFrame":
    """``frame`` in one chunk per column, in memory only Polars holds: numpy or an mmap can write under a wrap."""
    import polars as pl

    return pl.DataFrame([column.reverse().reverse() for column in frame.rechunk().get_columns()])


def _eager_tables(g: "Plottable") -> List["pl.DataFrame"]:
    import polars as pl

    frames = [frame for frame in (g._nodes, g._edges) if frame is not None]
    if not frames or not all(isinstance(frame, pl.DataFrame) for frame in frames):
        raise ValueError("keeping tables on the GPU needs eager polars node and edge tables")
    return frames


def _checked_backend(memory_resource: Optional[MemoryResource]) -> Backend:
    backend = cudf_backend(memory_resource)
    # a class already wrapped was checked then; checking again would read the wrapper
    with _INSTALL_LOCK:
        reason = None if backend.scan_class in _WRAPPED else unsupported_reason(backend.scan_class, backend.version)
    if reason is not None:
        raise ValueError(f"cannot keep tables on the GPU: {reason}")
    return backend


@contextlib.contextmanager
def _activate(caches: Tuple[DeviceColumnCache, ...]) -> Iterator[None]:
    scope = _QueryScope(caches)
    token = _ACTIVE.set(scope)
    try:
        yield
    finally:
        scope.caches = None  # invalidate copies inherited by tasks that outlive this query
        _ACTIVE.reset(token)


@contextlib.contextmanager
def kept_for_query(
    g: "Plottable", gpu_keep: GpuKeepSetting, engine: EngineSetting,
) -> Iterator[Optional[DeviceColumnCache]]:
    """Choose what this query's scans may be served from; yields the cache chosen here, if one is.

    None: the graph's session cache, unless an outer query has already chosen. ``"off"``: nothing. A query-scope
    ``GpuKeep``: a cache of this graph's own tables, without a host copy, released when the block ends."""
    if gpu_keep is None:
        session = g._gfql_gpu_cache
        if session is None or _active_caches() is not None:
            yield None
            return
        with _activate((session,)):
            yield session
        return
    if gpu_keep == "off":
        with _activate(()):
            yield None
        return
    if not isinstance(gpu_keep, GpuKeep):
        raise ValueError(f"gpu_keep must be None, 'off' or a GpuKeep, got {gpu_keep!r}")
    name = engine.value if isinstance(engine, Enum) else engine
    if name != "polars-gpu":
        raise ValueError(f"gpu_keep=GpuKeep(...) needs engine='polars-gpu', got engine={name!r}")
    if gpu_keep.scope == "session":
        raise ValueError("a session is not a per-query setting: query the graph g.gfql_keep_on_gpu(max_bytes=...) returns")
    if gpu_keep.scope != "query":
        raise ValueError(f"GpuKeep scope must be 'query' or 'session', got {gpu_keep.scope!r}")
    frames = _eager_tables(g)
    backend = _checked_backend(gpu_keep.memory_resource)
    cache = DeviceColumnCache(gpu_keep.max_bytes, backend.upload, backend.assemble)
    for frame in frames:
        cache.keep(frame)  # no copy: bound frames are immutable while a query runs
    install(backend.scan_class)
    try:
        with _activate((cache,)):
            yield cache
    finally:
        cache.release()


def keep_on_gpu(
    g: "Plottable", max_bytes: int, memory_resource: Optional[MemoryResource] = None,
) -> "Plottable":
    """A copy of ``g`` whose polars node and edge columns stay on the GPU once a query has read them."""
    _eager_tables(g)
    backend = _checked_backend(memory_resource)
    cache = DeviceColumnCache(max_bytes, backend.upload, backend.assemble)
    out = copy.copy(g)
    if g._nodes is not None:
        out = out.nodes(_owned(g._nodes))
        cache.keep(out._nodes)
    if g._edges is not None:
        out = out.edges(_owned(g._edges))
        cache.keep(out._edges)
    install(backend.scan_class)
    out._gfql_gpu_cache = cache
    return out
