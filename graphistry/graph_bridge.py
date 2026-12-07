"""Graph-level analytic bridge between Polars-bound graphs and pandas/cuDF solvers.

This module stays early-import-safe: optional Polars imports occur only when a bound
Polars graph actually reaches the bridge. Generic frame conversion remains in Engine.py.
"""
from __future__ import annotations

from enum import Enum
import functools
import inspect
from typing import TYPE_CHECKING, Callable, Dict, Optional, Sequence, Tuple, TypeVar, cast
from typing_extensions import TypeGuard

from graphistry.Engine import Engine, EngineAbstract, graph_frames_to_engine, is_polars_df

if TYPE_CHECKING:
    import polars as pl
    from graphistry.Plottable import Plottable
    from graphistry.compute.typing import PolarsFrame

_AnalyticT = TypeVar("_AnalyticT", bound=Callable[..., object])
_NativeMethod = Tuple[bool, Tuple[Engine, ...], Callable[..., object]]
_NATIVE_POLARS_METHODS: Dict[str, _NativeMethod] = {}


def _native_method_key(name: str) -> str:
    return name


def _is_plottable_result(value: object) -> TypeGuard["Plottable"]:
    from graphistry.Plottable import Plottable

    return isinstance(value, Plottable)


def _restore_binding_dtypes(
    df: "pl.DataFrame", original: "PolarsFrame", cols: Sequence[Optional[str]]
) -> "pl.DataFrame":
    """Cast binding columns back to their input Polars dtype after a pandas/cuDF round trip.

    The round trip can widen identifiers (nullable Int64 becomes float64 in pandas). Only
    binding columns are restored, and only when the cast is exact: a value that does not
    survive the cast back (0.5 truncated to 0, for example) keeps the analytic's dtype.
    """
    from polars.exceptions import PolarsError

    before = dict(original.collect_schema())
    restored = []
    for c in cols:
        if c is None or c not in before or c not in df.columns or df.schema[c] == before[c]:
            continue
        current = df.get_column(c)
        try:
            cast_col = current.cast(before[c], strict=True)
            if cast_col.cast(current.dtype).equals(current):
                restored.append(cast_col)
        except (PolarsError, TypeError, ValueError, OverflowError):
            continue
    return df.with_columns(restored) if restored else df


def _restore_all_null_carried_dtypes(
    df: "pl.DataFrame", original: "PolarsFrame", binding_cols: Sequence[Optional[str]]
) -> "pl.DataFrame":
    """Restore input dtypes for non-binding result columns that are entirely null."""
    from polars.exceptions import PolarsError

    before = dict(original.collect_schema())
    binding = set(binding_cols)
    restored = []
    for col, input_dtype in before.items():
        if col in binding or col not in df.columns or df.schema[col] == input_dtype:
            continue
        current = df.get_column(col)
        if len(current) == 0 or current.null_count() != len(current):
            continue
        try:
            restored.append(current.cast(input_dtype, strict=True))
        except (PolarsError, TypeError, ValueError, OverflowError):
            continue
    return df.with_columns(restored) if restored else df


def _has_engine_param(fn: Callable[..., object]) -> bool:
    try:
        return "engine" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def bridge_polars_graph(
    compute_engine: Engine = Engine.PANDAS,
    *,
    native_polars: bool = False,
    native_polars_engines: Optional[Tuple[Engine, ...]] = None,
) -> Callable[[_AnalyticT], _AnalyticT]:
    """Decorate a Plottable analytic that has no Polars implementation.

    Non-Polars graphs pass through untouched. For a graph bound to Polars frames
    (``DataFrame`` or ``LazyFrame``; lazy frames are collected):

    - no ``engine`` argument, ``'auto'`` or ``'polars'``: run on ``compute_engine`` and
      return eager Polars frames;
    - ``'polars-gpu'``: run on cuDF and return eager Polars frames;
    - ``'pandas'`` or ``'cudf'``: run on that engine and return its frames, as requested.

    Node id, source, destination and edge id columns keep their input Polars dtype.
    This matches the GFQL ``call()`` contract for analytics under Polars.

    ``native_polars=True`` is for adapters that implement their own Polars path. It
    passes Polars frames through and only normalizes the returned frames to eager Polars.
    """
    def decorate(fn: _AnalyticT) -> _AnalyticT:
        has_engine = _has_engine_param(fn)
        native_engines = native_polars_engines or ((Engine.POLARS,) if native_polars else ())

        @functools.wraps(fn)
        def wrapper(g: "Plottable", *args: object, **kwargs: object) -> object:
            if not (is_polars_df(g._nodes) or is_polars_df(g._edges)):
                return fn(g, *args, **kwargs)
            bound = None
            requested = kwargs.get("engine", EngineAbstract.AUTO)
            if has_engine and "engine" not in kwargs:
                bound = inspect.signature(fn).bind_partial(g, *args, **kwargs)
                requested = bound.arguments.get("engine", EngineAbstract.AUTO)
            requested_value = requested.value if isinstance(requested, Enum) else requested
            if requested_value in (Engine.PANDAS.value, Engine.CUDF.value):
                target, restore = Engine(requested_value), False
            elif requested_value == Engine.POLARS_GPU.value:
                if native_polars and Engine.POLARS_GPU in native_engines:
                    target, restore = Engine.POLARS, True
                else:
                    target, restore = Engine.CUDF, True
            elif requested_value in (EngineAbstract.AUTO.value, Engine.POLARS.value):
                target, restore = compute_engine, True
            else:
                return fn(g, *args, **kwargs)  # dask etc.: the analytic reports its own support
            native_values = tuple(engine.value for engine in native_engines)
            if native_polars and (
                requested_value in native_values
                or requested_value == EngineAbstract.AUTO.value and Engine.POLARS in native_engines
            ):
                out = fn(g, *args, **kwargs)
                if not restore or not _is_plottable_result(out):
                    return out
                result = graph_frames_to_engine(out, Engine.POLARS)
                if result._nodes is not None and is_polars_df(g._nodes):
                    result = result.nodes(_restore_binding_dtypes(result._nodes, g._nodes, [result._node]), result._node)
                if result._edges is not None and is_polars_df(g._edges):
                    edges = _restore_binding_dtypes(
                        result._edges, g._edges, [result._source, result._destination, result._edge]
                    )
                    edges = _restore_all_null_carried_dtypes(
                        edges, g._edges, [result._source, result._destination, result._edge]
                    )
                    result = result.edges(
                        edges,
                        result._source, result._destination, edge=result._edge,
                    )
                return result
            if has_engine and requested_value not in (EngineAbstract.AUTO.value, target.value) and requested_value not in native_values:
                if bound is not None:
                    bound.arguments["engine"] = target.value
                    args, kwargs = tuple(bound.args[1:]), dict(bound.kwargs)
                else:
                    kwargs = {**kwargs, "engine": target.value}
            out = fn(graph_frames_to_engine(g, target), *args, **kwargs)
            if not restore or not _is_plottable_result(out):
                return out
            result = graph_frames_to_engine(out, Engine.POLARS)
            if result._nodes is not None and is_polars_df(g._nodes):
                result = result.nodes(_restore_binding_dtypes(result._nodes, g._nodes, [result._node]), result._node)
            if result._edges is not None and is_polars_df(g._edges):
                edges = _restore_binding_dtypes(
                    result._edges, g._edges, [result._source, result._destination, result._edge]
                )
                edges = _restore_all_null_carried_dtypes(
                    edges, g._edges, [result._source, result._destination, result._edge]
                )
                result = result.edges(
                    edges,
                    result._source, result._destination, edge=result._edge,
                )
            return result

        key = _native_method_key(fn.__name__)
        registered = _NATIVE_POLARS_METHODS.get(key)
        if registered is not None and getattr(registered[2], "__wrapped__", None) is not fn:
            raise ValueError(f"Conflicting native Polars method registration for {key!r}")
        _NATIVE_POLARS_METHODS[key] = (
            native_polars,
            native_engines,
            wrapper,
        )
        return cast(_AnalyticT, wrapper)  # hygiene-ok: explicit-cast -- functools.wraps preserves the analytic signature at runtime

    return decorate


def get_native_polars_method(function: str) -> Optional[_NativeMethod]:
    """Return the declared Polars capability and wrapper for a Plottable method."""
    return _NATIVE_POLARS_METHODS.get(_native_method_key(function))
