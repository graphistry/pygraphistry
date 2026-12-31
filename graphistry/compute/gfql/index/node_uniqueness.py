"""Per-query and registry-backed node-id uniqueness and non-null checks."""
from __future__ import annotations

import weakref
from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import Callable, Dict, Iterator, Optional, Tuple

import numpy as np
import pandas as pd

from graphistry.Engine import Engine, POLARS_ENGINES, is_polars_df
from graphistry.Plottable import Plottable
from graphistry.compute.typing import DataFrameT
from .registry import NODE_ID, NodeIdIndex

FrameKey = Tuple[int, str, str]
_ScopeEntry = Tuple[Callable[[], Optional[object]], bool, bool]
_QueryScope = Dict[FrameKey, _ScopeEntry]

_QUERY_SCOPE: ContextVar[Optional[_QueryScope]] = ContextVar(
    "gfql_node_id_uniqueness_scope", default=None
)


@contextmanager
def node_id_uniqueness_scope() -> Iterator[Optional[_QueryScope]]:
    """Scope unindexed node-id uniqueness scans to a single top-level GFQL call.

    Nested ``gfql()`` calls reuse the outer scope; exiting the top-level call
    resets the ContextVar token (including on exceptions) so bound frames carry
    zero cross-query memo state.
    """
    existing = _QUERY_SCOPE.get()
    if existing is not None:
        yield existing
        return
    scope: _QueryScope = {}
    token: Token[Optional[_QueryScope]] = _QUERY_SCOPE.set(scope)
    try:
        yield scope
    finally:
        _QUERY_SCOPE.reset(token)


def _frame_flavor(nodes: DataFrameT) -> Engine:
    if is_polars_df(nodes):
        return Engine.POLARS
    if isinstance(nodes, pd.DataFrame):
        return Engine.PANDAS
    return Engine.CUDF


def _eager_row_count(nodes: DataFrameT, node_col: str, frame_engine: Engine) -> Optional[int]:
    if frame_engine == Engine.POLARS:
        import polars as pl

        if not isinstance(nodes, pl.DataFrame) or node_col not in nodes.columns:
            return None
        return int(nodes.height)
    if node_col not in nodes.columns:
        return None
    return int(nodes.shape[0])


def _scan_node_id_flags(nodes: DataFrameT, node_col: str, frame_engine: Engine) -> Tuple[bool, bool]:
    if frame_engine == Engine.POLARS:
        import polars as pl

        if isinstance(nodes, pl.LazyFrame):
            from graphistry.compute.gfql.lazy import collect_cpu as _lazy_collect_cpu

            row = _lazy_collect_cpu(
                nodes.select([
                    pl.col(node_col).is_duplicated().any().alias("__dup__"),
                    (pl.col(node_col).null_count() > 0).alias("__null__"),
                ])
            )
            return (bool(row["__dup__"][0]), bool(row["__null__"][0]))
        if not isinstance(nodes, pl.DataFrame):
            raise TypeError(f"Expected polars DataFrame/LazyFrame, got {type(nodes).__name__}")
        col = nodes.get_column(node_col)
        return (bool(col.is_duplicated().any()), int(col.null_count()) > 0)
    series = nodes[node_col]
    if isinstance(series, pd.Series):
        has_nulls = (
            False
            if isinstance(series.dtype, np.dtype) and series.dtype.kind in "iub"
            else bool(series.hasnans)
        )
    else:
        has_nulls = bool(series.null_count > 0)
    has_duplicates = bool(series.duplicated(keep=False).any())
    return (has_duplicates, has_nulls)


def _registry_flags(
    nodes: DataFrameT,
    node_col: str,
    n_rows: int,
    engine: Engine,
    frame_engine: Engine,
    base_graph: Plottable,
) -> Optional[Tuple[bool, bool]]:
    from graphistry.compute.gfql.index.api import get_registry

    registry = get_registry(base_graph)
    if registry.is_empty():
        return None
    engines = (engine,) if engine == frame_engine else (engine, frame_engine)
    for lookup_engine in engines:
        fact = registry.get_col_stats_valid("nodes", node_col, nodes, lookup_engine)
        if fact is not None and fact.n_unique is not None:
            if fact.null_count == 0:
                return (fact.n_unique < n_rows, False)
            if fact.null_count == 1:
                expected_unique = n_rows if fact.engine in POLARS_ENGINES else n_rows - 1
                return (fact.n_unique < expected_unique, True)
            if fact.null_count >= 2:
                return (True, True)
        node_idx = registry.get_valid(NODE_ID, nodes, (node_col,), lookup_engine)
        if isinstance(node_idx, NodeIdIndex) and node_idx.n_nodes == n_rows:
            return (False, False)
    return None


def _node_id_uniqueness_flags(
    nodes: DataFrameT,
    node_col: str,
    *,
    engine: Engine,
    base_graph: Optional[Plottable] = None,
) -> Tuple[bool, bool]:
    frame_engine = _frame_flavor(nodes)
    n_rows = _eager_row_count(nodes, node_col, frame_engine)
    if n_rows is None:
        return _scan_node_id_flags(nodes, node_col, frame_engine)
    if base_graph is not None:
        from_reg = _registry_flags(nodes, node_col, n_rows, engine, frame_engine, base_graph)
        if from_reg is not None:
            return from_reg
    scope = _QUERY_SCOPE.get()
    key: FrameKey = (id(nodes), node_col, frame_engine.value)
    if scope is not None:
        cached = scope.get(key)
        if cached is not None:
            ref, has_dups, has_nulls = cached
            if ref() is nodes:
                return (has_dups, has_nulls)
            del scope[key]
    flags = _scan_node_id_flags(nodes, node_col, frame_engine)
    if scope is not None:
        try:
            ref = weakref.ref(nodes)
        except TypeError:
            return flags
        scope[key] = (ref, flags[0], flags[1])
    return flags


def node_ids_have_duplicates(
    nodes: DataFrameT,
    node_col: str,
    *,
    engine: Engine,
    base_graph: Optional[Plottable] = None,
) -> bool:
    """True when ``nodes[node_col]`` contains any duplicate IDs; consults facts, NodeIdIndex, or query scope."""
    has_duplicates, _ = _node_id_uniqueness_flags(nodes, node_col, engine=engine, base_graph=base_graph)
    return has_duplicates


def node_ids_unique_and_non_null(
    nodes: DataFrameT,
    node_col: str,
    *,
    engine: Engine,
    base_graph: Optional[Plottable] = None,
) -> bool:
    """True when ``nodes[node_col]`` has no nulls and no duplicate IDs; consults facts, NodeIdIndex, or query scope."""
    has_duplicates, has_nulls = _node_id_uniqueness_flags(nodes, node_col, engine=engine, base_graph=base_graph)
    return not has_duplicates and not has_nulls
