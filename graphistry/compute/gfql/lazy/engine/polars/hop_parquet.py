"""Bounded forward hop over caller-supplied immutable local Parquet scans."""

from __future__ import annotations

from concurrent.futures import CancelledError
from functools import reduce
from operator import or_
from time import monotonic
from typing import TYPE_CHECKING, Optional

from packaging.version import Version

from graphistry.Plottable import Plottable
from graphistry.compute.gfql.hop_limits import HopLimitError, HopLimits
from graphistry.compute.typing import DataFrameT

from .membership import id_set, is_in_ids
from .nan_clean import _pl_nan_to_null

if TYPE_CHECKING:
    import polars as pl


def _check_running(limits: HopLimits, deadline: float) -> None:
    if limits.cancel_event is not None and limits.cancel_event.is_set():
        raise CancelledError("Parquet hop cancelled")
    if monotonic() >= deadline:
        raise HopLimitError("Parquet hop exceeded timeout_seconds")


def _bounded_scan(
    plan: "pl.LazyFrame", rows: int, limit_name: str, limits: HopLimits, deadline: float,
) -> "pl.DataFrame":
    from graphistry.compute.gfql.lazy import collect_cpu

    _check_running(limits, deadline)
    result = collect_cpu(plan.limit(rows + 1))
    _check_running(limits, deadline)
    if result.height > rows:
        raise HopLimitError(f"Parquet hop exceeded {limit_name}")
    return result


def _scan_membership(key: str, ids: "pl.Series") -> "pl.Expr":
    import polars as pl

    # Some Parquet readers need an explicit range to prune membership predicates.
    column = pl.col(key)
    low, high = ids.min(), ids.max()
    return is_in_ids(column, ids) & column.is_between(
        pl.lit(low, dtype=ids.dtype), pl.lit(high, dtype=ids.dtype),
    )


# CPU Polars 1.29-2.0 tuning; GPU plans decline by design.
_MAX_SPARSE_FRONTIER = 16  # GPU tuning: #2701, #2606
_SPARSE_FRONTIER_POLARS_FLOOR = Version("2.1.0")  # GPU tuning: #2701, #2606


def _frontier_predicate(key: str, ids: "pl.Series") -> "pl.Expr":
    import polars as pl

    # Unclustered scans can exceed the baseline memory envelope on older readers.
    if (
        Version(pl.__version__) < _SPARSE_FRONTIER_POLARS_FLOOR
        or not 0 < len(ids) <= _MAX_SPARSE_FRONTIER
        or ids.null_count()
    ):
        return _scan_membership(key, ids)
    column = pl.col(key)
    if column.meta.has_multiple_outputs():
        return _scan_membership(key, ids)
    return reduce(or_, (column == pl.lit(value, dtype=ids.dtype) for value in ids))


# Membership predicates slow scans superlinearly past this CPU-tuned cutoff.
_MAX_PREDICATE_IDS = 16_384  # Polars 1.29-2.0; GPU tuning: #2701, #2606


def _filter_ids(source: "pl.LazyFrame", key: str, ids: "pl.Series", sparse: bool = False) -> "pl.LazyFrame":
    import polars as pl

    if ids.len() == 0:
        return source.limit(0)

    column = pl.col(key)
    if len(ids) <= _MAX_PREDICATE_IDS or column.meta.has_multiple_outputs():
        return source.filter(_frontier_predicate(key, ids) if sparse else _scan_membership(key, ids))
    in_range = column.is_between(pl.lit(ids.min(), dtype=ids.dtype), pl.lit(ids.max(), dtype=ids.dtype))
    return source.filter(in_range).join(ids.alias(key).to_frame().lazy(), on=key, how="semi", maintain_order="left")


def _lookup_nodes(
    nodes: "pl.LazyFrame", key: str, ids: "pl.Series", limits: HopLimits, deadline: float,
) -> "pl.Series":
    lookup = _filter_ids(nodes, key, ids).select(key)
    found = _bounded_scan(
        lookup, min(len(ids), limits.max_nodes), "max_nodes or duplicate identities in node lookup", limits, deadline,
    )[key]
    if found.n_unique() != len(found):
        raise ValueError("Parquet hop requires unique node identities")
    return found


def _validate_keys(
    nodes: "pl.Schema", edges: "pl.Schema", seeds: "pl.Schema", node: str, src: str, dst: str, edge: str,
) -> None:
    import polars as pl

    dtype = nodes.get(node)
    if dtype not in (pl.Int32, pl.Int64, pl.UInt32, pl.UInt64) or (
        edges.get(src) != dtype or edges.get(dst) != dtype or seeds.get(node) != dtype
    ):
        raise ValueError("Parquet hop requires matching Int32, Int64, UInt32 or UInt64 node, endpoint and seed columns")
    if edges.get(edge) not in (pl.Int32, pl.Int64, pl.UInt32, pl.UInt64):
        raise ValueError("Parquet hop requires an Int32, Int64, UInt32 or UInt64 edge identity column")


def _last_key_rows(
    edges: "pl.LazyFrame", src: str, sources: "pl.Series", stop: int, limits: HopLimits, deadline: float,
) -> Optional["pl.DataFrame"]:
    from graphistry.compute.gfql.lazy import collect_cpu

    _check_running(limits, deadline)
    rows = collect_cpu(_filter_ids(edges, src, sources, sparse=True).limit(stop))
    _check_running(limits, deadline)
    # A full prefix may omit a duplicate ID. Retry the ordinary frontier scan in that case.
    return rows if rows.height < stop else None


def _visit(
    nodes: "pl.LazyFrame", edges: "pl.LazyFrame", keys: tuple[str, str, str, str], edge_dtype: "pl.DataType",
    seeds: "pl.Series", hops: int, limits: HopLimits, deadline: float,
    stop: int = 0,
) -> tuple["pl.Series", "pl.Series", "pl.Series", Optional["pl.DataFrame"]]:
    import polars as pl

    node, src, dst, edge = keys
    visited = seeds.clear()
    sources = seeds.clear()
    frontier = _lookup_nodes(nodes, node, seeds, limits, deadline) if len(seeds) else seeds
    edge_ids = pl.Series(edge, [], dtype=edge_dtype)
    key_rows = None
    for step in range(hops):
        if frontier.is_empty():
            break
        sources = pl.concat([sources, frontier])
        if step + 1 == hops and stop > len(edge_ids) + 1:
            # Prior matches cannot rejoin the frontier, so n scan rows need at most 2*n - len(edge_ids) slots.
            probe = min(limits.max_edges + 1, stop + len(edge_ids) // 2)
            key_rows = _last_key_rows(edges, src, sources, probe, limits, deadline)
        if key_rows is None:
            candidates = _bounded_scan(
                _filter_ids(edges, src, frontier, sparse=True).filter(pl.col(dst).is_not_null()).select(src, dst, edge),
                limits.max_edges, "max_edges in frontier scan", limits, deadline,
            )
        else:
            candidates = key_rows.filter(is_in_ids(pl.col(src), frontier)) if step else key_rows
            if candidates[dst].null_count():
                key_rows = None
                candidates = candidates.filter(pl.col(dst).is_not_null())
            _check_running(limits, deadline)
        if candidates.is_empty():
            break
        targets = candidates[dst].unique()
        destinations = _lookup_nodes(nodes, node, targets, limits, deadline)
        if len(destinations) == len(targets):
            matches = candidates
        else:
            # A known dangling row prevents an exact return, including on later steps.
            stop = 0
            key_rows = None
            matches = candidates.filter(is_in_ids(pl.col(dst), destinations))
        if len(edge_ids) + matches.height > limits.max_edges:
            raise HopLimitError("Parquet hop exceeded max_edges")
        edge_ids = pl.concat([edge_ids, matches[edge]])
        if step == 0:
            # Isolated and missing seeds are absent from the default hop output.
            visited = matches[src].unique()
        frontier = destinations.filter(~destinations.is_in(id_set(visited)))
        if len(visited) + len(frontier) > limits.max_nodes:
            raise HopLimitError("Parquet hop exceeded max_nodes")
        visited = pl.concat([visited, frontier])
        del candidates, matches
    if edge_ids.null_count() or edge_ids.n_unique() != len(edge_ids):
        raise ValueError("Parquet hop requires unique non-null edge identities")
    # Each unique selected ID has a row in this scan. Any extra row could hide a duplicate.
    if key_rows is not None and key_rows.height != len(edge_ids):
        key_rows = None
    return visited, sources, edge_ids, key_rows


def _use_scalar_edge_ids(
    nodes: "pl.Schema", edges: "pl.Schema", node_count: int, edge_count: int, budget: int,
) -> bool:
    import polars as pl

    # Below 1.41 the typed-list predicate does not prune; 2.2's ordinary Series already prunes.
    version = Version(pl.__version__)
    supports_typed_list_pruning = Version("1.41.0") <= version < Version("2.2.0")
    if not supports_typed_list_pruning or not 1 < edge_count <= _MAX_SPARSE_FRONTIER:
        return False
    # Budget for 16 data bytes and one validity byte per cell regardless of reader chunk boundaries.
    cells = node_count * len(nodes) + edge_count * len(edges)
    return 17 * cells <= budget and all(
        dtype.is_integer() or dtype.is_float() or dtype == pl.Boolean
        for schema in (nodes, edges) for dtype in schema.dtypes()
    )


def _rehydrate(
    source: "pl.LazyFrame", schema: "pl.Schema", key: str, ids: "pl.Series",
    limits: HopLimits, deadline: float, scalar_ids: bool = False,
) -> "pl.DataFrame":
    import polars as pl

    if ids.is_empty():
        return pl.DataFrame(schema=schema)
    if scalar_ids and not pl.col(key).meta.has_multiple_outputs():
        plan = source.filter(pl.col(key).is_in(pl.lit(ids.to_list(), dtype=pl.List(ids.dtype))))
    else:
        plan = _filter_ids(source, key, ids)
    result = _bounded_scan(plan, len(ids), "rehydration rows", limits, deadline)
    if result.height != len(ids) or result[key].n_unique() != len(ids):
        raise ValueError(f"Parquet hop requires stable, unique identities in {key!r}")
    cleaned = _pl_nan_to_null(result)
    if not isinstance(cleaned, pl.DataFrame):  # pragma: no cover - eager frame in, eager frame out
        raise TypeError(f"Parquet hop rehydration expected a polars DataFrame, got {type(cleaned).__name__}")
    return cleaned


def hop_parquet(
    g: Plottable, seeds: Optional[DataFrameT], hops: Optional[int], limits: HopLimits,
) -> Plottable:
    from graphistry.compute.gfql.lazy import CollectProfile, collect_profile_mode

    with collect_profile_mode(CollectProfile.OUT_OF_CORE):
        return _hop_parquet_in_scope(g, seeds, hops, limits)


def _hop_parquet_in_scope(
    g: Plottable, seeds: Optional[DataFrameT], hops: Optional[int], limits: HopLimits,
) -> Plottable:
    try:
        import polars as pl
    except ImportError as exc:
        raise ImportError('hop(limits=...) requires Polars. Install it with pip install "graphistry[polars]".') from exc

    deadline = monotonic() + limits.timeout_seconds
    _check_running(limits, deadline)
    if Version(pl.__version__) < Version("1.29.0"):
        raise NotImplementedError("Parquet hop requires Polars 1.29 or newer")
    if type(hops) is not int or hops < 1:
        raise NotImplementedError("Parquet hop requires a positive finite hops value")
    if hops > limits.max_hops:
        raise HopLimitError("Parquet hop exceeded max_hops")
    if not isinstance(seeds, pl.DataFrame):
        raise NotImplementedError("Parquet hop requires explicit seeds as a Polars DataFrame")
    if seeds.height > limits.max_nodes:
        raise HopLimitError("Parquet hop seeds exceeded max_nodes")

    nodes, edges = g._nodes, g._edges
    node, src, dst, edge = g._node, g._source, g._destination, g._edge
    if not isinstance(nodes, pl.LazyFrame) or not isinstance(edges, pl.LazyFrame):
        raise NotImplementedError("Parquet hop requires lazy node and edge scans")
    if node is None or src is None or dst is None or edge is None or len({src, dst, edge}) != 3:
        raise ValueError("Parquet hop requires node, source, destination and distinct edge bindings")

    # Reserve one row for the overflow probe in the Polars slice.
    max_slice = (1 << 32) - 1 if pl.get_index_type() == pl.UInt32 else (1 << 63) - 1
    if max(limits.max_nodes, limits.max_edges) >= max_slice:
        raise ValueError(f"Parquet hop max_nodes and max_edges must be below {max_slice}")

    node_schema = nodes.collect_schema()
    _check_running(limits, deadline)
    edge_schema = edges.collect_schema()
    _check_running(limits, deadline)
    _validate_keys(node_schema, edge_schema, seeds.schema, node, src, dst, edge)
    stop = row_bytes = 0
    if len(edge_schema) == 3 and not any(pl.col(k).meta.has_multiple_outputs() for k in (src, dst, edge)):
        # Reserve two row sets with one validity byte per value, even for single-row chunks.
        row_bytes = sum(5 if dt in (pl.Int32, pl.UInt32) else 9 for dt in edge_schema.dtypes())
        stop = min(limits.max_edges + 1, limits.max_result_bytes // (2 * row_bytes))
    node_ids, sources, edge_ids, key_rows = _visit(
        nodes, edges, (node, src, dst, edge), edge_schema[edge], seeds[node].drop_nulls().unique(), hops, limits, deadline,
        stop,
    )

    def read_edges() -> "pl.DataFrame":
        scalar = _use_scalar_edge_ids(node_schema, edge_schema, len(node_ids), len(edge_ids), limits.max_result_bytes)
        traversed = _filter_ids(edges, src, sources, sparse=True)
        return _rehydrate(traversed, edge_schema, edge, edge_ids, limits, deadline, scalar)

    reused = key_rows is not None
    out_edges = key_rows if key_rows is not None else read_edges()
    del key_rows
    edge_bytes = out_edges.estimated_size()
    if edge_bytes > limits.max_result_bytes:
        raise HopLimitError("Parquet hop exceeded max_result_bytes in edge rehydration")
    out_nodes = _rehydrate(nodes, node_schema, node, node_ids, limits, deadline)
    node_bytes = out_nodes.estimated_size()
    # A different scan can change chunk boundaries and validity bitmap sizes.
    if reused and node_bytes + row_bytes * len(edge_ids) > limits.max_result_bytes:
        del out_edges
        out_edges = read_edges()
        edge_bytes = out_edges.estimated_size()
    if edge_bytes + node_bytes > limits.max_result_bytes:
        raise HopLimitError("Parquet hop exceeded max_result_bytes in node rehydration")
    _check_running(limits, deadline)
    result = g.nodes(out_nodes, node).edges(out_edges, src, dst, edge=edge)
    _check_running(limits, deadline)
    return result
