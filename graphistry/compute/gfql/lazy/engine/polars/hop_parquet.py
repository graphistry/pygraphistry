"""Bounded forward hop over caller-supplied immutable local Parquet scans."""

from __future__ import annotations

from concurrent.futures import CancelledError
from dataclasses import dataclass, field
from functools import reduce
from operator import or_
from time import monotonic
from typing import TYPE_CHECKING, Optional

from packaging.version import Version

from graphistry.Plottable import Plottable
from graphistry.compute.gfql.hop_limits import HopLimitError, HopLimits
from graphistry.compute.typing import DataFrameT
from graphistry.compute.util.generate_safe_column_name import generate_safe_column_name_from

from .membership import id_set, is_in_ids
from .nan_clean import _pl_nan_to_null
from .parquet_source import _bound_parquet, _EdgeCertificate, _scan_files

if TYPE_CHECKING:
    import polars as pl


def _check_running(limits: HopLimits, deadline: float) -> None:
    if limits.cancel_event is not None and limits.cancel_event.is_set():
        raise CancelledError("Parquet hop cancelled")
    if monotonic() >= deadline:
        raise HopLimitError("Parquet hop exceeded timeout_seconds")


def _collect_rows(
    plan: "pl.LazyFrame", rows: int, limits: HopLimits, deadline: float,
) -> "pl.DataFrame":
    from graphistry.compute.gfql.lazy import collect_cpu

    _check_running(limits, deadline)
    result = collect_cpu(plan.limit(rows))
    _check_running(limits, deadline)
    return result


def _bounded_scan(
    plan: "pl.LazyFrame", rows: int, limit_name: str, limits: HopLimits, deadline: float,
) -> "pl.DataFrame":
    result = _collect_rows(plan, rows + 1, limits, deadline)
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


# Keep one comparison per ID within the tested sparse frontier sizes.
_MAX_SPARSE_FRONTIER = 16
_SPARSE_FRONTIER_POLARS_FLOOR = Version("2.1.0")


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


def _lookup_nodes(
    nodes: "pl.LazyFrame", key: str, ids: "pl.Series", limits: HopLimits, deadline: float,
) -> "pl.Series":
    lookup = nodes.filter(_scan_membership(key, ids)).select(key)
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


@dataclass
class _EdgeRetention:
    scan: "pl.LazyFrame"
    ordinal: str
    remaining_rows: int
    parts: list["pl.DataFrame"] = field(default_factory=list)

    def candidates(self, predicate: "pl.Expr", limits: HopLimits, deadline: float) -> Optional["pl.DataFrame"]:
        import polars as pl

        stop = min(limits.max_edges + 1, self.remaining_rows)
        if stop > 1:
            try:
                wide = _collect_rows(self.scan.filter(predicate), stop, limits, deadline)
            except pl.exceptions.ComputeError:
                wide = None
            if wide is not None:
                if wide.height > limits.max_edges:
                    raise HopLimitError("Parquet hop exceeded max_edges in frontier scan")
                if wide.height < stop:
                    return wide
        self.parts.clear()
        self.remaining_rows = 0
        return None

    def finish(self, schema: "pl.Schema", limits: HopLimits, deadline: float) -> "pl.DataFrame":
        import polars as pl

        if not self.parts:
            return pl.DataFrame(schema=schema)
        _check_running(limits, deadline)
        ordered = pl.concat(self.parts, rechunk=False).sort(self.ordinal).drop(self.ordinal)
        self.parts.clear()
        _check_running(limits, deadline)
        cleaned = _pl_nan_to_null(ordered)
        assert isinstance(cleaned, pl.DataFrame)
        return cleaned


def _edge_retention(
    certificate: _EdgeCertificate, schema: "pl.Schema", max_ordinal: int, limits: HopLimits,
) -> Optional[_EdgeRetention]:
    import polars as pl

    if certificate.schema != tuple(schema.items()):
        raise ValueError("Parquet edge schema does not match the prepared edge certificate")
    if certificate.edge_rows >= max_ordinal:
        return None
    budget = min(limits.max_result_bytes, 256 << 20)
    # Older readers can fetch every projected property even for a handful of hits.
    if pl.__version__ != "2.1.0" and certificate.unclustered_property_bytes > budget:
        return None
    indexed_row = certificate.row_bytes + 8
    candidate_and_matched = 2 * indexed_row + 2
    concat_and_sorted = 2 * indexed_row + 2 * 8
    # The reader can decode whole row groups before applying the filter and slice.
    decode_rows = min(certificate.edge_rows, certificate.largest_group_rows * pl.thread_pool_size())
    workspace = budget - decode_rows * indexed_row
    capacity = workspace // (candidate_and_matched + concat_and_sorted)
    if capacity < 2:
        return None
    ordinal = generate_safe_column_name_from("parquet_row", schema.names())
    scan = _scan_files(certificate.read.edge_files, ordinal)
    return _EdgeRetention(scan, ordinal, capacity)


def _visit(
    nodes: "pl.LazyFrame", edges: "pl.LazyFrame", keys: tuple[str, str, str, str], edge_dtype: "pl.DataType",
    seeds: "pl.Series", hops: int, limits: HopLimits, deadline: float, retention: Optional[_EdgeRetention] = None,
) -> tuple["pl.Series", "pl.Series"]:
    import polars as pl

    node, src, dst, edge = keys
    visited = seeds.clear()
    frontier = _lookup_nodes(nodes, node, seeds, limits, deadline) if len(seeds) else seeds
    edge_ids = pl.Series(edge, [], dtype=edge_dtype)
    for step in range(hops):
        if frontier.is_empty():
            break
        predicate = _frontier_predicate(src, frontier) & pl.col(dst).is_not_null()
        candidates = retention.candidates(predicate, limits, deadline) if retention is not None else None
        if candidates is None:
            retention = None
            candidates = _bounded_scan(edges.filter(predicate).select(src, dst, edge),
                                       limits.max_edges, "max_edges in frontier scan", limits, deadline)
        if candidates.is_empty():
            break
        destinations = _lookup_nodes(nodes, node, candidates[dst].unique(), limits, deadline)
        matches = candidates.filter(is_in_ids(pl.col(dst), destinations))
        if len(edge_ids) + matches.height > limits.max_edges:
            raise HopLimitError("Parquet hop exceeded max_edges")
        edge_ids = pl.concat([edge_ids, matches[edge]])
        if retention is not None and matches.height:
            retention.parts.append(matches)
            retention.remaining_rows -= candidates.height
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
    return visited, edge_ids


def _rehydrate(
    source: "pl.LazyFrame", schema: "pl.Schema", key: str, ids: "pl.Series",
    limits: HopLimits, deadline: float,
) -> "pl.DataFrame":
    import polars as pl

    if ids.is_empty():
        return pl.DataFrame(schema=schema)
    result = _bounded_scan(source.filter(_scan_membership(key, ids)), len(ids), "rehydration rows", limits, deadline)
    if result.height != len(ids) or result[key].n_unique() != len(ids):
        raise ValueError(f"Parquet hop requires stable, unique identities in {key!r}")
    cleaned = _pl_nan_to_null(result)
    assert isinstance(cleaned, pl.DataFrame)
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

    bound = _bound_parquet(g)
    certificate = bound.certificate if bound is not None else None
    if certificate is not None:
        certificate.check_source()
        _check_running(limits, deadline)
    node_schema = nodes.collect_schema()
    _check_running(limits, deadline)
    edge_schema = edges.collect_schema()
    _check_running(limits, deadline)
    _validate_keys(node_schema, edge_schema, seeds.schema, node, src, dst, edge)
    retention = _edge_retention(certificate, edge_schema, max_slice, limits) if certificate is not None else None
    try:
        node_ids, edge_ids = _visit(
            nodes, edges, (node, src, dst, edge), edge_schema[edge], seeds[node].drop_nulls().unique(), hops, limits,
            deadline, retention,
        )
        retained = retention is not None and retention.remaining_rows > 0
        if retention is not None and retained:
            out_edges = retention.finish(edge_schema, limits, deadline)
        else:
            out_edges = _rehydrate(edges, edge_schema, edge, edge_ids, limits, deadline)
    finally:
        if retention is not None:
            retention.parts.clear()
    edge_bytes = out_edges.estimated_size()
    if edge_bytes > limits.max_result_bytes:
        raise HopLimitError("Parquet hop exceeded max_result_bytes in edge rehydration")
    out_nodes = _rehydrate(nodes, node_schema, node, node_ids, limits, deadline)
    node_bytes = out_nodes.estimated_size()
    # Native chunk layout can affect estimated_size() at the result byte boundary.
    if retained and certificate is not None and node_bytes + out_edges.height * certificate.row_bytes > limits.max_result_bytes:
        del out_edges
        out_edges = _rehydrate(edges, edge_schema, edge, edge_ids, limits, deadline)
        edge_bytes = out_edges.estimated_size()
    if edge_bytes + node_bytes > limits.max_result_bytes:
        raise HopLimitError("Parquet hop exceeded max_result_bytes in node rehydration")
    _check_running(limits, deadline)
    result = g.nodes(out_nodes, node).edges(out_edges, src, dst, edge=edge)
    if certificate is not None:
        certificate.check_source()
    _check_running(limits, deadline)
    return result
