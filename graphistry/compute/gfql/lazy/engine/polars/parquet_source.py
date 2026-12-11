"""Private reader for explicitly ordered local Parquet files."""

from __future__ import annotations

from dataclasses import dataclass
from os import getpid, stat_result
from pathlib import Path
from stat import S_ISREG
from typing import NoReturn, Optional, Tuple, TYPE_CHECKING

from graphistry.Plottable import Plottable

if TYPE_CHECKING:
    import polars as pl
    from collections.abc import Iterator
    from pyarrow import RecordBatch
    from pyarrow.parquet import ParquetFile


_FileStamp = Tuple[int, int, int, int, int]
_BATCH_ROWS = 65_536
_BATCH_BYTES = 8 << 20
_UNORDERED_ID_BYTES = 64 << 20


@dataclass(frozen=True)
class _ParquetRead:
    node_files: tuple[Path, ...]
    edge_files: tuple[Path, ...]
    node: str
    source: str
    destination: str
    edge: str
    revision: Optional[tuple[str, str]] = None

    def __post_init__(self) -> None:
        if not self.node_files or not self.edge_files:
            raise ValueError("Parquet hop requires ordered node and edge file lists")
        if not all(self.bindings) or len({self.source, self.destination, self.edge}) != 3:
            raise ValueError("Parquet hop requires node, source, destination and distinct edge bindings")
        if self.revision is not None and (
            len(self.revision) != 2 or not all(isinstance(value, str) and value for value in self.revision)
        ):
            raise ValueError("Parquet source revision requires a dataset name and version")
        object.__setattr__(self, "node_files", tuple(path.absolute() for path in self.node_files))
        object.__setattr__(self, "edge_files", tuple(path.absolute() for path in self.edge_files))
        if self.revision is not None:
            object.__setattr__(self, "revision", tuple(self.revision))

    @property
    def bindings(self) -> tuple[str, str, str, str]:
        return self.node, self.source, self.destination, self.edge

    def same_source(self, other: _ParquetRead) -> bool:
        return self is other or (
            self.bindings == other.bindings and self.revision == other.revision
            and tuple(map(str, self.node_files)) == tuple(map(str, other.node_files))
            and tuple(map(str, self.edge_files)) == tuple(map(str, other.edge_files))
        )


def _scan_files(files: tuple[Path, ...], ordinal: Optional[str] = None) -> "pl.LazyFrame":
    import polars as pl

    return pl.scan_parquet(list(files), glob=False, hive_partitioning=False, use_statistics=True, row_index_name=ordinal)


def _regular_file_stat(path: Path) -> stat_result:
    info = path.stat()
    if not S_ISREG(info.st_mode):
        raise ValueError(f"Expected a regular local Parquet file at {path}")
    return info


def _file_stamps(read: _ParquetRead) -> tuple[_FileStamp, ...]:
    return tuple(
        (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        for info in map(_regular_file_stat, (*read.node_files, *read.edge_files))
    )


def _fixed_row_bytes(schema: "pl.Schema") -> int:
    import polars as pl

    widths = {
        pl.Boolean: 1, pl.Int8: 1, pl.UInt8: 1, pl.Int16: 2, pl.UInt16: 2,
        pl.Int32: 4, pl.UInt32: 4, pl.Float32: 4, pl.Int64: 8, pl.UInt64: 8, pl.Float64: 8,
    }
    return sum(widths[dtype] + 1 for dtype in schema.dtypes())


def _checked_group_batches(
    parquet: "ParquetFile", group: int, keys: tuple[int, int, int], batch_rows: int,
) -> "Iterator[RecordBatch]":
    import pyarrow.compute as pc

    metadata = parquet.metadata.row_group(group)
    chunks = [metadata.column(i) for i in keys]
    if any(chunk.has_column_index for chunk in chunks):
        raise ValueError("Parquet edge preparation does not support page indexes on identity or endpoint columns")
    statistics = [chunk.statistics for chunk in chunks]
    nulls = [0] * len(keys)
    rows = 0
    for batch in parquet.iter_batches(row_groups=[group], batch_size=batch_rows, use_threads=False):
        rows += batch.num_rows
        for index, (key, stats) in enumerate(zip(keys, statistics)):
            if stats is None:
                continue
            array = batch.column(key)
            nulls[index] += array.null_count
            if stats.has_min_max and array.null_count < len(array):
                bounds = pc.min_max(array).as_py()
                if bounds["min"] < stats.min or bounds["max"] > stats.max:
                    raise ValueError("Parquet edge row-group statistics exclude decoded endpoint or identity values")
        yield batch
    if rows != metadata.num_rows or any(
        stats is not None and stats.has_null_count and stats.null_count != count
        for stats, count in zip(statistics, nulls)
    ):
        raise ValueError("Parquet edge row-group counts disagree with decoded rows")


def _verify_edge_files(read: _ParquetRead, schema: "pl.Schema", batch_rows: int) -> tuple[int, int, bool]:
    import numpy as np
    import polars as pl
    import pyarrow as pa
    import pyarrow.parquet as pq

    dtype = schema[read.edge]
    ids_type = {pl.Int32: np.int32, pl.UInt32: np.uint32, pl.Int64: np.int64, pl.UInt64: np.uint64}[dtype]
    rows = sum(pq.read_metadata(path).num_rows for path in read.edge_files)
    ids = np.empty(rows, dtype=ids_type) if rows * np.dtype(ids_type).itemsize <= _UNORDERED_ID_BYTES else None
    key_indices = (schema.names().index(read.source), schema.names().index(read.destination),
                   schema.names().index(read.edge))
    offset = 0
    largest_group_rows = 0
    source_ranges_ordered = True
    previous_source_max: Optional[int] = None
    previous = None
    for path in read.edge_files:
        with pq.ParquetFile(path, memory_map=True) as parquet:
            empty = pl.from_arrow(pa.Table.from_batches([], schema=parquet.schema_arrow))
            if empty.schema != schema or empty.columns != schema.names():
                raise ValueError("Parquet edge files require identical ordered schemas")
            for group in range(parquet.num_row_groups):
                metadata = parquet.metadata.row_group(group)
                largest_group_rows = max(largest_group_rows, metadata.num_rows)
                if len(schema) > len(key_indices) and source_ranges_ordered and metadata.num_rows:
                    bounds = metadata.column(key_indices[0]).statistics
                    if bounds is None or not bounds.has_min_max:
                        source_ranges_ordered = False
                    else:
                        source_ranges_ordered = previous_source_max is None or previous_source_max <= bounds.min
                        previous_source_max = bounds.max
                for batch in _checked_group_batches(parquet, group, key_indices, batch_rows):
                    if not batch.num_rows:
                        continue
                    identity = batch.column(key_indices[-1])
                    if identity.null_count:
                        raise ValueError("Parquet edge preparation requires non-null edge identities")
                    values = identity.to_numpy()
                    end = offset + len(values)
                    if end > rows:
                        raise ValueError("Parquet edge row counts changed during preparation")
                    if ids is not None:
                        ids[offset:end] = values
                    elif ((previous is not None and int(values[0]) <= previous)
                          or np.any(values[1:] <= values[:-1])):
                        raise ValueError("Large Parquet edge sources require strictly increasing edge identities")
                    previous = int(values[-1])
                    offset = end
    if offset != rows:
        raise ValueError("Parquet edge row counts changed during preparation")
    if ids is not None:
        ids.sort()
        if np.any(ids[1:] == ids[:-1]):
            raise ValueError("Parquet edge preparation requires unique edge identities")
    return rows, largest_group_rows, source_ranges_ordered


@dataclass(frozen=True, init=False)
class _EdgeCertificate:
    """In-process proof from a full decode of a stable, well-formed local Parquet source.

    Keep the ordered files and their contents stable during preparation and every hop.
    File stamps detect ordinary changes. They confer neither immutable ownership nor
    protection against a writer. The optional revision identifies caller-defined data.
    """

    read: _ParquetRead
    owner_pid: int
    stamps: tuple[_FileStamp, ...]
    schema: tuple[tuple[str, "pl.DataType"], ...]
    edge_rows: int
    largest_group_rows: int
    unclustered_property_bytes: int
    row_bytes: int

    def __init__(self, read: _ParquetRead) -> None:
        import polars as pl
        import pyarrow as pa
        from packaging.version import Version

        if Version(pa.__version__) < Version("14.0.1"):
            raise NotImplementedError("Parquet edge preparation requires PyArrow 14.0.1 or newer")

        stamps = _file_stamps(read)
        schema = _scan_files(read.edge_files).collect_schema()
        keys = (read.source, read.destination, read.edge)
        if any(pl.col(key).meta.has_multiple_outputs() for key in keys):
            raise ValueError("Parquet edge preparation requires literal topology and identity bindings")
        integer_keys = (pl.Int32, pl.Int64, pl.UInt32, pl.UInt64)
        if any(schema.get(key) not in integer_keys for key in keys):
            raise ValueError("Parquet edge preparation requires integer topology and identity columns")
        try:
            row_bytes = _fixed_row_bytes(schema)
        except KeyError as exc:
            raise ValueError("Parquet edge preparation requires fixed-width primitive edge columns") from exc
        batch_rows = min(_BATCH_ROWS, _BATCH_BYTES // row_bytes)
        if batch_rows == 0:
            raise ValueError("Parquet edge row exceeds the preparation batch allowance")
        edge_rows, largest_group_rows, source_ranges_ordered = _verify_edge_files(read, schema, batch_rows)
        property_bytes = 0
        if not source_ranges_ordered:
            properties = pl.Schema({key: dtype for key, dtype in schema.items() if key not in keys})
            property_bytes = edge_rows * _fixed_row_bytes(properties)
        if _file_stamps(read) != stamps:
            raise ValueError("Parquet source changed during edge preparation")
        object.__setattr__(self, "read", read)
        object.__setattr__(self, "owner_pid", getpid())
        object.__setattr__(self, "stamps", stamps)
        object.__setattr__(self, "schema", tuple(schema.items()))
        object.__setattr__(self, "edge_rows", edge_rows)
        object.__setattr__(self, "largest_group_rows", largest_group_rows)
        object.__setattr__(self, "unclustered_property_bytes", property_bytes)
        object.__setattr__(self, "row_bytes", row_bytes)

    def __getstate__(self) -> NoReturn:
        raise TypeError("Parquet edge certificates are local to the preparing process")

    def check_source(self) -> None:
        if getpid() != self.owner_pid:
            raise ValueError("Parquet edge certificate belongs to another process")
        if _file_stamps(self.read) != self.stamps:
            raise ValueError("Parquet source does not match the prepared edge certificate")


@dataclass(frozen=True)
class _BoundParquetRead:
    read: _ParquetRead
    nodes: "pl.LazyFrame"
    edges: "pl.LazyFrame"
    certificate: Optional[_EdgeCertificate]

    def __reduce__(self) -> tuple[type[_BoundParquetRead], tuple[_ParquetRead, pl.LazyFrame, pl.LazyFrame, None]]:
        return type(self), (self.read, self.nodes, self.edges, None)

    def matches(self, graph: Plottable) -> bool:
        return (
            self.nodes is graph._nodes and self.edges is graph._edges
            and self.read.bindings == (graph._node, graph._source, graph._destination, graph._edge)
        )


def _bind_parquet(graph: Plottable, read: _ParquetRead, certificate: Optional[_EdgeCertificate] = None) -> Plottable:
    from graphistry.PlotterBase import PlotterBase

    if certificate is not None and (type(certificate) is not _EdgeCertificate or not certificate.read.same_source(read)):
        raise ValueError("Parquet edge certificate must be prepared for this ordered source and bindings")
    for path in (*read.node_files, *read.edge_files):
        _regular_file_stat(path)
    nodes, edges = _scan_files(read.node_files), _scan_files(read.edge_files)
    bound = graph.nodes(nodes, read.node).edges(edges, read.source, read.destination, read.edge)
    if not isinstance(bound, PlotterBase):
        raise TypeError("Declarative Parquet reads require a Graphistry plotter")
    bound._gfql_parquet_read = _BoundParquetRead(read, nodes, edges, certificate)
    return bound


def _bound_parquet(graph: Plottable) -> Optional[_BoundParquetRead]:
    from graphistry.PlotterBase import PlotterBase

    if isinstance(graph, PlotterBase):
        bound = graph._gfql_parquet_read
        if bound is not None and bound.matches(graph):
            return bound
    return None
