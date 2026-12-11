import os
from dataclasses import replace
from pathlib import Path
from threading import Event

import pytest

import graphistry
from graphistry.compute.gfql.hop_limits import HopLimitError, HopLimits

pl = pytest.importorskip("polars", minversion="1.29")


def _write_edges(frame, file, **kwargs):
    import pyarrow.parquet as pq

    pq.write_table(frame.to_arrow(), file, **kwargs)


@pytest.fixture
def ordered_source(tmp_path):
    from graphistry.compute.gfql.lazy.engine.polars.parquet_source import _ParquetRead

    node_files = (tmp_path / "z-nodes.parquet", tmp_path / "a-nodes.parquet")
    edge_files = (tmp_path / "z-edges.parquet", tmp_path / "a-edges.parquet")
    pl.DataFrame({"key": [2, 0], "alternate": [2, 0], "node name": ["two", "zero"]}).write_parquet(node_files[0])
    pl.DataFrame({"key": [1, 3], "alternate": [1, 3], "node name": ["one", "three"]}).write_parquet(node_files[1])
    _write_edges(pl.DataFrame({"key": [70, 30, 62], "left key": [1, 0, 2], "right.key": [2, 1, 3]}), edge_files[0])
    _write_edges(pl.DataFrame({"key": [60, 10, 21], "left key": [0, 0, 2], "right.key": [0, 1, 99]}), edge_files[1])
    return _ParquetRead(node_files, edge_files, "key", "left key", "right.key", "key", ("example", "v1"))


def _ordinary(read):
    return graphistry.nodes(pl.scan_parquet(list(read.node_files)), read.node).edges(
        pl.scan_parquet(list(read.edge_files)), read.source, read.destination, read.edge,
    )


def _hop(graph, seed_ids=(0,), **options):
    node = graph._node
    seeds = pl.Series(node, seed_ids, dtype=pl.Int64).to_frame()
    result = graph.hop(seeds, hops=options.pop("hops", 2), limits=options.pop("limits", HopLimits()), **options)
    assert isinstance(result._nodes, pl.DataFrame) and isinstance(result._edges, pl.DataFrame)
    return result


@pytest.mark.parametrize("seeds, nodes, edges", [
    ((0, 0, None, 8), [2, 0, 1], [70, 30, 60, 10]),
    ((3, None, 8), [], []),
    ((), [], []),
])
def test_declarative_reader_matches_bounded_hop(ordered_source, seeds, nodes, edges):
    from polars.testing import assert_frame_equal
    from graphistry.compute.gfql.lazy.engine.polars.parquet_source import _bind_parquet, _bound_parquet

    before = graphistry.bind()
    declared = _bind_parquet(before, ordered_source)
    assert before._nodes is None and before._edges is None
    assert _bound_parquet(declared).read == ordered_source
    actual = _hop(declared, seeds)
    expected = _hop(_ordinary(ordered_source), seeds)
    assert actual._nodes["key"].to_list() == nodes
    assert actual._edges["key"].to_list() == edges
    assert_frame_equal(actual._nodes, expected._nodes)
    assert_frame_equal(actual._edges, expected._edges)
    assert _bound_parquet(actual) is None


def test_declarative_reader_source_association_is_functional(ordered_source):
    from graphistry.compute.gfql.lazy.engine.polars.parquet_source import _bind_parquet, _bound_parquet

    graph = _bind_parquet(graphistry.bind(), ordered_source)
    sibling = graph.bind(point_title="node name")
    association = _bound_parquet(graph)
    assert association is not None and _bound_parquet(sibling) is association
    assert _bound_parquet(graph.bind(node="alternate")) is None
    assert _bound_parquet(graph.bind(source="right.key", destination="left key")) is None
    assert _bound_parquet(graph.nodes(graph._nodes.clone())) is None
    assert _bound_parquet(graph.edges(graph._edges.clone())) is None
    assert _bound_parquet(graph.nodes(graph._nodes)) is association
    assert _bound_parquet(graph.edges(graph._edges)) is association
    assert _bound_parquet(graph) is _bound_parquet(sibling) is association
    assert _hop(graph)._edges["key"].to_list() == [70, 30, 60, 10]
    assert _hop(sibling)._edges["key"].to_list() == [70, 30, 60, 10]


def test_declarative_reader_preserves_explicit_order_and_revision(ordered_source):
    from graphistry.compute.gfql.lazy.engine.polars.parquet_source import _bind_parquet

    reversed_read = replace(ordered_source, edge_files=ordered_source.edge_files[::-1], revision=("example", "v2"))
    graph = _bind_parquet(graphistry.bind(), reversed_read)
    assert _hop(graph)._edges["key"].to_list() == [60, 10, 70, 30]
    assert ordered_source.revision == ("example", "v1")


@pytest.mark.skipif(os.name == "nt", reason="POSIX FIFOs are unavailable on Windows")
def test_declared_reader_rejects_fifo_before_native_access(ordered_source, monkeypatch):
    from graphistry.compute.gfql.lazy.engine.polars.parquet_source import _bind_parquet

    fifo = ordered_source.edge_files[0].with_name("pipe.parquet")
    os.mkfifo(fifo)

    def unexpected(*args, **kwargs):
        pytest.fail("A nonregular file must not reach the native reader")

    monkeypatch.setattr(pl, "scan_parquet", unexpected)
    with pytest.raises(ValueError):
        _bind_parquet(graphistry.bind(), replace(ordered_source, edge_files=(fifo,)))


@pytest.mark.parametrize("version", ["12.0.1", "13.0.0", "14.0.0"])
def test_older_pyarrow_declines_only_certificate_preparation(ordered_source, monkeypatch, version):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from graphistry.compute.gfql.lazy.engine.polars.parquet_source import _bind_parquet, _EdgeCertificate

    def unexpected(*args, **kwargs):
        pytest.fail("Preparation must reject unsupported PyArrow before reading Parquet metadata")

    monkeypatch.setattr(pa, "__version__", version)
    monkeypatch.setattr(pq, "read_metadata", unexpected)
    with pytest.raises(NotImplementedError):
        _EdgeCertificate(ordered_source)
    for graph in (_ordinary(ordered_source), _bind_parquet(graphistry.bind(), ordered_source)):
        assert _hop(graph)._edges["key"].to_list() == [70, 30, 60, 10]


def test_certificate_requires_exact_ordered_source_and_trusted_preparation(ordered_source, certify):
    from graphistry.compute.gfql.lazy.engine.polars.parquet_source import _bind_parquet, _bound_parquet

    certificate = certify(ordered_source)
    graph = _bind_parquet(graphistry.bind(), ordered_source, certificate)
    assert _bound_parquet(graph).certificate is certificate
    assert _hop(graph)._edges["key"].to_list() == [70, 30, 60, 10]
    for other in (
        replace(ordered_source, edge_files=ordered_source.edge_files[::-1]),
        replace(ordered_source, node_files=ordered_source.node_files[::-1]),
        replace(ordered_source, source=ordered_source.destination, destination=ordered_source.source),
        replace(ordered_source, revision=("example", "v2")),
    ):
        with pytest.raises(ValueError):
            _bind_parquet(graphistry.bind(), other, certificate)
    with pytest.raises(ValueError):
        _bind_parquet(graphistry.bind(), ordered_source, {"read": ordered_source, "unique": True})


def test_duplicate_id_outside_frontier_still_fails_rehydration(tmp_path, certify):
    from graphistry.compute.gfql.lazy.engine.polars.parquet_source import _bind_parquet, _ParquetRead

    nodes, first, second = (tmp_path / name for name in ("n.parquet", "z.parquet", "a.parquet"))
    pl.DataFrame({"id": [0, 1, 2, 3]}).write_parquet(nodes)
    _write_edges(pl.DataFrame({"src": [0], "dst": [1], "eid": [8]}), first)
    _write_edges(pl.DataFrame({"src": [2], "dst": [3], "eid": [8]}), second)
    read = _ParquetRead((nodes,), (first, second), "id", "src", "dst", "eid")
    with pytest.raises(ValueError):
        certify(read)
    for graph in (_ordinary(read), _bind_parquet(graphistry.bind(), read)):
        with pytest.raises(HopLimitError):
            _hop(graph, hops=1)


def test_null_edge_id_outside_frontier_cannot_be_certified(ordered_source, certify):
    from graphistry.compute.gfql.lazy.engine.polars.parquet_source import _bind_parquet

    file = ordered_source.edge_files[1]
    edges = pl.read_parquet(file)
    _write_edges(edges.with_columns(pl.when(pl.col("key") != 21).then(pl.col("key")).alias("key")), file)
    with pytest.raises(ValueError):
        certify(ordered_source)
    assert _hop(_bind_parquet(graphistry.bind(), ordered_source))._edges["key"].to_list() == [70, 30, 60, 10]


@pytest.mark.parametrize("key", ["src", "eid"])
def test_certificate_checks_pruning_statistics_against_decoded_values(tmp_path, key, certify):
    import struct
    import pyarrow as pa
    import pyarrow.parquet as pq
    from graphistry.compute.gfql.lazy.engine.polars.parquet_source import _ParquetRead

    node_file, edge_file = tmp_path / "nodes.parquet", tmp_path / "edges.parquet"
    old, new = 123456789876543, 765432123456789
    pl.DataFrame({"id": [0, 1, old]}).write_parquet(node_file)
    table = pa.table({"src": [old if key == "src" else 0], "dst": [1], "eid": [old if key == "eid" else 2]})
    pq.write_table(table, edge_file)
    data = edge_file.read_bytes()
    footer = len(data) - 8 - struct.unpack("<I", data[-8:-4])[0]
    encoded_old, encoded_new = struct.pack("<q", old), struct.pack("<q", new)
    assert data[footer:-8].count(encoded_old) >= 2
    edge_file.write_bytes(data[:footer] + data[footer:-8].replace(encoded_old, encoded_new) + data[-8:])
    assert pq.read_table(edge_file)[key].to_pylist() == [old]
    read = _ParquetRead((node_file,), (edge_file,), "id", "src", "dst", "eid")
    with pytest.raises(ValueError):
        certify(read)


def test_certificate_decodes_fixed_width_properties_off_the_valid_traversal(tmp_path, certify):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from graphistry.compute.gfql.lazy.engine.polars.parquet_source import _bind_parquet, _ParquetRead

    node_file, edge_file = tmp_path / "nodes.parquet", tmp_path / "edges.parquet"
    pl.DataFrame({"id": [0, 1]}).write_parquet(node_file)
    pq.write_table(pa.table({"src": [0, 0], "dst": [1, 99], "eid": [7, 8], "value": [0.25, 0.5]}),
                   edge_file, row_group_size=1, compression="gzip", use_dictionary=False)
    data = edge_file.read_bytes()
    start = pq.read_metadata(edge_file).row_group(1).column(3).data_page_offset
    gzip = data.index(b"\x1f\x8b", start)
    edge_file.write_bytes(data[:gzip] + b"\x00" + data[gzip + 1:])
    read = _ParquetRead((node_file,), (edge_file,), "id", "src", "dst", "eid")
    with pytest.raises(OSError):
        certify(read)
    assert _hop(_bind_parquet(graphistry.bind(), read))._edges["value"].to_list() == [0.25]


@pytest.fixture
def certify():
    pytest.importorskip("pyarrow", minversion="14.0.1")
    from graphistry.compute.gfql.lazy.engine.polars.parquet_source import _EdgeCertificate

    return _EdgeCertificate


@pytest.fixture
def prepare_graph(certify):
    from graphistry.compute.gfql.lazy.engine.polars.parquet_source import _bind_parquet

    def prepare(read):
        return _bind_parquet(graphistry.bind(), read, certify(read))

    return prepare


def _rehydration_calls(graph, monkeypatch):
    from graphistry.compute.gfql.lazy.engine.polars import hop_parquet

    calls = []
    rehydrate = hop_parquet._rehydrate

    def record(source, *args):
        calls.append("edges" if source is graph._edges else "nodes")
        return rehydrate(source, *args)

    monkeypatch.setattr(hop_parquet, "_rehydrate", record)
    return calls


def test_eligible_ordered_edges_bypass_only_edge_rehydration(ordered_source, monkeypatch, prepare_graph):
    graph = prepare_graph(ordered_source).bind(point_title="node name")
    calls = _rehydration_calls(graph, monkeypatch)
    result = _hop(graph)
    assert result._edges["key"].to_list() == [70, 30, 60, 10]
    assert result._nodes["key"].to_list() == [2, 0, 1]
    assert calls == ["nodes"]


def test_empty_edge_files_preserve_physical_order(ordered_source, prepare_graph):
    from polars.testing import assert_frame_equal

    empty = ordered_source.edge_files[0].with_name("empty.parquet")
    _write_edges(pl.read_parquet(ordered_source.edge_files[0]).clear(), empty)
    read = replace(ordered_source, edge_files=(empty, *ordered_source.edge_files, empty))
    assert_frame_equal(_hop(prepare_graph(read))._edges, _hop(_ordinary(read))._edges)


@pytest.mark.parametrize("dtype,base", [(pl.Int32, -50), (pl.Int64, -(1 << 50)),
                                        (pl.UInt32, 1 << 31), (pl.UInt64, (1 << 63) + 32)])
@pytest.mark.parametrize("seeds,rows,vertices", [
    ((0, 0, None, 9), [0, 2, 4, 5, 7], [0, 2, 3]),
    ((4, None, 9), [], []),
    ((), [], []),
])
def test_prepared_hop_preserves_complete_typed_ordered_output(tmp_path, dtype, base, seeds, rows, vertices, prepare_graph):
    from polars.testing import assert_frame_equal
    from graphistry.compute.gfql.lazy.engine.polars.parquet_source import _ParquetRead, _bound_parquet

    def ids(*values):
        return pl.Series([base + v if v is not None else None for v in values], dtype=dtype)

    nodes = pl.DataFrame({"vertex": ids(2, 4, 0, 1), "node text": ["two", "alone", "seed", "one"]})
    edges = pl.DataFrame({
        "source key": ids(1, 0, 0, None, 0, 0, 0, 2),
        "weight": pl.Series([0.1, None, float("nan"), 0.3, None, 0.5, 0.6, 0.7], dtype=pl.Float32),
        "target.key": ids(2, 9, 1, 2, 0, 1, None, 0),
        "relation": ids(70, 30, 5, 10, 0, 21, 60, 2),
        "__gfql_parquet_row_0__": pl.Series([100, 101, None, 103, 104, 105, 106, 107], dtype=pl.UInt16),
        "flag": [None, True, False, None, True, False, True, False],
    })
    node_file = tmp_path / "n.parquet"
    edge_files = (tmp_path / "z.parquet", tmp_path / "a.parquet")
    nodes.write_parquet(node_file, row_group_size=1)
    _write_edges(edges.head(4), edge_files[0], row_group_size=1)
    _write_edges(edges.tail(4), edge_files[1], row_group_size=1)
    read = _ParquetRead((node_file,), edge_files, "vertex", "source key", "target.key", "relation")
    graph = prepare_graph(read)
    starts = ids(*seeds).alias("vertex").to_frame()
    actual = graph.hop(starts, hops=3, limits=HopLimits())
    assert _bound_parquet(actual) is None
    expected_edges = edges[rows].with_columns(pl.col("weight").fill_nan(None))
    assert_frame_equal(actual._edges, expected_edges)
    assert_frame_equal(actual._nodes, nodes[vertices])
    ordinary = _ordinary(read).hop(starts, hops=3, limits=HopLimits())
    assert_frame_equal(actual._edges, ordinary._edges)
    assert_frame_equal(actual._nodes, ordinary._nodes)


@pytest.mark.parametrize("change", ["mtime", "replace", "missing"])
def test_prepared_source_rejects_metadata_change_before_schema(ordered_source, monkeypatch, change, prepare_graph):
    graph = prepare_graph(ordered_source)
    path = ordered_source.edge_files[0]
    if change == "mtime":
        info = path.stat()
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000))
    elif change == "replace":
        replacement = path.with_name("replacement.parquet")
        replacement.write_bytes(path.read_bytes())
        replacement.replace(path)
    else:
        path.unlink()

    def unexpected(frame):
        pytest.fail("Detected stale certificate must fail before native schema access")

    monkeypatch.setattr(pl.LazyFrame, "collect_schema", unexpected)
    with pytest.raises(FileNotFoundError if change == "missing" else ValueError):
        _hop(graph)


def test_prepared_source_rejects_change_before_result_publication(ordered_source, monkeypatch, prepare_graph):
    from graphistry.compute.gfql.lazy.engine.polars import hop_parquet

    graph = prepare_graph(ordered_source)
    node_file = ordered_source.node_files[0]
    rehydrate = hop_parquet._rehydrate

    def change_after_nodes(*args):
        result = rehydrate(*args)
        info = node_file.stat()
        os.utime(node_file, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000))
        return result

    monkeypatch.setattr(hop_parquet, "_rehydrate", change_after_nodes)
    with pytest.raises(ValueError):
        _hop(graph)
    assert isinstance(graph._nodes, pl.LazyFrame) and isinstance(graph._edges, pl.LazyFrame)


def test_metadata_unavailable_rejects_preparation_only(ordered_source, monkeypatch, prepare_graph):
    from graphistry.compute.gfql.lazy.engine.polars import parquet_source

    graph = parquet_source._bind_parquet(graphistry.bind(), ordered_source)
    prepared = prepare_graph(ordered_source)

    def unavailable(read):
        raise OSError("metadata unavailable")

    monkeypatch.setattr(parquet_source, "_file_stamps", unavailable)
    with pytest.raises(OSError):
        parquet_source._EdgeCertificate(ordered_source)
    with pytest.raises(OSError):
        _hop(prepared)
    assert _hop(graph)._edges["key"].to_list() == [70, 30, 60, 10]


@pytest.mark.parametrize("fallback", ["capacity", "ordinal", "wide", "page-index"])
def test_prepared_hop_uses_ordinary_bounded_fallback(ordered_source, monkeypatch, fallback, prepare_graph):
    from polars.testing import assert_frame_equal
    from graphistry.compute.gfql.lazy.engine.polars import parquet_source
    from graphistry.compute.gfql.lazy.engine.polars import hop_parquet

    if fallback in ("wide", "page-index"):
        for file in ordered_source.edge_files:
            frame = pl.read_parquet(file)
            if fallback == "wide":
                frame = frame.with_columns(pl.lit("arbitrary variable-width text").alias("property"))
            _write_edges(frame, file, write_page_index=fallback == "page-index")
        with pytest.raises(ValueError):
            prepare_graph(ordered_source)
        graph = parquet_source._bind_parquet(graphistry.bind(), ordered_source)
    else:
        graph = prepare_graph(ordered_source)
    if fallback == "ordinal":
        factory = hop_parquet._edge_retention

        def ordinal_overflow(certificate, schema, max_ordinal, limits):
            return factory(certificate, schema, certificate.edge_rows, limits)

        monkeypatch.setattr(hop_parquet, "_edge_retention", ordinal_overflow)
    attempts = []
    if fallback == "capacity":
        candidates = hop_parquet._EdgeRetention.candidates

        def record(*args):
            result = candidates(*args)
            attempts.append(None if result is None else result.height)
            return result

        monkeypatch.setattr(hop_parquet._EdgeRetention, "candidates", record)
    expected = _hop(_ordinary(ordered_source))
    calls = _rehydration_calls(graph, monkeypatch)
    limits = HopLimits(max_result_bytes=845) if fallback == "capacity" else HopLimits()
    result = _hop(graph, limits=limits)
    assert calls == ["edges", "nodes"]
    if fallback == "capacity":
        assert attempts == [3, None]
    assert_frame_equal(result._edges, expected._edges)
    assert_frame_equal(result._nodes, expected._nodes)


def test_retention_preserves_exact_candidate_and_result_limits(ordered_source, prepare_graph):
    graph = prepare_graph(ordered_source)
    result = _hop(graph, limits=HopLimits(max_edges=4))
    bytes_used = result._nodes.estimated_size() + result._edges.estimated_size()
    assert _hop(graph, limits=HopLimits(max_edges=4, max_result_bytes=bytes_used))._edges.height == 4
    with pytest.raises(HopLimitError):
        _hop(graph, limits=HopLimits(max_edges=2, max_result_bytes=640))
    with pytest.raises(HopLimitError):
        _hop(graph, limits=HopLimits(max_edges=3))
    with pytest.raises(HopLimitError):
        _hop(graph, limits=HopLimits(max_result_bytes=bytes_used - 1))


def test_prepared_candidate_limit_counts_dangling_edges_before_lookup(tmp_path, prepare_graph):
    from graphistry.compute.gfql.lazy.engine.polars.parquet_source import _ParquetRead

    nodes, edges = tmp_path / "nodes.parquet", tmp_path / "edges.parquet"
    pl.DataFrame({"id": [0, 1]}).write_parquet(nodes)
    _write_edges(pl.DataFrame({"src": [0] * 64, "dst": range(1, 65), "eid": range(100, 164)}), edges)
    read = _ParquetRead((nodes,), (edges,), "id", "src", "dst", "eid")
    for graph in (_ordinary(read), prepare_graph(read)):
        with pytest.raises(HopLimitError):
            _hop(graph, hops=1, limits=HopLimits(max_edges=63))
        actual = _hop(graph, hops=1, limits=HopLimits(max_edges=64, max_nodes=2))
        assert actual._edges["eid"].to_list() == [100]


def test_result_byte_limit_is_independent_of_retained_edge_chunk_layout(tmp_path, prepare_graph):
    from graphistry.compute.gfql.lazy.engine.polars.parquet_source import _ParquetRead

    nodes, edges = tmp_path / "nodes.parquet", tmp_path / "edges.parquet"
    pl.DataFrame({"id": range(16), "payload": ["n" * 4096] * 16}).write_parquet(nodes)
    frame = pl.DataFrame({
        "src": [i % 8 for i in range(96)],
        "dst": [i % 8 + 1 for i in range(96)],
        "eid": range(96),
        "flag": [None if i % 3 == 0 else i % 2 == 0 for i in range(96)],
        "score": [None if i % 3 == 0 else i * 0.1 for i in range(96)],
    })
    _write_edges(frame, edges, row_group_size=5)
    read = _ParquetRead((nodes,), (edges,), "id", "src", "dst", "eid")
    ordinary, prepared = _ordinary(read), prepare_graph(read)
    baseline = _hop(ordinary)
    exact = baseline._nodes.estimated_size() + baseline._edges.estimated_size()
    for graph in (ordinary, prepared):
        assert _hop(graph, limits=HopLimits(max_result_bytes=exact))._edges.height == 24
        with pytest.raises(HopLimitError):
            _hop(graph, limits=HopLimits(max_result_bytes=exact - 1))


@pytest.mark.parametrize("cancel", [True, False])
def test_prepared_hop_stops_after_native_candidate_collection(ordered_source, monkeypatch, cancel, prepare_graph):
    from concurrent.futures import CancelledError
    from graphistry.compute.gfql.lazy.engine.polars import hop_parquet

    clock, event = [0.0], Event()
    graph = prepare_graph(ordered_source)
    scan = hop_parquet._EdgeRetention.candidates
    state = []

    def stop_after_wide_rows(retention, *args):
        state[:] = [retention]
        rows = scan(retention, *args)
        assert rows is not None
        if retention.parts:
            assert rows.height == 1
            if cancel:
                event.set()
            else:
                clock[0] = 2.0
        return rows

    monkeypatch.setattr(hop_parquet, "monotonic", lambda: clock[0])
    monkeypatch.setattr(hop_parquet._EdgeRetention, "candidates", stop_after_wide_rows)
    limits = HopLimits(cancel_event=event, timeout_seconds=1)
    with pytest.raises(CancelledError if cancel else HopLimitError):
        _hop(graph, limits=limits)
    assert len(state) == 1 and state[0].parts == []
    assert isinstance(graph._nodes, pl.LazyFrame) and isinstance(graph._edges, pl.LazyFrame)


@pytest.mark.parametrize("binding", [r"^(?:\^.*|s)$", "*"])
def test_declared_selector_bindings_keep_native_hop_behavior(tmp_path: Path, binding: str, certify):
    from graphistry.compute.gfql.lazy.engine.polars.parquet_source import _bind_parquet, _ParquetRead

    node_file, edge_file = tmp_path / "nodes.parquet", tmp_path / "edges.parquet"
    pl.DataFrame({"id": [0, 1, 2, 8]}).write_parquet(node_file)
    _write_edges(pl.DataFrame({binding: [8, 0, 8], "s": [0, 8, 8], "dst": [2, 1, 1], "eid": [30, 20, 10]}),
                 edge_file, row_group_size=1)
    read = _ParquetRead((node_file,), (edge_file,), "id", binding, "dst", "eid")
    with pytest.raises(ValueError):
        certify(read)
    with pytest.raises(pl.exceptions.ComputeError):
        _hop(_bind_parquet(graphistry.bind(), read))


@pytest.mark.parametrize("boundary", [1, 2, 4, 8], ids=["within-batch", "batch", "row-group", "file"])
@pytest.mark.parametrize("change", ["equal", "descending"])
def test_large_certificate_requires_global_increasing_ids(tmp_path, monkeypatch, certify, boundary, change):
    from graphistry.compute.gfql.lazy.engine.polars import parquet_source

    monkeypatch.setattr(parquet_source, "_BATCH_ROWS", 2)
    monkeypatch.setattr(parquet_source, "_UNORDERED_ID_BYTES", 0)
    node_file = tmp_path / "n.parquet"
    files = (tmp_path / "z.parquet", tmp_path / "a.parquet")
    pl.DataFrame({"id": [0, 1]}).write_parquet(node_file)
    read = parquet_source._ParquetRead((node_file,), files, "id", "src", "dst", "eid")
    ids = [(1 << 63) + 3 * i for i in range(16)]

    def write_files():
        edges = pl.DataFrame({"src": [0] * 16, "dst": [1] * 16, "eid": pl.Series(ids, dtype=pl.UInt64)})
        for file, part in zip(files, (edges.head(8), edges.tail(8))):
            _write_edges(part, file, row_group_size=4)

    write_files()
    graph = parquet_source._bind_parquet(graphistry.bind(), read, certify(read))
    assert _hop(graph)._edges["eid"].to_list() == ids
    ids[boundary] = ids[boundary - 1] - int(change == "descending")
    write_files()
    with pytest.raises(ValueError):
        certify(read)
    if change == "descending":
        assert _hop(_ordinary(read))._edges["eid"].to_list() == ids


def test_certificate_bounds_decoded_batches_for_wide_fixed_width_edges(tmp_path, monkeypatch, certify):
    import pyarrow.parquet as pq
    from graphistry.compute.gfql.lazy.engine.polars import parquet_source

    node_file, edge_file = tmp_path / "nodes.parquet", tmp_path / "edges.parquet"
    pl.DataFrame({"id": [0, 1]}).write_parquet(node_file)
    frame = pl.DataFrame({"src": [0] * 12, "dst": [1] * 12, "eid": range(12),
                          **{f"p{i}": [i] * 12 for i in range(17)}})
    _write_edges(frame, edge_file)
    read = parquet_source._ParquetRead((node_file,), (edge_file,), "id", "src", "dst", "eid")

    batches = []
    original = pq.ParquetFile.iter_batches

    def record(*args, **kwargs):
        for batch in original(*args, **kwargs):
            batches.append(batch.nbytes)
            yield batch

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", record)
    monkeypatch.setattr(parquet_source, "_BATCH_BYTES", 512)
    graph = parquet_source._bind_parquet(graphistry.bind(), read, certify(read))
    assert _hop(graph)._edges.equals(frame)
    assert len(batches) > 1 and max(batches) <= 512
    batches.clear()
    monkeypatch.setattr(parquet_source, "_BATCH_BYTES", 32)
    with pytest.raises(ValueError):
        certify(read)
    assert not batches
    assert _hop(_ordinary(read))._edges.equals(frame)


def test_prepared_graph_serialization_drops_only_the_certificate(ordered_source, certify, monkeypatch):
    import pickle
    from graphistry.compute.gfql.lazy.engine.polars.parquet_source import _bind_parquet, _bound_parquet
    from graphistry.pygraphistry import GraphistryClient

    graph = _bind_parquet(GraphistryClient().bind(), ordered_source, certify(ordered_source))
    restored = pickle.loads(pickle.dumps(graph))
    original = _bound_parquet(graph).certificate
    assert original is not None and _bound_parquet(graph.copy()).certificate is original
    assert _bound_parquet(restored).certificate is None
    calls = _rehydration_calls(restored, monkeypatch)
    assert _hop(restored)._edges["key"].to_list() == [70, 30, 60, 10]
    assert calls == ["edges", "nodes"]
    with pytest.raises(TypeError):
        pickle.dumps(original)


def test_prepared_reader_requires_exact_path_spelling(ordered_source, certify):
    from pathlib import PureWindowsPath
    from unittest.mock import patch
    from graphistry.compute.gfql.lazy.engine.polars.parquet_source import _bind_parquet

    certificate = certify(ordered_source)
    same = replace(ordered_source)
    assert _hop(_bind_parquet(graphistry.bind(), same, certificate))._edges.height == 4
    file = same.edge_files[0]
    renamed = file.with_name(file.name.upper())
    if not renamed.exists():
        renamed.write_bytes(file.read_bytes())
    other = replace(same, edge_files=(renamed, *same.edge_files[1:]))

    def windows_equal(left, right):
        return PureWindowsPath(left) == PureWindowsPath(right)

    with patch.object(type(file), "__eq__", windows_equal):
        assert other.edge_files == same.edge_files
        with pytest.raises(ValueError):
            _bind_parquet(graphistry.bind(), other, certificate)


def test_inherited_proof_cannot_authorize_a_query_in_another_process(ordered_source, prepare_graph, monkeypatch):
    from graphistry.compute.gfql.lazy.engine.polars import parquet_source

    graph = prepare_graph(ordered_source)
    with monkeypatch.context() as context:
        context.setattr(parquet_source, "getpid", lambda: -1)
        with pytest.raises(ValueError):
            _hop(graph)
    assert _hop(graph)._edges["key"].to_list() == [70, 30, 60, 10]


@pytest.mark.parametrize("small_groups", [True, False])
def test_retention_checks_widest_row_group_before_scanning_properties(
    tmp_path, monkeypatch, prepare_graph, small_groups,
):
    from polars.testing import assert_frame_equal
    from graphistry.compute.gfql.lazy.engine.polars import hop_parquet
    from graphistry.compute.gfql.lazy.engine.polars.parquet_source import _ParquetRead

    node_file, first, second = (tmp_path / name for name in ("nodes.parquet", "a.parquet", "b.parquet"))
    pl.DataFrame({"id": [1, 0]}).write_parquet(node_file)
    rows = max(512, 16 * pl.thread_pool_size())
    data = pl.DataFrame({"src": [0, 0] + [2] * (rows - 2), "dst": [1, 99] + [1] * (rows - 2), "eid": range(rows),
                         **{f"p{i}": [i] * rows for i in range(8)}})
    _write_edges(data.head(1), first)
    _write_edges(data.slice(1), second, row_group_size=4 if small_groups else rows)
    read = _ParquetRead((node_file,), (first, second), "id", "src", "dst", "eid")
    limits = HopLimits(max_result_bytes=max(16_384, 512 * pl.thread_pool_size()))
    expected = _hop(_ordinary(read), limits=limits)
    graph = prepare_graph(read)
    calls = _rehydration_calls(graph, monkeypatch)
    attempts = []
    candidates = hop_parquet._EdgeRetention.candidates

    def record(*args, **kwargs):
        attempts.append(True)
        return candidates(*args, **kwargs)

    monkeypatch.setattr(hop_parquet._EdgeRetention, "candidates", record)
    result = _hop(graph, limits=limits)
    assert bool(attempts) == small_groups
    assert calls == (["nodes"] if small_groups else ["edges", "nodes"])
    assert_frame_equal(result._nodes, expected._nodes)
    assert_frame_equal(result._edges, expected._edges)


def test_certificate_avoids_copying_whole_column_chunks_into_python(tmp_path, monkeypatch, prepare_graph):
    from io import BufferedReader
    from graphistry.compute.gfql.lazy.engine.polars import parquet_source

    nodes, edges = tmp_path / "nodes.parquet", tmp_path / "edges.parquet"
    pl.DataFrame({"id": [0, 1]}).write_parquet(nodes)
    ids = range(65_536)
    _write_edges(pl.DataFrame({"src": ids, "dst": [1] * len(ids), "eid": ids}),
                 edges, use_dictionary=False, compression="NONE")
    read = parquet_source._ParquetRead((nodes,), (edges,), "id", "src", "dst", "eid")
    monkeypatch.setattr(parquet_source, "_BATCH_BYTES", 65_536)
    original = Path.open

    class CheckedReader(BufferedReader):
        def read(self, size=-1):
            assert 0 <= size <= 65_536, f"Copied a {size}-byte Parquet input into Python"
            return super().read(size)

    def open_file(path, mode="r", *args, **kwargs):
        if path == edges and mode == "rb":
            return CheckedReader(original(path, mode, buffering=0))
        return original(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_file)
    graph = prepare_graph(read)
    assert _hop(graph, hops=1)._edges["eid"].to_list() == [0]


@pytest.mark.parametrize("layout", ["ordered", "overlapping", "missing_stats"])
def test_sparse_prepared_hop_limits_wide_scans(tmp_path, monkeypatch, prepare_graph, layout):
    from polars.testing import assert_frame_equal
    from graphistry.compute.gfql.lazy.engine.polars.parquet_source import _ParquetRead

    nodes, first, second = (tmp_path / name for name in ("nodes.parquet", "z.parquet", "a.parquet"))
    pl.DataFrame({"id": [1, 0]}).write_parquet(nodes)
    rows = max(512, 32 * pl.thread_pool_size())
    sources = list(range(rows))
    if layout == "overlapping":
        sources = sources[::2] + sources[1::2]
    edges = pl.DataFrame({"src": sources, "dst": [1] * rows, "eid": range(rows, 0, -1),
                          "weight": range(rows), "count": range(rows)})
    for part, file in ((edges.head(rows // 2), first), (edges.tail(rows // 2), second)):
        _write_edges(part, file, row_group_size=4, write_statistics=layout != "missing_stats")
    read = _ParquetRead((nodes,), (first, second), "id", "src", "dst", "eid")
    expected = _hop(_ordinary(read), hops=1)
    graph = prepare_graph(read)
    calls = _rehydration_calls(graph, monkeypatch)
    for limit, retained in ((max(8192, 512 * pl.thread_pool_size()), layout == "ordered" or pl.__version__ == "2.1.0"),
                            (rows * 64, True)):
        calls.clear()
        result = _hop(graph, hops=1, limits=HopLimits(max_result_bytes=limit))
        assert calls == (["nodes"] if retained else ["edges", "nodes"])
        assert_frame_equal(result._edges, expected._edges)
        assert_frame_equal(result._nodes, expected._nodes)
