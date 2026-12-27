"""Test column caching on CPU with recording stand-ins for device calls."""
import contextlib
import gc
import importlib
import sys
import threading
import types

import pytest

pl = pytest.importorskip("polars")
pytest.importorskip("pyarrow")
dc = importlib.import_module("graphistry.compute.gfql.lazy.device_cache")


class Recorder:
    def __init__(self):
        self.uploads = []
        self.held = []

    def upload(self, series, stream, hold):
        self.uploads.append(series.name)
        self.held.append((series.name, hold))
        return tuple(series.to_list())

    def assemble(self, parts, stream):
        return dict(parts)


def _cache(max_bytes=10 ** 9):
    record = Recorder()
    return dc.DeviceColumnCache(max_bytes, record.upload, record.assemble), record


def _table():
    return pl.DataFrame({"src": [1, 2, 3, 4], "dst": [5, 6, 7, 8], "rel": ["a", "b", "a", "a longer string value"]})


def test_a_kept_column_uploads_once():
    cache, record = _cache()
    table = _table()
    cache.keep(table)
    first = cache.serve(table, ["src", "rel"], None)
    assert first == cache.serve(table, ["src", "rel"], None)
    assert first == {"src": (1, 2, 3, 4), "rel": ("a", "b", "a", "a longer string value")}
    assert record.uploads == ["src", "rel"] and cache.stats["hits"] == 2


def test_renamed_and_selected_columns_are_the_same_column():
    cache, record = _cache()
    table = _table()
    cache.keep(table)
    cache.serve(table, ["src"], None)
    renamed = table.select(pl.col("src").alias("__gfql_nid__"), "dst")
    out = cache.serve(renamed, ["__gfql_nid__", "dst"], None)
    assert out == {"__gfql_nid__": (1, 2, 3, 4), "dst": (5, 6, 7, 8)}
    assert record.uploads == ["src", "dst"]


def test_slices_of_one_column_are_different_columns():
    """Same buffers, same length, different rows: one key for both would answer with the wrong rows."""
    table = _table()
    low, high = table.slice(0, 2), table.slice(2, 2)
    assert dc.column_key(low["src"])[0] != dc.column_key(high["src"])[0]
    cache, _ = _cache()
    cache.keep(low)
    assert cache.serve(low, ["src"], None) == {"src": (1, 2)}
    assert cache.serve(high, ["src"], None) is None


def test_slices_of_a_bit_packed_column_are_different_columns():
    """A bool slice can share its sibling's address and length, with only the bit offset telling them apart."""
    table = pl.DataFrame({"flag": [True, True, False, False]})
    low, high = table.slice(0, 2), table.slice(2, 2)
    cache, _ = _cache()
    cache.keep(low)
    assert cache.serve(low, ["flag"], None) == {"flag": (True, True)}
    assert cache.serve(high, ["flag"], None) is None


def test_a_write_through_a_wrapped_numpy_array_is_not_answered_from_an_old_copy(monkeypatch):
    np = pytest.importorskip("numpy")
    graphistry = pytest.importorskip("graphistry")
    record, scan = Recorder(), _scan_class()
    monkeypatch.setattr(dc, "cudf_backend", lambda resource: dc.Backend(scan, "26.12.00", record.upload, record.assemble))
    weights = np.arange(4, dtype=np.int64)
    edges = pl.DataFrame({"src": [1, 1, 2, 2], "dst": [2, 1, 1, 2], "w": weights})
    g = graphistry.nodes(pl.DataFrame({"id": [1, 2]}), "id").edges(edges, "src", "dst")
    kept = dc.keep_on_gpu(g, 10 ** 9)
    cache = kept._gfql_gpu_cache
    cache.serve(kept._edges, ["w"], None)
    weights[0] = 100
    if edges["w"][0] != 100:
        pytest.skip("this polars copies a numpy array, so nothing can go stale this way")
    assert cache.serve(kept._edges, ["w"], None) == {"w": tuple(kept._edges["w"].to_list())}


@pytest.mark.parametrize("derive", [
    lambda t: t.filter(pl.col("src") > 0),
    lambda t: t.with_columns(pl.col("src") + 0, pl.col("dst") + 0, pl.col("rel") + ""),
    lambda t: pl.concat([t, t]),
], ids=["filtered", "computed", "appended"])
def test_a_derived_table_is_not_served_from_old_buffers(derive):
    cache, _ = _cache()
    table = _table()
    cache.keep(table)
    cache.serve(table, ["src", "dst"], None)
    other = derive(table)
    out = cache.serve(other, ["src", "dst"], None)
    assert out is None or out == {name: tuple(other[name].to_list()) for name in ("src", "dst")}


@pytest.mark.parametrize("write", [
    lambda t: t.__setitem__((0, "src"), 100),
    lambda t: t.replace_column(0, pl.Series("src", [100, 2, 3, 4])),
    lambda t: t.extend(pl.DataFrame({"src": [9], "dst": [9], "rel": ["z"]})),
], ids=["setitem", "replace_column", "extend"])
def test_a_write_in_place_is_never_answered_from_the_old_copy(write):
    cache, _ = _cache()
    table = _table()
    cache.keep(table)
    cache.serve(table, ["src"], None)
    write(table)
    out = cache.serve(table, ["src"], None)
    assert out is None or out == {"src": tuple(table["src"].to_list())}


@pytest.mark.parametrize("budget", [True, False, 0, -1, 1.5, float("nan"), float("inf")])
def test_budget_requires_a_positive_integer(budget):
    with pytest.raises(ValueError, match="max_bytes must be positive"):
        _cache(max_bytes=budget)


@pytest.mark.parametrize("values, charge", [
    ([""] * 32, 33 * 8),
    ([b""] * 32, 33 * 8),
    ([True, False] * 16, 32),
    ([True, None] * 16, 36),
])
def test_budget_accounts_for_offsets_and_unpacked_booleans(values, charge):
    frame = pl.DataFrame({"v": values})
    for budget, held in [(charge - 1, False), (charge, True)]:
        cache, record = _cache(max_bytes=budget)
        cache.keep(frame)
        for _ in range(2):
            assert cache.serve(frame, ["v"], None) == {"v": tuple(values)}
        assert record.held == ([("v", True)] if held else [("v", False)] * 2)
        assert cache.stats["held_bytes"] == (charge if held else 0)
        assert cache.stats["hits"] == int(held)
        cache.release()
        assert cache.stats["held_bytes"] == 0


def test_the_budget_is_kept_and_reported():
    cache, record = _cache(max_bytes=40)  # one Int64 column of 4 rows is 32 bytes
    table = _table()
    cache.keep(table)
    for _ in range(2):
        cache.serve(table, ["src", "dst"], None)
    assert record.uploads == ["src", "dst", "dst"]
    assert cache.stats["held_columns"] == 1 and cache.stats["over_budget"] == 2


@pytest.mark.parametrize("headroom", [0, 10 ** 9], ids=["budget_full", "budget_spare"])
def test_a_large_per_query_column_never_displaces_kept_ones(headroom):
    """The shape of a chain or Cypher query: kept tables, plus a node-id column appended anew by each query."""
    nodes = pl.DataFrame({"id": pl.int_range(0, 1_000, eager=True)})
    edges = pl.DataFrame({"src": pl.int_range(0, 4_000, eager=True) % 1_000,
                          "dst": pl.int_range(0, 4_000, eager=True) % 997})
    kept_bytes = sum(frame[name].estimated_size() for frame in (nodes, edges) for name in frame.columns)
    cache, record = _cache(max_bytes=kept_bytes + headroom)
    cache.keep(nodes)
    cache.keep(edges)
    cache.serve(nodes, ["id"], None)
    cache.serve(edges, ["src", "dst"], None)
    assert cache.stats["held_columns"] == 3 and cache.stats["held_bytes"] == kept_bytes
    first_uploads = list(record.uploads)

    for query in range(3):
        targets = (pl.int_range(0, 20_000, eager=True) + query).alias("id")
        appended = pl.DataFrame({"id": pl.concat([nodes["id"], targets])})
        assert appended["id"].estimated_size() > kept_bytes
        assert cache.serve(appended, ["id"], None) is None  # no kept column in the scan: the plain upload takes it
        mixed = edges.with_columns((pl.col("src") + query + 1).alias("derived"))  # +0 may reuse src's buffers
        out = cache.serve(mixed, ["src", "dst", "derived"], None)
        assert out["derived"] == tuple(mixed["derived"].to_list())

    assert record.uploads == first_uploads + ["derived"] * 3  # the kept ones never again
    assert cache.stats["held_columns"] == 3 and cache.stats["held_bytes"] == kept_bytes
    assert cache.stats["over_budget"] == 0 and cache.stats["uploads_not_kept"] == 3


def test_only_a_column_that_will_be_held_is_marked_to_hold():
    cache, record = _cache(max_bytes=32)  # room for one Int64 column of four rows
    table = _table().select("src", "dst")
    cache.keep(table)
    mixed = table.select("src", "dst", (pl.col("src") + 1).alias("derived"))
    cache.serve(mixed, ["src", "dst", "derived"], None)
    assert record.held == [("src", True), ("dst", False), ("derived", False)]
    assert cache.stats["over_budget"] == 1 and cache.stats["uploads_not_kept"] == 1


def _module(**names):
    return types.SimpleNamespace(**names)


def _fake_rmm(monkeypatch, frame, current):
    rmm = _module(mr=_module(get_current_device_resource=lambda: current[0],
                             set_current_device_resource=lambda resource: current.__setitem__(0, resource)))
    for name, module in {
        "cupy.cuda.runtime": _module(getDevice=lambda: 0),
        "rmm": rmm, "cudf_polars": _module(__version__="26.12.00"),
        "cudf_polars.containers": _module(DataFrame=frame), "cudf_polars.dsl": _module(),
        "cudf_polars.dsl.ir": _module(DataFrameScan=_scan_class()),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)


def test_overlapping_sessions_restore_the_original_resource(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    current, seen = ["query"], []
    first, attempting, second, restored = (threading.Event() for _ in range(4))

    class Frame:
        stream = _module(synchronize=lambda: None)

        @classmethod
        def from_polars(cls, df, stream):
            if df.columns == ["a"]:
                first.set()
                assert attempting.wait(5)
                # Give an unprotected second upload a chance to change the resource.
                second.wait(0.2)
            else:
                second.set()
                assert restored.wait(5)
            seen.append(current[0])
            return cls()

    _fake_rmm(monkeypatch, Frame, current)
    a, b = dc.cudf_backend("a"), dc.cudf_backend("b")

    def upload_b():
        assert first.wait(5)
        attempting.set()
        b.upload(pl.Series("b", [2]), None, True)

    with ThreadPoolExecutor(max_workers=1) as executor:
        other = executor.submit(upload_b)
        try:
            a.upload(pl.Series("a", [1]), None, True)
        finally:
            restored.set()
        other.result(timeout=5)
    assert (seen, current) == (["a", "b"], ["query"])


def test_the_real_backend_switches_the_rmm_resource_only_to_hold(monkeypatch):
    current, seen, fail = ["query-pool"], [], []

    class Frame:
        stream = _module(synchronize=lambda: None)

        @classmethod
        def from_polars(cls, df, stream):
            seen.append(current[0])
            if fail:
                raise MemoryError("no room")
            return cls()

    _fake_rmm(monkeypatch, Frame, current)
    backend = dc.cudf_backend("keep-resource")
    series = pl.Series("x", [1, 2])
    backend.upload(series, None, True)
    backend.upload(series, None, False)
    assert seen == ["keep-resource", "query-pool"] and current == ["query-pool"]
    fail.append(True)
    with pytest.raises(MemoryError):
        backend.upload(series, None, True)
    assert current == ["query-pool"], "a failed upload left the keep resource current"


def test_types_without_a_stable_view_are_not_held():
    cache, _ = _cache()
    table = pl.DataFrame({"c": pl.Series(["x", "y"], dtype=pl.Categorical), "l": [[1], [2]]})
    cache.keep(table)
    assert cache.stats["unkeepable_columns"] == 2 and cache.serve(table, ["c", "l"], None) is None


@pytest.mark.parametrize("shape", ["plain", "nulls_first", "all_null", "strings", "empty_edges", "sliced"])
def test_awkward_tables_are_served_their_own_values(shape):
    ids = [1, 2, 3, 4]
    if shape == "strings":
        ids = [f"account-with-long-prefix-ß-{i}" for i in ids]
    nodes = pl.DataFrame({"id": ids, "name": ["alpha", "ß", "gamma", "delta"], "note": [1, 2, 3, 4]})
    edges = pl.DataFrame({"src": ids, "dst": ids[::-1], "w": [10, 20, 30, 40]})
    if shape == "nulls_first":
        nodes = nodes.with_columns(pl.all().shift(1))
        edges = edges.with_columns(pl.all().shift(1))
    elif shape == "all_null":
        nodes = nodes.with_columns(pl.col("name", "note").shift(nodes.height))
    elif shape == "empty_edges":
        edges = edges.clear()
    elif shape == "sliced":
        nodes, edges = nodes.slice(1), edges.slice(1)

    cache, _ = _cache()
    cache.keep(nodes)
    cache.keep(edges)
    for frame in (nodes, edges, edges, edges.slice(1), edges.head(3)):
        served = cache.serve(frame, frame.columns, None)
        if served is not None or (frame is edges and edges.height):
            assert served == {c: tuple(frame[c].to_list()) for c in frame.columns}
    if edges.height:
        edges[0, "w"] = 12345
        served = cache.serve(edges, edges.columns, None)
        if served is not None:
            assert served["w"] == tuple(edges["w"].to_list())


_CYPHER = "MATCH (a {kind: 1})-[]->(b) RETURN b.id AS id"


def test_cypher_without_gpu_keep_returns_the_same_rows():
    graphistry = pytest.importorskip("graphistry")
    nodes = pl.DataFrame({"id": [1, 2, 3], "kind": [1, 0, 0]})
    edges = pl.DataFrame({"src": [1, 2], "dst": [2, 3]})
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    plain = g.gfql(_CYPHER, engine="polars")
    assert plain._nodes["id"].to_list() == [2]
    assert g.gfql(_CYPHER, engine="polars", gpu_keep="off")._nodes.equals(plain._nodes)


@pytest.mark.route_engaged("device-cache")
def test_cypher_entry_selects_session_cache_and_honors_off(monkeypatch):
    record, scan = _stand_in(monkeypatch)
    kept = _graph().gfql_keep_on_gpu(max_bytes=10 ** 9)

    def scan_edges(graph, query, engine):
        assert query == _CYPHER and engine == "polars-gpu"
        return _scan(scan, graph._edges)

    monkeypatch.setattr(importlib.import_module("graphistry.compute.ComputeMixin"), "gfql_base", scan_edges)
    assert kept.gfql(_CYPHER, engine="polars-gpu") == _SERVED
    assert kept.gfql(_CYPHER, engine="polars-gpu", gpu_keep="off") == _TODAY
    assert kept.gfql(query=_CYPHER, engine="polars-gpu") == _SERVED
    assert record.uploads == ["src"]
    assert kept.gfql_gpu_memory()["hits"] == 1
    kept.gfql_release_gpu()
    assert kept.gfql(_CYPHER, engine="polars-gpu") == _TODAY


def test_release_forgets_everything():
    cache, record = _cache()
    table = _table()
    cache.keep(table)
    cache.serve(table, ["src"], None)
    cache.release()
    assert cache.serve(table, ["src"], None) is None and cache.stats["held_bytes"] == 0


def _scan_class():
    class Scan:
        calls = []

        @classmethod
        def do_evaluate(cls, schema, df, projection, *, context):
            # the real body: df.select(projection); DataFrame.from_polars(...); len(schema) == 0
            cls.calls.append(projection)
            return "uploaded as today"

    return Scan


class _Context:
    def get_cuda_stream(self):
        return None


@pytest.mark.route_engaged("device-cache")
def test_the_wrapper_passes_through_unless_a_kept_column_is_read():
    scan, table = _scan_class(), _table()
    assert dc.unsupported_reason(scan, "26.12.00") is None
    dc.install(scan)
    dc.install(scan)  # once

    def run(frame):
        return scan.do_evaluate({"src": None}, frame, ("src",), context=_Context())

    assert run(table) == "uploaded as today"
    cache, _ = _cache()
    cache.keep(table)
    with dc._activate((cache,)):
        assert run(table) == {"src": (1, 2, 3, 4)}
        assert run(_table().with_columns(pl.col("src") + 1)) == "uploaded as today"
    assert len(scan.calls) == 2
    del cache
    gc.collect()
    assert run(table) == "uploaded as today"  # the last graph is gone, and the copies with it


def _kept_scan():
    """A wrapped stand-in scan, a kept table and its live cache; the caller drops the cache."""
    gc.collect()
    scan, table = _scan_class(), _table()
    dc.install(scan)
    cache, _ = _cache()
    cache.keep(table)

    def run(frame):
        return scan.do_evaluate({"src": None}, frame, ("src",), context=_Context())

    return run, table, cache


@pytest.mark.route_engaged("device-cache")
def test_each_scan_of_a_kept_graph_is_recorded_for_explain():
    index_trace = pytest.importorskip("graphistry.compute.gfql.index.api").index_trace
    run, table, cache = _kept_scan()
    with dc._activate((cache,)), index_trace() as steps:
        run(table)
        run(table)
        run(table.with_columns(pl.col("src") + 1))
    assert [step["served"] for step in steps if step.get("seam") == "device_cache"] == [True, True, False]


def test_switched_off_every_scan_uploads_as_today(monkeypatch):
    run, table, cache = _kept_scan()
    monkeypatch.setattr(dc, "_serve_from_caches", lambda *args: None)  # what the route switch does
    with dc._activate((cache,)):
        assert run(table) == "uploaded as today" and cache.stats["uploads_held"] == 0


_TODAY = "uploaded as today"
_SERVED = {"src": (1, 2, 3, 4)}


def _stand_in(monkeypatch, version="26.12.00"):
    gc.collect()  # caches of earlier tests are only weakly held
    record, scan = Recorder(), _scan_class()
    monkeypatch.setattr(dc, "cudf_backend", lambda resource: dc.Backend(scan, version, record.upload, record.assemble))
    return record, scan


def _scan(scan, frame):
    return scan.do_evaluate({"src": None}, frame, ("src",), context=_Context())


def _graph():
    graphistry = pytest.importorskip("graphistry")
    return graphistry.nodes(pl.DataFrame({"id": [1, 2, 3, 4]}), "id").edges(_table(), "src", "dst")


@pytest.mark.route_engaged("device-cache")
@pytest.mark.parametrize("fails", [False, True], ids=["returns", "raises"])
def test_query_scope_serves_the_graphs_own_buffers_and_frees_them(monkeypatch, fails):
    record, scan = _stand_in(monkeypatch)
    g = _graph()
    with contextlib.suppress(KeyError):
        with dc.kept_for_query(g, dc.GpuKeep(10 ** 9), "polars-gpu") as cache:
            assert _scan(scan, g._edges) == _SERVED  # the caller's own frame is served: no copy was made
            assert _scan(scan, g._edges) == _SERVED and record.uploads == ["src"]
            assert dc._active_caches() == (cache,)
            if fails:
                raise KeyError("the query failed")
    assert cache.stats["held_columns"] == 0 and cache.stats["kept_columns"] == 0
    assert dc._ACTIVE.get() is None and _scan(scan, g._edges) == _TODAY


@pytest.mark.route_engaged("device-cache")
def test_off_overrides_a_kept_graph_and_a_nested_query_does_not_undo_it(monkeypatch):
    _, scan = _stand_in(monkeypatch)
    kept = dc.keep_on_gpu(_graph(), 10 ** 9)
    with dc.kept_for_query(kept, None, "polars-gpu"):
        assert _scan(scan, kept._edges) == _SERVED
    with dc.kept_for_query(kept, "off", "polars-gpu"):
        assert _scan(scan, kept._edges) == _TODAY
        with dc.kept_for_query(kept, None, "polars-gpu"):
            assert _scan(scan, kept._edges) == _TODAY
    with dc.kept_for_query(kept, None, "polars-gpu"):
        assert _scan(scan, kept._edges) == _SERVED


@pytest.mark.route_engaged("device-cache")
def test_each_thread_chooses_for_itself(monkeypatch):
    _, scan = _stand_in(monkeypatch)
    kept, other = dc.keep_on_gpu(_graph(), 10 ** 9), _graph()
    together, seen = threading.Barrier(3), {}

    def switched_off():
        with dc.kept_for_query(kept, "off", "polars-gpu"):
            together.wait(timeout=30)
            seen["off"] = _scan(scan, kept._edges)
            together.wait(timeout=30)

    def for_one_query():
        with dc.kept_for_query(other, dc.GpuKeep(10 ** 9), "polars-gpu"):
            together.wait(timeout=30)
            seen["own"] = _scan(scan, other._edges)
            seen["own, session table"] = _scan(scan, kept._edges)
            together.wait(timeout=30)

    threads = [threading.Thread(target=switched_off), threading.Thread(target=for_one_query)]
    for thread in threads:
        thread.start()
    together.wait(timeout=30)  # both are inside their queries
    seen["outside, session table"] = _scan(scan, kept._edges)
    seen["outside, query table"] = _scan(scan, other._edges)
    together.wait(timeout=30)
    for thread in threads:
        thread.join()
    assert seen == {"off": _TODAY, "own": _SERVED, "own, session table": _TODAY,
                    "outside, session table": _TODAY, "outside, query table": _TODAY}


@pytest.mark.parametrize("gpu_keep, engine, word", [
    (dc.GpuKeep(10), "polars", "needs engine='polars-gpu'"),
    (dc.GpuKeep(10), "auto", "needs engine='polars-gpu'"),
    (dc.GpuKeep(10, scope="session"), "polars-gpu", "gfql_keep_on_gpu"),
    (dc.GpuKeep(10, scope="week"), "polars-gpu", "'query' or 'session'"),
    (dc.GpuKeep(0), "polars-gpu", "max_bytes must be positive"),
    ("on", "polars-gpu", "None, 'off' or a GpuKeep"),
])
def test_a_bad_gpu_keep_is_refused(monkeypatch, gpu_keep, engine, word):
    _stand_in(monkeypatch)
    with pytest.raises(ValueError, match=word):
        with dc.kept_for_query(_graph(), gpu_keep, engine):
            pass
    assert dc._ACTIVE.get() is None


def test_query_scope_is_refused_on_an_unchecked_version(monkeypatch):
    _stand_in(monkeypatch, version="26.02.00")
    with pytest.raises(ValueError, match="has not been checked"):
        with dc.kept_for_query(_graph(), dc.GpuKeep(10), "polars-gpu"):
            pass


def test_gfql_takes_gpu_keep():
    g = _graph()
    from graphistry.compute import n

    plain = g.gfql([n()], engine="polars")
    assert g.gfql([n()], engine="polars", gpu_keep="off")._nodes.equals(plain._nodes)
    with pytest.raises(ValueError, match="needs engine"):
        g.gfql([n()], engine="polars", gpu_keep=dc.GpuKeep(10))


@pytest.mark.parametrize("version, scan, word", [
    ("26.02.00", _scan_class(), "has not been checked"),
    ("26.12.00", type("Empty", (), {}), "no do_evaluate"),
    ("26.12.00", type("Other", (), {"do_evaluate": classmethod(lambda cls, a: None)}), "takes"),
])
def test_an_unchecked_target_is_refused_with_a_reason(version, scan, word):
    assert word in dc.unsupported_reason(scan, version)


def test_keep_on_gpu_returns_a_copy_that_carries_the_cache(monkeypatch):
    graphistry = pytest.importorskip("graphistry")
    record, scan = Recorder(), _scan_class()
    monkeypatch.setattr(dc, "cudf_backend", lambda resource: dc.Backend(scan, "26.12.00", record.upload, record.assemble))
    g = graphistry.nodes(pl.DataFrame({"id": [1, 2]}), "id").edges(_table(), "src", "dst")
    kept = dc.keep_on_gpu(g, 10 ** 9)
    assert kept is not g and kept._gfql_gpu_cache.stats["kept_columns"] == 4
    assert kept.bind()._gfql_gpu_cache is kept._gfql_gpu_cache
    assert dc.keep_on_gpu(g, 10 ** 9)._gfql_gpu_cache is not kept._gfql_gpu_cache  # a second keep is not refused
    with pytest.raises(ValueError, match="eager polars"):
        dc.keep_on_gpu(g.edges(_table().lazy(), "src", "dst"), 10 ** 9)


def test_unrelated_thread_does_not_inherit_session_during_opt_out(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    record, scan = _stand_in(monkeypatch)
    kept = _graph().gfql_keep_on_gpu(max_bytes=1000)
    with dc.kept_for_query(kept, "off", "polars-gpu"), ThreadPoolExecutor(1) as pool:
        assert pool.submit(_scan, scan, kept._edges).result(timeout=10) == _TODAY
    assert not record.uploads


@pytest.mark.parametrize("warm", [False, True])
def test_changed_cuda_device_refused_before_using_a_session(monkeypatch, warm):
    current, device, uploads = ["original"], [0], []

    class Frame:
        stream = _module(synchronize=lambda: None)

        def __init__(self, columns=None, stream=None):
            self.columns = columns or [self]

        def copy(self):
            return self

        def rename(self, name):
            return self

        @classmethod
        def from_polars(cls, df, stream):
            uploads.append(device[0])
            return cls()

    _fake_rmm(monkeypatch, Frame, current)
    monkeypatch.setattr(sys.modules["cupy.cuda.runtime"], "getDevice", lambda: device[0])
    backend = dc.cudf_backend("kept")
    cache = dc.DeviceColumnCache(1000, backend.upload, backend.assemble)
    frame = _table()
    cache.keep(frame)
    if warm:
        cache.serve(frame, ["src"], None)
    device[0] = 1
    with pytest.raises(ValueError, match="CUDA device"):
        cache.serve(frame, ["src"], None)
    assert uploads == ([0] if warm else []) and current == ["original"]

    assert cache.stats["hits"] == 0


def test_copied_context_cannot_serve_after_query(monkeypatch):
    from contextvars import copy_context

    _, scan = _stand_in(monkeypatch)
    kept = _graph().gfql_keep_on_gpu(max_bytes=1000)
    with dc.kept_for_query(kept, None, "polars-gpu"):
        copied = copy_context()
    assert copied.run(_scan, scan, kept._edges) == _TODAY

    def fresh_query():
        with dc.kept_for_query(kept, None, "polars-gpu") as cache:
            assert cache is kept._gfql_gpu_cache

    copied.run(fresh_query)
