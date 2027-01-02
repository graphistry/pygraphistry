"""Polars-input coverage for the CPU graph substrate conversion fast paths."""

from importlib import metadata

import numpy as np
import pandas as pd
import pytest

pl = pytest.importorskip("polars")
pytest.importorskip("pyarrow")

import graphistry
from graphistry.compute.gfql.lazy import set_call_mode
from graphistry.plugins._cpu_graph_substrate import (
    _dense_endpoint_ids_pair,
    dense_endpoint_ids,
    prepare_dense_graph_input,
)


@pytest.fixture(autouse=True)
def _reset_call_mode():
    set_call_mode(None)
    yield
    set_call_mode(None)


def _require_dist(dist_name: str) -> None:
    try:
        metadata.version(dist_name)
    except metadata.PackageNotFoundError:
        pytest.skip(f"Conversion test requires optional distribution {dist_name}")


def _require_graphblas():
    _require_dist("python-graphblas")


def _require_graphblas_algorithms():
    _require_graphblas()
    _require_dist("graphblas-algorithms")


def _entries(matrix):
    rows, cols, vals = matrix.to_coo(values=True)
    order = np.lexsort((cols, rows))
    return [(int(r), int(c), float(v)) for r, c, v in zip(rows[order], cols[order], vals[order])]


def _pandas_graph(nodes, edges):
    return graphistry.nodes(pd.DataFrame(nodes), "id").edges(pd.DataFrame(edges), "s", "d")


def _polars_graph(nodes, edges, lazy=False):
    node_frame = pl.DataFrame(nodes)
    edge_frame = pl.DataFrame(edges)
    if lazy:
        node_frame, edge_frame = node_frame.lazy(), edge_frame.lazy()
    return graphistry.nodes(node_frame, "id").edges(edge_frame, "s", "d")


def _sorted_values(frame, column):
    if hasattr(frame, "collect"):
        frame = frame.collect()
    records = frame.to_dicts() if hasattr(frame, "to_dicts") else frame.to_dict("records")
    return sorted((record["id"], float(record[column])) for record in records)


def _case_frames(kind):
    if kind == "str":
        return (
            {"id": ["a", "b", "c", "d"], "p": [9, 5, 1, 2]},
            {"s": ["a", "a", "b", "c"], "d": ["b", "b", "c", "d"], "w": [1.0, 2.0, 0.5, 1.5]},
        )
    if kind == "int64_high":
        high = [2**53 + 1, 2**53 + 2, 2**53 + 3, 2**53 + 4]
        return (
            {"id": high, "p": [9, 5, 1, 2]},
            {
                "s": [high[0], high[0], high[1], high[2]],
                "d": [high[1], high[1], high[2], high[3]],
                "w": [1.0, 2.0, 0.5, 1.5],
            },
        )
    if kind == "categorical":
        return (
            {"id": pl.Series(["a", "b", "c", "d"], dtype=pl.Categorical), "p": [9, 5, 1, 2]},
            {
                "s": pl.Series(["a", "a", "b", "c"], dtype=pl.Categorical),
                "d": pl.Series(["b", "b", "c", "d"], dtype=pl.Categorical),
                "w": [1.0, 2.0, 0.5, 1.5],
            },
        )
    if kind == "isolates":
        return (
            {"id": ["a", "b", "c", "iso"], "p": [1, 2, 3, 4]},
            {"s": ["a", "a", "b"], "d": ["a", "b", "c"], "w": [1.0, 2.0, 0.5]},
        )
    raise AssertionError(f"unknown kind {kind}")


def test_self_loop_and_parallel_matrix_semantics_polars_matches_pandas():
    _require_graphblas()
    from graphistry.plugins.graphblas._conversion import _to_graphblas_with_data

    nodes = {"id": ["a", "b"]}
    edges = {"s": ["a", "a", "b", "b"], "d": ["b", "b", "b", "b"], "w": [1.0, 2.0, 4.0, 4.0]}
    expected = {
        (True, False): [(0, 1, 3.0), (1, 1, 8.0)],
        (True, True): [(0, 1, 1.0), (1, 1, 4.0)],
        (False, False): [(0, 1, 3.0), (1, 0, 3.0), (1, 1, 16.0)],
        (False, True): [(0, 1, 1.0), (1, 0, 1.0), (1, 1, 4.0)],
    }
    pandas_graph = _pandas_graph(nodes, edges)
    polars_graph = _polars_graph(nodes, edges)
    for (directed, lightest), want in expected.items():
        pm, _ = _to_graphblas_with_data(
            pandas_graph,
            directed,
            "w",
            validate_nonnegative_finite=True,
            lightest_parallel_edge=lightest,
        )
        lm, _ = _to_graphblas_with_data(
            polars_graph,
            directed,
            "w",
            validate_nonnegative_finite=True,
            lightest_parallel_edge=lightest,
        )
        assert _entries(lm) == want
        assert _entries(lm) == _entries(pm)
    unweighted_expected = {
        True: [(0, 1, 2.0), (1, 1, 2.0)],
        False: [(0, 1, 2.0), (1, 0, 2.0), (1, 1, 4.0)],
    }
    for directed, want in unweighted_expected.items():
        pm, _ = _to_graphblas_with_data(pandas_graph, directed, None)
        lm, _ = _to_graphblas_with_data(polars_graph, directed, None)
        assert _entries(lm) == want
        assert _entries(lm) == _entries(pm)


@pytest.mark.parametrize("kind", ["str", "int64_high", "categorical", "isolates"])
@pytest.mark.parametrize("directed", [False, True])
def test_pagerank_polars_matches_pandas(kind, directed):
    _require_graphblas()
    nodes, edges = _case_frames(kind)
    if kind == "categorical":
        pandas_nodes = {"id": pd.Categorical(["a", "b", "c", "d"]), "p": [9, 5, 1, 2]}
        pandas_edges = {
            "s": pd.Categorical(["a", "a", "b", "c"]),
            "d": pd.Categorical(["b", "b", "c", "d"]),
            "w": [1.0, 2.0, 0.5, 1.5],
        }
        oracle_graph = _pandas_graph(pandas_nodes, pandas_edges)
    else:
        oracle_graph = _pandas_graph(nodes, edges)
    polars_graph = _polars_graph(nodes, edges)

    got_out = polars_graph.compute_graphblas("pagerank", directed=directed)
    want_out = oracle_graph.compute_graphblas("pagerank", directed=directed)
    assert isinstance(got_out._nodes, pl.DataFrame)
    got = _sorted_values(got_out._nodes, "pagerank")
    want = _sorted_values(want_out._nodes, "pagerank")
    assert [k for k, _ in got] == [k for k, _ in want]
    for (_, a), (_, b) in zip(got, want):
        assert a == pytest.approx(b, abs=1e-12)


def test_lazy_polars_matches_eager_pagerank():
    _require_graphblas()
    nodes, edges = _case_frames("str")
    eager = _polars_graph(nodes, edges, lazy=False).compute_graphblas("pagerank", directed=False)
    lazy = _polars_graph(nodes, edges, lazy=True).compute_graphblas("pagerank", directed=False)
    assert _sorted_values(lazy._nodes, "pagerank") == _sorted_values(eager._nodes, "pagerank")


def test_betweenness_lightest_parallel_polars_matches_pandas():
    _require_graphblas_algorithms()
    nodes = {"id": ["a", "b", "c", "d"]}
    edges = {
        "s": ["a", "a", "b", "b", "c", "d"],
        "d": ["b", "b", "a", "b", "d", "d"],
        "w": [1.0, 2.0, 3.0, 4.0, 0.5, 1.5],
    }
    out = _polars_graph(nodes, edges).compute_graphblas(
        "betweenness_centrality", directed=False, weights="w"
    )
    oracle = _pandas_graph(nodes, edges).compute_graphblas(
        "betweenness_centrality", directed=False, weights="w"
    )
    got = _sorted_values(out._nodes, "betweenness_centrality")
    want = _sorted_values(oracle._nodes, "betweenness_centrality")
    assert [k for k, _ in got] == [k for k, _ in want]
    for (_, a), (_, b) in zip(got, want):
        assert a == pytest.approx(b, abs=1e-12)


def test_prepare_dense_input_preserves_exact_node_ids_polars():
    nodes, edges = _case_frames("int64_high")
    graph = _polars_graph(nodes, edges)
    prepared = prepare_dense_graph_input(graph, False, {"weights": "w"}, plugin_name="GraphBLAS")
    assert prepared.row_vids.tolist() == [0, 1, 2, 3]
    assert bool(prepared.pairs.flags.c_contiguous)
    assert [int(x) for x in prepared.node_ids.tolist()] == nodes["id"]
    assert [int(v) for v in prepared.pairs[:, 0]] == [0, 0, 1, 2]
    assert [int(v) for v in prepared.pairs[:, 1]] == [1, 1, 2, 3]


@pytest.mark.parametrize(
    ("nodes", "edges", "message"),
    [
        ({"id": ["a", "a", "b"]}, {"s": ["a"], "d": ["b"]}, "duplicate node IDs are not supported"),
        ({"id": ["a", None]}, {"s": ["a"], "d": ["a"]}, "cannot preserve null node IDs"),
        ({"id": ["a", "b"]}, {"s": ["a", None], "d": ["b", "a"]}, "cannot preserve null edge endpoint IDs"),
        ({"id": ["a", "b"]}, {"s": ["a", "missing"], "d": ["b", "a"]}, "unknown endpoint IDs"),
        ({"id": ["a", "b"]}, {"s": ["a"], "d": ["b"], "w": [-1.0]}, "must be finite and non-negative"),
        ({"id": ["a", "b"]}, {"s": ["a"], "d": ["b"], "w": [float("nan")]}, "must be finite and non-negative"),
        ({"id": ["a", "b"]}, {"s": ["a"], "d": ["b"], "w": [float("inf")]}, "must be finite and non-negative"),
    ],
)
def test_error_parity_polars_vs_pandas(nodes, edges, message):
    _require_graphblas()
    weights = "w" if "w" in edges else None
    errors = []
    for graph in (_pandas_graph(nodes, edges), _polars_graph(nodes, edges)):
        with pytest.raises(ValueError, match=message) as excinfo:
            graph.compute_graphblas("pagerank", directed=False, weights=weights)
        errors.append(str(excinfo.value))
    assert errors[0] == errors[1]


def test_empty_graph_pagerank_polars():
    _require_graphblas()
    graph = _polars_graph(
        {"id": pl.Series([], dtype=pl.String)},
        {"s": pl.Series([], dtype=pl.String), "d": pl.Series([], dtype=pl.String)},
    )
    out = graph.compute_graphblas("pagerank", directed=False)
    assert isinstance(out._nodes, pl.DataFrame)
    assert out._nodes.shape[0] == 0
    assert "pagerank" in out._nodes.columns


def test_two_stage_cypher_pagerank_write_stays_native_on_polars(monkeypatch):
    _require_graphblas()
    from graphistry.compute.gfql.call import executor as call_executor

    nodes, edges = _case_frames("str")
    query = (
        "GRAPH g1 = GRAPH { MATCH (n)-[e]->(m) } "
        "GRAPH g2 = GRAPH { USE g1 CALL graphistry.graphblas.pagerank.write({directed: false}) } "
        "USE g2 MATCH (n) WHERE n.pagerank > 0 RETURN n.id, n.pagerank"
    )
    set_call_mode("strict")
    monkeypatch.setattr(
        call_executor,
        "_bridge_graph_for_offengine_call",
        lambda *args, **kwargs: pytest.fail("GraphBLAS pagerank write attempted an off-engine bridge"),
    )
    polars_graph = _polars_graph(nodes, edges)
    out = polars_graph.gfql(query, engine="polars")
    result_frame = out._nodes
    assert isinstance(result_frame, pl.DataFrame)
    assert list(result_frame.columns) == ["n.id", "n.pagerank"]
    oracle = _pandas_graph(nodes, edges).gfql(query, engine="pandas")
    want = sorted((r["n.id"], float(r["n.pagerank"])) for r in oracle._nodes.to_dict("records"))
    got = sorted((r["n.id"], float(r["n.pagerank"])) for r in result_frame.to_dicts())
    assert [k for k, _ in got] == [k for k, _ in want]
    for (_, a), (_, b) in zip(got, want):
        assert a == pytest.approx(b, abs=1e-12)


def test_multi_chunk_polars_frames_avoid_pandas_fallback(monkeypatch):
    nodes_a = pl.DataFrame({"id": ["a", "b"], "p": [9, 5]})
    nodes_b = pl.DataFrame({"id": ["c", "d"], "p": [1, 2]})
    edges_a = pl.DataFrame({"s": ["a"], "d": ["b"], "w": [1.0]})
    edges_b = pl.DataFrame({"s": ["a", "b", "c"], "d": ["b", "c", "d"], "w": [2.0, 0.5, 1.5]})
    nodes = pl.concat([nodes_a, nodes_b], rechunk=False)
    edges = pl.concat([edges_a, edges_b], rechunk=False)
    assert nodes["id"].n_chunks() > 1
    assert edges["s"].n_chunks() > 1
    assert edges["d"].n_chunks() > 1

    def _forbid(*args, **kwargs):
        raise AssertionError("pandas get_indexer fallback taken for Arrow-eligible multi-chunk Polars input")

    monkeypatch.setattr(pd.Index, "get_indexer", _forbid)
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    prepared = prepare_dense_graph_input(graph, False, {"weights": "w"}, plugin_name="GraphBLAS")
    assert [int(v) for v in prepared.pairs[:, 0]] == [0, 0, 1, 2]
    assert [int(v) for v in prepared.pairs[:, 1]] == [1, 1, 2, 3]


def test_multi_chunk_polars_pagerank_matches_single_chunk(monkeypatch):
    _require_graphblas()
    nodes = pl.concat(
        [pl.DataFrame({"id": ["a", "b"], "p": [9, 5]}), pl.DataFrame({"id": ["c", "d"], "p": [1, 2]})],
        rechunk=False,
    )
    edges = pl.concat(
        [
            pl.DataFrame({"s": ["a"], "d": ["b"], "w": [1.0]}),
            pl.DataFrame({"s": ["a", "b", "c"], "d": ["b", "c", "d"], "w": [2.0, 0.5, 1.5]}),
        ],
        rechunk=False,
    )
    monkeypatch.setattr(pd.Index, "get_indexer", lambda *args, **kwargs: pytest.fail("pandas fallback taken"))
    out = graphistry.nodes(nodes, "id").edges(edges, "s", "d").compute_graphblas(
        "pagerank", directed=False, weights="w"
    )
    assert isinstance(out._nodes, pl.DataFrame)
    single_nodes = pl.DataFrame({"id": ["a", "b", "c", "d"], "p": [9, 5, 1, 2]})
    single_edges = pl.DataFrame(
        {"s": ["a", "a", "b", "c"], "d": ["b", "b", "c", "d"], "w": [1.0, 2.0, 0.5, 1.5]}
    )
    oracle = graphistry.nodes(single_nodes, "id").edges(single_edges, "s", "d").compute_graphblas(
        "pagerank", directed=False, weights="w"
    )
    assert _sorted_values(out._nodes, "pagerank") == _sorted_values(oracle._nodes, "pagerank")


@pytest.mark.parametrize("pass_node_array", [False, True])
def test_chunked_arrow_arrays_avoid_pandas_fallback(monkeypatch, pass_node_array):
    import pyarrow as pa
    from graphistry.plugins import _cpu_graph_substrate as substrate

    def _to_chunked(array):
        split = max(1, len(array) // 2)
        return pa.chunked_array([array.slice(0, split), array.slice(split)])

    real_series_to_arrow = substrate.series_to_arrow
    monkeypatch.setattr(substrate, "series_to_arrow", lambda series: _to_chunked(real_series_to_arrow(series)))
    monkeypatch.setattr(pd.Index, "get_indexer", lambda *args, **kwargs: pytest.fail("pandas fallback taken"))

    node_series = pl.Series("id", ["a", "b", "c", "d"])
    source_series = pl.Series("s", ["a", "a", "b", "c"])
    destination_series = pl.Series("d", ["b", "b", "c", "d"])
    node_array = _to_chunked(real_series_to_arrow(node_series)) if pass_node_array else None
    source_ids, destination_ids = substrate._dense_endpoint_ids_pair(
        node_series,
        source_series,
        destination_series,
        node_array=node_array,
        plugin_name="GraphBLAS",
    )
    assert source_ids.tolist() == [0, 0, 1, 2]
    assert destination_ids.tolist() == [1, 1, 2, 3]


def test_mixed_endpoint_arrow_types_preserve_high_int64_and_avoid_pandas_fallback(monkeypatch):
    import pyarrow as pa
    from graphistry.plugins import _cpu_graph_substrate as substrate

    monkeypatch.setattr(pd.Index, "get_indexer", lambda *args, **kwargs: pytest.fail("pandas fallback taken"))

    # High int64 (>2^53) + float64 dst must map to [1], [0] rather than rounding to a self-loop [1], [1].
    nodes_hi = pl.Series("id", [2**53, 2**53 + 1], dtype=pl.Int64)
    src_hi = pl.Series("s", [2**53 + 1], dtype=pl.Int64)
    dst_hi = pl.Series("d", [float(2**53)], dtype=pl.Float64)
    s_ids, d_ids = substrate._dense_endpoint_ids_pair(nodes_hi, src_hi, dst_hi, plugin_name="GraphBLAS")
    assert s_ids.tolist() == [1]
    assert d_ids.tolist() == [0]

    # int32 src + int64 dst stays on Arrow without falling back to pandas.
    nodes_int = pl.Series("id", [10, 20, 30], dtype=pl.Int64)
    src_i32 = pl.Series("s", [10, 20], dtype=pl.Int32)
    dst_i64 = pl.Series("d", [20, 30], dtype=pl.Int64)
    s_ids, d_ids = substrate._dense_endpoint_ids_pair(nodes_int, src_i32, dst_i64, plugin_name="GraphBLAS")
    assert s_ids.tolist() == [0, 1]
    assert d_ids.tolist() == [1, 2]

    # 0-chunk empty pa.ChunkedArray stays on Arrow without raising ArrowInvalid.
    empty_chunked = pa.chunked_array([], type=pa.string())
    s_ids, d_ids = substrate._dense_endpoint_ids_pair(
        pl.Series("id", ["a", "b"]),
        empty_chunked,
        empty_chunked,
        plugin_name="GraphBLAS",
    )
    assert s_ids.tolist() == []
    assert d_ids.tolist() == []


def test_mixed_bool_int64_endpoints_match_baseline_dense_endpoint_ids():
    from graphistry.plugins import _cpu_graph_substrate as substrate

    nodes = pd.Series([0, 1, 2], dtype="int64")
    src = pd.Series([True, False], dtype="bool")
    dst = pd.Series([1, 2], dtype="int64")
    got_s, got_d = substrate._dense_endpoint_ids_pair(nodes, src, dst, plugin_name="GraphBLAS")
    want_s = substrate.dense_endpoint_ids(nodes, src, plugin_name="GraphBLAS")
    want_d = substrate.dense_endpoint_ids(nodes, dst, plugin_name="GraphBLAS")
    assert got_s.tolist() == want_s.tolist()
    assert got_d.tolist() == want_d.tolist()


def _capture_prepared(monkeypatch):
    from graphistry.plugins.graphblas import _conversion as gb_conv

    captured = []
    real_prepare = gb_conv.prepare_dense_graph_input

    def spy(*args, **kwargs):
        prepared = real_prepare(*args, **kwargs)
        captured.append(prepared)
        return prepared

    monkeypatch.setattr(gb_conv, "prepare_dense_graph_input", spy)
    return captured


def test_compute_graphblas_pagerank_never_materializes_lazy_pairs(monkeypatch):
    _require_graphblas()
    nodes, edges = _case_frames("str")
    graph = _polars_graph(nodes, edges)
    captured = _capture_prepared(monkeypatch)
    graph.compute_graphblas("pagerank", directed=False, weights="w")
    assert len(captured) == 1
    prepared = captured[0]
    assert prepared._pairs is None
    assert prepared.src_ids.tolist() == [0, 0, 1, 2]
    assert prepared.dst_ids.tolist() == [1, 1, 2, 3]
    pairs = prepared.pairs
    assert pairs.dtype == np.int64
    assert pairs.shape == (4, 2)
    assert pairs.flags.c_contiguous
    assert pairs.tolist() == [[0, 1], [0, 1], [1, 2], [2, 3]]
    assert prepared._pairs is pairs


@pytest.mark.parametrize("directed", [True, False])
def test_compute_graphblas_directed_modes_never_materialize_lazy_pairs(monkeypatch, directed):
    _require_graphblas()
    nodes, edges = _case_frames("str")
    graph = _polars_graph(nodes, edges)
    captured = _capture_prepared(monkeypatch)
    graph.compute_graphblas("pagerank", directed=directed, weights="w")
    assert captured and captured[0]._pairs is None


def test_betweenness_lightest_parallel_skips_lazy_pairs(monkeypatch):
    _require_graphblas_algorithms()
    nodes = {"id": ["a", "b", "c", "d"]}
    edges = {
        "s": ["a", "a", "b", "b", "c", "d"],
        "d": ["b", "b", "a", "b", "d", "d"],
        "w": [1.0, 2.0, 3.0, 4.0, 0.5, 1.5],
    }
    graph = _polars_graph(nodes, edges)
    captured = _capture_prepared(monkeypatch)
    graph.compute_graphblas("betweenness_centrality", directed=False, weights="w")
    assert captured and captured[0]._pairs is None


def test_use_vids_prepare_starts_with_lazy_pairs_and_builds_exact_shape():
    nodes = pl.DataFrame({"id": [0, 1, 2, 3]})
    edges = pl.DataFrame({"s": [0, 0, 1, 2], "d": [1, 1, 2, 3], "w": [1.0, 2.0, 0.5, 1.5]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    prepared = prepare_dense_graph_input(graph, True, {"weights": "w"}, plugin_name="GraphBLAS")
    assert prepared._pairs is None
    assert prepared.src_ids.tolist() == [0, 0, 1, 2]
    assert prepared.dst_ids.tolist() == [1, 1, 2, 3]
    pairs = prepared.pairs
    assert pairs.dtype == np.int64
    assert pairs.shape == (4, 2)
    assert pairs.flags.c_contiguous
    assert pairs.tolist() == [[0, 1], [0, 1], [1, 2], [2, 3]]


def test_empty_graph_lazy_pairs_shape():
    graph = _polars_graph(
        {"id": pl.Series([], dtype=pl.String)},
        {"s": pl.Series([], dtype=pl.String), "d": pl.Series([], dtype=pl.String)},
    )
    prepared = prepare_dense_graph_input(graph, False, {}, plugin_name="GraphBLAS")
    assert prepared._pairs is None
    pairs = prepared.pairs
    assert pairs.dtype == np.int64
    assert pairs.shape == (0, 2)
    assert pairs.flags.c_contiguous


def test_scipy_consumes_lazy_pairs():
    _require_dist("scipy")
    nodes, edges = _case_frames("str")
    got_out = _polars_graph(nodes, edges).compute_scipy("pagerank", directed=False, weights="w")
    want_out = _pandas_graph(nodes, edges).compute_scipy("pagerank", directed=False, weights="w")
    got = _sorted_values(got_out._nodes, "pagerank")
    want = _sorted_values(want_out._nodes, "pagerank")
    assert [k for k, _ in got] == [k for k, _ in want]
    for (_, a), (_, b) in zip(got, want):
        assert a == pytest.approx(b, abs=1e-12)


def test_igraph_consumes_lazy_pairs():
    pytest.importorskip("igraph")
    nodes, edges = _case_frames("str")
    got_out = _polars_graph(nodes, edges).compute_igraph("pagerank", directed=False)
    want_out = _pandas_graph(nodes, edges).compute_igraph("pagerank", directed=False)
    got = _sorted_values(got_out._nodes, "pagerank")
    want = _sorted_values(want_out._nodes, "pagerank")
    assert [k for k, _ in got] == [k for k, _ in want]
    for (_, a), (_, b) in zip(got, want):
        assert a == pytest.approx(b, abs=1e-12)


@pytest.mark.parametrize("int_dtype", [pl.Int64, pl.UInt64])
def test_float64_nodes_reject_lossy_int_gt_2p53_endpoints(int_dtype):
    nodes = pl.Series([float(2**53), 1.5], dtype=pl.Float64)
    src_miss = pl.Series([2**53 + 1], dtype=int_dtype)
    dst = pl.Series([1.5], dtype=pl.Float64)
    with pytest.raises(ValueError, match="unknown endpoint IDs"):
        _dense_endpoint_ids_pair(nodes, src_miss, dst, plugin_name="GraphBLAS")
    src_hit = pl.Series([2**53], dtype=int_dtype)
    src_ids, dst_ids = _dense_endpoint_ids_pair(nodes, src_hit, dst, plugin_name="GraphBLAS")
    assert src_ids.tolist() == [0]
    assert dst_ids.tolist() == [1]


def test_polars_float_nan_node_and_endpoint_parity_with_pandas():
    nodes_nan = pl.DataFrame({"id": pl.Series([1.0, float("nan")], dtype=pl.Float64)})
    edges_nan = pl.DataFrame(
        {"s": pl.Series([1.0], dtype=pl.Float64), "d": pl.Series([float("nan")], dtype=pl.Float64)}
    )
    with pytest.raises(ValueError, match="cannot preserve null node IDs"):
        prepare_dense_graph_input(
            graphistry.nodes(nodes_nan, "id").edges(edges_nan, "s", "d"),
            False,
            {},
            plugin_name="GraphBLAS",
        )

    nodes_ok = pl.Series([1.0, 2.0], dtype=pl.Float64)
    src_unknown_and_nan = pl.Series([99.0, float("nan")], dtype=pl.Float64)
    dst_ok = pl.Series([1.0, 2.0], dtype=pl.Float64)
    with pytest.raises(ValueError, match="cannot preserve null edge endpoint IDs"):
        _dense_endpoint_ids_pair(nodes_ok, src_unknown_and_nan, dst_ok, plugin_name="GraphBLAS")


def test_fallback_checks_null_before_duplicate_node_ids():
    token = object()
    nodes_obj = pd.Series([token, token, None], dtype=object)
    src = pd.Series([token], dtype=object)
    dst = pd.Series([token], dtype=object)
    with pytest.raises(ValueError, match="cannot preserve null node IDs"):
        _dense_endpoint_ids_pair(nodes_obj, src, dst, plugin_name="GraphBLAS")
    with pytest.raises(ValueError, match="cannot preserve null node IDs"):
        dense_endpoint_ids(nodes_obj, src, plugin_name="GraphBLAS")


def test_networkit_consumes_lazy_pairs():
    _require_dist("networkit")
    nodes, edges = _case_frames("str")
    got_out = _polars_graph(nodes, edges).compute_networkit("pagerank", directed=False)
    want_out = _pandas_graph(nodes, edges).compute_networkit("pagerank", directed=False)
    got = _sorted_values(got_out._nodes, "pagerank")
    want = _sorted_values(want_out._nodes, "pagerank")
    assert [k for k, _ in got] == [k for k, _ in want]
    for (_, a), (_, b) in zip(got, want):
        assert a == pytest.approx(b, abs=1e-12)


class _FakeOtelSpan:
    def __init__(self, name: str, attrs):
        self.name = name
        self.attrs = dict(attrs or {})

    def set_attribute(self, key: str, value) -> None:
        self.attrs[key] = value


def test_graphblas_conversion_otel_and_debug_logging(monkeypatch, caplog):
    _require_graphblas()
    import logging
    from contextlib import contextmanager
    import graphistry.plugins._cpu_graph_substrate as sub
    import graphistry.plugins.graphblas._conversion as conv

    spans = []

    @contextmanager
    def _fake_span(name: str, attrs=None):
        span = _FakeOtelSpan(name, attrs)
        spans.append(span)
        yield span

    monkeypatch.setattr(sub, "otel_enabled", lambda: True)
    monkeypatch.setattr(sub, "otel_span", _fake_span)
    monkeypatch.setattr(conv, "otel_enabled", lambda: True)
    monkeypatch.setattr(conv, "otel_span", _fake_span)

    nodes, edges = _case_frames("str")
    g = _polars_graph(nodes, edges)

    with caplog.at_level(logging.DEBUG, logger=conv.logger.name):
        conv._to_graphblas_with_data(g, directed=False, weights=None)
        gb_spans = [s for s in spans if s.name == "graphistry.plugins.graphblas.to_graphblas"]
        assert gb_spans[-1].attrs["graphistry.matrix_build_path"] == "ewise_add"
        assert gb_spans[-1].attrs["graphistry.pairs_materialized"] is False

        conv._to_graphblas_with_data(g, directed=False, weights="w", lightest_parallel_edge=True)
        gb_spans = [s for s in spans if s.name == "graphistry.plugins.graphblas.to_graphblas"]
        assert gb_spans[-1].attrs["graphistry.matrix_build_path"] == "ewise_add"

        conv._to_graphblas_with_data(g, directed=False, weights="w", lightest_parallel_edge=False)
        gb_spans = [s for s in spans if s.name == "graphistry.plugins.graphblas.to_graphblas"]
        assert gb_spans[-1].attrs["graphistry.matrix_build_path"] == "coo_2e"

        conv._to_graphblas_with_data(g, directed=True, weights="w")
        gb_spans = [s for s in spans if s.name == "graphistry.plugins.graphblas.to_graphblas"]
        assert gb_spans[-1].attrs["graphistry.matrix_build_path"] == "coo_directed"

    assert "matrix_build_path=ewise_add" in caplog.text
    assert "matrix_build_path=coo_2e" in caplog.text
    assert "matrix_build_path=coo_directed" in caplog.text


def test_graphblas_conversion_otel_disabled_creates_no_spans(monkeypatch):
    _require_graphblas()
    import graphistry.plugins._cpu_graph_substrate as sub
    import graphistry.plugins.graphblas._conversion as conv

    def _forbid(*_args, **_kwargs):
        raise AssertionError("otel_span must not be called when otel_enabled() is False")

    monkeypatch.setattr(sub, "otel_enabled", lambda: False)
    monkeypatch.setattr(sub, "otel_span", _forbid)
    monkeypatch.setattr(conv, "otel_enabled", lambda: False)
    monkeypatch.setattr(conv, "otel_span", _forbid)

    nodes, edges = _case_frames("str")
    conv._to_graphblas_with_data(_polars_graph(nodes, edges), directed=True, weights=None)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("kind", ["str", "fallback"])
def test_gfql_explain_surfaces_cpu_graph_conversion_for_graphblas_call(engine, kind):
    _require_graphblas()
    if kind == "str":
        nodes, edges = _case_frames("str")
        g = _pandas_graph(nodes, edges) if engine == "pandas" else _polars_graph(nodes, edges)
        expected_lookup = "arrow"
    elif engine == "polars":
        nodes, edges = _case_frames("categorical")
        g = _polars_graph(nodes, edges)
        expected_lookup = "pandas_fallback"
    else:
        t0, t1, t2 = object(), object(), object()
        g = graphistry.nodes(
            pd.DataFrame({"id": pd.Series([t0, t1, t2], dtype=object)}), "id"
        ).edges(
            pd.DataFrame(
                {
                    "s": pd.Series([t0, t1], dtype=object),
                    "d": pd.Series([t1, t2], dtype=object),
                }
            ),
            "s",
            "d",
        )
        expected_lookup = "pandas_fallback"

    report = g.gfql_explain("CALL graphistry.graphblas.pagerank() YIELD nodeId, pagerank")
    assert report["error"] is None
    assert report["used_index"] is False
    assert report["decision_code"] is None
    conv_steps = [s for s in report["steps"] if s.get("op") == "cpu_graph_conversion"]
    assert len(conv_steps) == 1
    step = conv_steps[0]
    assert step["plugin"] == "GraphBLAS"
    assert step["lookup_path"] == expected_lookup
    assert step["matrix_build_path"] == "coo_directed"
    assert step["pairs_materialized"] is False
    if expected_lookup == "pandas_fallback":
        assert step["fallback_reason"]
    else:
        assert step["fallback_reason"] is None
    assert step["node_dtype"]
    assert step["source_dtype"]
    assert step["destination_dtype"]
