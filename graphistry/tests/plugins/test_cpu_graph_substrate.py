"""Shared dense-ID and sparse edge builders for optional CPU graph plugins."""
from graphistry.tests.gpu_lanes import CUDF_LANE

import numpy as np
import os
import pandas as pd
import pytest

import graphistry
from graphistry.plugins._cpu_graph_substrate import (
    edge_multiplicity,
    prepare_dense_graph_input,
    simple_undirected_pairs,
    validate_nonnegative_finite_weights,
)
from graphistry.plugins.scipy import to_coo, to_csr


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("edges_only", [False, True])
def test_guard_output_columns_rejects_effective_node_binding(engine, edges_only):
    from graphistry.plugins._cpu_graph_substrate import guard_output_columns

    if engine == "pandas":
        nodes = pd.DataFrame({"id": ["a", "b"]})
        edges = pd.DataFrame({"src": ["a"], "dst": ["b"]})
    else:
        pl = pytest.importorskip("polars")
        nodes = pl.DataFrame({"id": ["a", "b"]})
        edges = pl.DataFrame({"src": ["a"], "dst": ["b"]})
    graph = graphistry.edges(edges, "src", "dst") if edges_only else graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    effective = graph.materialize_nodes() if edges_only else graph
    assert effective._node is not None

    with pytest.raises(ValueError, match="cannot overwrite the node ID column"):
        guard_output_columns(graph, effective._node, context="igraph betweenness")


def test_validate_nonnegative_finite_weights_accepts_missing_and_valid_weights():
    assert validate_nonnegative_finite_weights(None) is None
    assert validate_nonnegative_finite_weights(np.asarray([0.0, 1.5])) is None


@pytest.mark.parametrize("weights", [[-1.0], [np.nan], [np.inf], [-np.inf]])
def test_validate_nonnegative_finite_weights_rejects_negative_or_non_finite_values(weights):
    with pytest.raises(ValueError, match="finite and non-negative"):
        validate_nonnegative_finite_weights(np.asarray(weights), context="PageRank")


def test_prepare_dense_graph_input_maps_ids_and_extracts_weights():
    graph = graphistry.nodes(pd.DataFrame({"id": ["z", "a", "m"]}), "id").edges(
        pd.DataFrame({"s": ["a", "z"], "d": ["m", "a"], "w": [2.5, 4.0]}),
        "s", "d",
    )
    prepared = prepare_dense_graph_input(graph, use_vids=False, params={"weights": "w"})

    assert prepared.row_vids.tolist() == [0, 1, 2]
    assert prepared.pairs.tolist() == [[1, 2], [0, 1]]
    assert prepared.pairs.flags.c_contiguous
    assert prepared.weight_values.tolist() == [2.5, 4.0]


def test_prepare_dense_graph_input_validates_vids_and_weight_lengths():
    graph = graphistry.nodes(pd.DataFrame({"id": [1, 2]}), "id").edges(
        pd.DataFrame({"s": [1], "d": [2]}), "s", "d"
    )
    with pytest.raises(ValueError, match="from 0 through N-1"):
        prepare_dense_graph_input(graph, use_vids=True, params={})
    with pytest.raises(ValueError, match="one value per edge"):
        prepare_dense_graph_input(graph, use_vids=False, params={"weights": [1, 2]})


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_use_vids_accepts_int32_endpoints(engine):
    if engine == "pandas":
        nodes = pd.DataFrame({"id": pd.Series([0, 1], dtype="Int32")})
        edges = pd.DataFrame({
            "s": pd.Series([0], dtype="Int32"),
            "d": pd.Series([1], dtype="Int32"),
        })
        graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    else:
        pl = pytest.importorskip("polars")
        nodes = pl.DataFrame({"id": pl.Series("id", [0, 1], dtype=pl.Int32)})
        edges = pl.DataFrame({
            "s": pl.Series("s", [0], dtype=pl.Int32),
            "d": pl.Series("d", [1], dtype=pl.Int32),
        })
        graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")

    prepared = prepare_dense_graph_input(graph, use_vids=True, params={})

    assert prepared.row_vids.tolist() == [0, 1]
    assert prepared.pairs.tolist() == [[0, 1]]


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize(
    "endpoint_kind,exception",
    [
        ("fractional", TypeError),
        ("string", TypeError),
        ("boolean", TypeError),
        ("null", ValueError),
    ],
)
def test_use_vids_rejects_non_integer_and_null_endpoints(engine, endpoint_kind, exception):
    if engine == "pandas":
        nodes = pd.DataFrame({"id": np.asarray([0, 1], dtype=np.int32)})
        source = pd.Series([0], dtype=np.int32)
        destinations = {
            "fractional": pd.Series([0.5], dtype=np.float64),
            "string": pd.Series(["1"], dtype="string"),
            "boolean": pd.Series([True], dtype=bool),
            "null": pd.Series([pd.NA], dtype="Int32"),
        }
        edges = pd.DataFrame({"s": source, "d": destinations[endpoint_kind]})
        graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    else:
        pl = pytest.importorskip("polars")
        nodes = pl.DataFrame({"id": pl.Series("id", [0, 1], dtype=pl.Int32)})
        source = pl.Series("s", [0], dtype=pl.Int32)
        destinations = {
            "fractional": pl.Series("d", [0.5], dtype=pl.Float64),
            "string": pl.Series("d", ["1"], dtype=pl.String),
            "boolean": pl.Series("d", [True], dtype=pl.Boolean),
            "null": pl.Series("d", [None], dtype=pl.Int32),
        }
        edges = pl.DataFrame([source, destinations[endpoint_kind]])
        graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")

    with pytest.raises(exception):
        prepare_dense_graph_input(graph, use_vids=True, params={})


@pytest.mark.skipif(not CUDF_LANE, reason="Requires TEST_CUDF=1")
def test_use_vids_cudf_endpoint_dtypes():
    import cudf

    nodes = cudf.DataFrame({"id": cudf.Series([0, 1], dtype="int32")})
    valid_edges = cudf.DataFrame({
        "s": cudf.Series([0], dtype="int32"),
        "d": cudf.Series([1], dtype="int32"),
    })
    graph = graphistry.nodes(nodes, "id").edges(valid_edges, "s", "d")
    prepared = prepare_dense_graph_input(graph, use_vids=True, params={})
    assert prepared.pairs.tolist() == [[0, 1]]

    invalid_cases = [
        (cudf.Series([0.5], dtype="float64"), TypeError),
        (cudf.Series(["1"], dtype="str"), TypeError),
        (cudf.Series([None], dtype="int32"), ValueError),
    ]
    for destination, error in invalid_cases:
        edges = cudf.DataFrame({"s": cudf.Series([0], dtype="int32"), "d": destination})
        graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
        with pytest.raises(error):
            prepare_dense_graph_input(graph, use_vids=True, params={})

    computed = graphistry.nodes(nodes, "id").edges(valid_edges, "s", "d").compute_igraph(
        "pagerank", use_vids=True
    )
    laid_out = graphistry.nodes(nodes, "id").edges(valid_edges, "s", "d").layout_igraph(
        "circle", use_vids=True
    )
    assert isinstance(computed._nodes, cudf.DataFrame)
    assert isinstance(laid_out._nodes, cudf.DataFrame)


def test_edge_multiplicity_and_simple_undirected_builders():
    pairs = np.asarray([[0, 1], [0, 1], [1, 0], [2, 2]], dtype=np.int64)
    unique, counts = edge_multiplicity(pairs)
    assert unique.tolist() == [[0, 1], [1, 0], [2, 2]]
    assert counts.tolist() == [2, 1, 1]
    assert simple_undirected_pairs(pairs).tolist() == [[0, 1], [2, 2]]


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_guard_output_columns_rejects_default_id_without_materializing(engine):
    from graphistry.plugins._cpu_graph_substrate import guard_output_columns

    if engine == "pandas":
        edges = pd.DataFrame({"src": ["a"], "dst": ["b"]})
    else:
        pl = pytest.importorskip("polars")
        edges = pl.DataFrame({"src": ["a"], "dst": ["b"]})
    graph = graphistry.edges(edges, "src", "dst")

    with pytest.raises(ValueError, match="cannot overwrite the node ID column"):
        guard_output_columns(graph, "id")


def test_guard_output_columns_checks_all_result_columns():
    from graphistry.plugins._cpu_graph_substrate import guard_output_columns

    graph = graphistry.nodes(pd.DataFrame({"id": [0]}), "id").edges(
        pd.DataFrame({"src": [0], "dst": [0]}), "src", "dst"
    )
    with pytest.raises(ValueError, match="'dst'.*edge endpoint"):
        guard_output_columns(graph, ["score", "dst"], context="igraph hits")


@pytest.mark.parametrize(
    "nodes,ends,message",
    [
        (["a", "a"], ["a"], "duplicate node IDs are not supported by test"),
        (["a", None], ["a"], "test cannot preserve null node IDs"),
        (["a", "b"], ["a", None], "test cannot preserve null edge endpoint IDs"),
        (["a", "b"], ["missing"], "unknown endpoint IDs"),
    ],
)
def test_dense_endpoint_ids_fallback_preserves_validation_contract(monkeypatch, nodes, ends, message):
    from graphistry.plugins import _cpu_graph_substrate as substrate

    import pyarrow as pa

    def unsupported_arrow_conversion(_series):
        raise pa.ArrowNotImplementedError("exercise pandas fallback")

    monkeypatch.setattr(substrate, "series_to_arrow", unsupported_arrow_conversion)

    with pytest.raises(ValueError, match=message):
        substrate.dense_endpoint_ids(pd.Series(nodes), pd.Series(ends), plugin_name="test")

def test_prepare_dense_graph_input_reports_missing_weight_column():
    graph = graphistry.nodes(pd.DataFrame({"id": ["a", "b"]}), "id").edges(
        pd.DataFrame({"s": ["a"], "d": ["b"]}), "s", "d"
    )

    with pytest.raises(ValueError, match="weight column 'missing' is missing"):
        prepare_dense_graph_input(graph, use_vids=False, params={"weights": "missing"})

def test_edge_multiplicity_rejects_non_pair_array():
    with pytest.raises(ValueError, match=r"edge pairs must have shape \(E, 2\)"):
        edge_multiplicity(np.asarray([0, 1], dtype=np.int64))

@pytest.mark.parametrize(
    "nodes,ends,message",
    [
        (["a", "a"], ["a"], "duplicate node IDs are not supported by test"),
        (["a", None], ["a"], "test cannot preserve null node IDs"),
        (["a", "b"], ["a", None], "test cannot preserve null edge endpoint IDs"),
        (["a", "b"], ["missing"], "unknown endpoint IDs"),
    ],
)
def test_dense_endpoint_ids_arrow_validation_contract(nodes, ends, message):
    from graphistry.plugins._cpu_graph_substrate import dense_endpoint_ids

    with pytest.raises(ValueError, match=message):
        dense_endpoint_ids(pd.Series(nodes), pd.Series(ends), plugin_name="test")

def test_prepare_dense_graph_input_requires_both_bound_tables():
    graph = graphistry.nodes(pd.DataFrame({"id": ["a"]}), "id")

    with pytest.raises(ValueError, match="require bound node and edge tables"):
        prepare_dense_graph_input(graph, use_vids=False, params={})

def test_prepare_dense_graph_input_rejects_non_integer_node_ids_when_using_vids():
    graph = graphistry.nodes(pd.DataFrame({"id": ["a", "b"]}), "id").edges(
        pd.DataFrame({"s": ["a"], "d": ["b"]}), "s", "d"
    )

    with pytest.raises(ValueError, match="use_vids=True requires dense non-negative integer node IDs"):
        prepare_dense_graph_input(graph, use_vids=True, params={})

def test_prepare_dense_graph_input_rejects_unknown_dense_vid_endpoint():
    graph = graphistry.nodes(pd.DataFrame({"id": [0, 1]}), "id").edges(
        pd.DataFrame({"s": [0], "d": [2]}), "s", "d"
    )

    with pytest.raises(ValueError, match="edge endpoint ID is not present in node IDs"):
        prepare_dense_graph_input(graph, use_vids=True, params={})


class _FakeSpan:
    def __init__(self, name: str, attrs):
        self.name = name
        self.attrs = dict(attrs or {})

    def set_attribute(self, key: str, value) -> None:
        self.attrs[key] = value


def test_cpu_substrate_otel_and_debug_logging_arrow_fallback_and_vids(monkeypatch, caplog):
    import logging
    from contextlib import contextmanager
    import graphistry.plugins._cpu_graph_substrate as sub
    from graphistry.compute.gfql.index.api import index_trace

    spans = []

    @contextmanager
    def _fake_otel_span(name: str, attrs=None):
        span = _FakeSpan(name, attrs)
        spans.append(span)
        yield span

    monkeypatch.setattr(sub, "otel_enabled", lambda: True)
    monkeypatch.setattr(sub, "otel_span", _fake_otel_span)

    with caplog.at_level(logging.DEBUG, logger=sub.logger.name):
        # 1. Arrow fast path + lazy pairs materialization
        g_str = graphistry.nodes(pd.DataFrame({"id": ["a", "b"]}), "id").edges(
            pd.DataFrame({"s": ["a"], "d": ["b"]}), "s", "d"
        )
        with index_trace() as steps:
            prepared = prepare_dense_graph_input(g_str, use_vids=False, params={}, plugin_name="test_plugin")
            assert len(steps) == 1
            assert steps[0]["op"] == "cpu_graph_conversion"
            assert steps[0]["lookup_path"] == "arrow"
            assert steps[0]["fallback_reason"] is None
            assert steps[0]["pairs_materialized"] is False
            _ = prepared.pairs
            assert steps[0]["pairs_materialized"] is True

        assert spans[-2].name == "graphistry.plugins.cpu_substrate.prepare_dense_graph_input"
        assert spans[-2].attrs["graphistry.lookup_path"] == "arrow"
        assert spans[-2].attrs["graphistry.pairs_materialized"] is False
        assert spans[-1].name == "graphistry.plugins.cpu_substrate.materialize_pairs"
        assert spans[-1].attrs["graphistry.pairs_materialized"] is True
        assert "lookup_path=arrow" in caplog.text
        assert "materialized DenseGraphInput.pairs" in caplog.text

        # 2. pandas_fallback path (opaque Python objects)
        t0, t1 = object(), object()
        g_obj = graphistry.nodes(pd.DataFrame({"id": pd.Series([t0, t1], dtype=object)}), "id").edges(
            pd.DataFrame({"s": pd.Series([t0], dtype=object), "d": pd.Series([t1], dtype=object)}), "s", "d"
        )
        with index_trace() as fallback_steps:
            prepare_dense_graph_input(g_obj, use_vids=False, params={}, plugin_name="test_plugin")
        assert len(fallback_steps) == 1
        assert fallback_steps[0]["lookup_path"] == "pandas_fallback"
        assert fallback_steps[0]["fallback_reason"] is not None
        assert fallback_steps[0]["node_dtype"] == "object"
        assert spans[-1].attrs["graphistry.lookup_path"] == "pandas_fallback"
        assert spans[-1].attrs["graphistry.fallback_reason"]
        assert "lookup_path=pandas_fallback" in caplog.text

        # 3. dense_endpoint_ids directly (arrow + pandas_fallback)
        sub.dense_endpoint_ids(pd.Series(["a", "b"]), pd.Series(["b"]), plugin_name="test_plugin")
        assert spans[-1].name == "graphistry.plugins.cpu_substrate.dense_endpoint_ids"
        assert spans[-1].attrs["graphistry.lookup_path"] == "arrow"

        sub.dense_endpoint_ids(pd.Series([t0, t1], dtype=object), pd.Series([t1], dtype=object), plugin_name="test_plugin")
        assert spans[-1].name == "graphistry.plugins.cpu_substrate.dense_endpoint_ids"
        assert spans[-1].attrs["graphistry.lookup_path"] == "pandas_fallback"
        assert spans[-1].attrs["graphistry.fallback_reason"]

        # 4. use_vids=True path
        g_vids = graphistry.nodes(pd.DataFrame({"id": [0, 1]}), "id").edges(
            pd.DataFrame({"s": [0], "d": [1]}), "s", "d"
        )
        with index_trace() as vid_steps:
            prepare_dense_graph_input(g_vids, use_vids=True, params={}, plugin_name="test_plugin")
        assert vid_steps[0]["lookup_path"] == "vids"
        assert spans[-1].attrs["graphistry.lookup_path"] == "vids"


def test_cpu_substrate_otel_zero_overhead_when_disabled(monkeypatch, caplog):
    import logging
    import graphistry.plugins._cpu_graph_substrate as sub

    def _forbid_otel_span(*_args, **_kwargs):
        raise AssertionError("otel_span must not be called when otel_enabled() is False")

    def _forbid_dtype_format(*_args, **_kwargs):
        raise AssertionError("_series_dtype_str must not be called when tracing, spans, and debug are disabled")

    monkeypatch.setattr(sub, "otel_enabled", lambda: False)
    monkeypatch.setattr(sub, "otel_span", _forbid_otel_span)
    monkeypatch.setattr(sub, "_series_dtype_str", _forbid_dtype_format)

    g = graphistry.nodes(pd.DataFrame({"id": ["a", "b"]}), "id").edges(
        pd.DataFrame({"s": ["a"], "d": ["b"]}), "s", "d"
    )
    with caplog.at_level(logging.INFO, logger=sub.logger.name):
        prepared = prepare_dense_graph_input(g, use_vids=False, params={}, plugin_name="test_plugin")
        _ = prepared.pairs
        sub.dense_endpoint_ids(pd.Series(["a", "b"]), pd.Series(["a"]), plugin_name="test_plugin")
    assert caplog.records == []


def test_cpu_substrate_polars_enum_dtype_redacts_categories(monkeypatch, caplog):
    pl = pytest.importorskip("polars")
    import logging
    from contextlib import contextmanager
    import graphistry.plugins._cpu_graph_substrate as sub
    from graphistry.compute.gfql.index.api import index_trace

    spans = []

    @contextmanager
    def _fake_otel_span(name: str, attrs=None):
        span = _FakeSpan(name, attrs)
        spans.append(span)
        yield span

    monkeypatch.setattr(sub, "otel_enabled", lambda: True)
    monkeypatch.setattr(sub, "otel_span", _fake_otel_span)

    secret = "UNUSED_CONTROL_37"
    dtype = pl.Enum(["A", "B", secret])
    nodes = pl.DataFrame({"id": pl.Series(["A", "B"], dtype=dtype)})
    edges = pl.DataFrame(
        {
            "s": pl.Series(["A"], dtype=dtype),
            "d": pl.Series(["B"], dtype=dtype),
        }
    )
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")

    with caplog.at_level(logging.DEBUG, logger=sub.logger.name):
        with index_trace() as steps:
            prepare_dense_graph_input(g, False, {}, plugin_name="test_plugin")
        sub.dense_endpoint_ids(nodes["id"], edges["s"], plugin_name="test_plugin")

    assert len(steps) == 1
    assert steps[0]["node_dtype"] == "Enum"
    assert steps[0]["source_dtype"] == "Enum"
    assert steps[0]["destination_dtype"] == "Enum"
    assert secret not in str(steps)
    assert secret not in caplog.text
    assert secret not in str([s.attrs for s in spans])
    assert spans[0].attrs["graphistry.node_dtype"] == "Enum"
    assert spans[0].attrs["graphistry.source_dtype"] == "Enum"
    assert spans[0].attrs["graphistry.destination_dtype"] == "Enum"
    assert spans[-1].attrs["graphistry.node_dtype"] == "Enum"
    assert spans[-1].attrs["graphistry.endpoint_dtype"] == "Enum"


def test_graphblas_conversion_paths_otel_and_trace_step(monkeypatch, caplog):
    import logging
    from contextlib import contextmanager
    import graphistry.plugins._cpu_graph_substrate as sub
    import graphistry.plugins.graphblas._conversion as conv
    from graphistry.compute.gfql.index.api import index_trace

    class _FakeMatrix:
        def __init__(self, shape):
            self.shape = shape

        @property
        def T(self):
            return self

        def ewise_add(self, _other, op=None):
            return self

        def new(self):
            return self

        @classmethod
        def from_coo(cls, rows, cols, vals, nrows=0, ncols=0, dtype=None, dup_op=None):
            return cls((nrows, ncols))

    class _FakeBinary:
        min = "min"
        plus = "plus"

    class _FakeDtypes:
        FP64 = "FP64"

    class _FakeGB:
        Matrix = _FakeMatrix
        binary = _FakeBinary
        dtypes = _FakeDtypes

    spans = []

    @contextmanager
    def _fake_otel_span(name: str, attrs=None):
        span = _FakeSpan(name, attrs)
        spans.append(span)
        yield span

    monkeypatch.setattr(conv, "_graphblas", lambda: _FakeGB)
    monkeypatch.setattr(sub, "otel_enabled", lambda: True)
    monkeypatch.setattr(sub, "otel_span", _fake_otel_span)
    monkeypatch.setattr(conv, "otel_enabled", lambda: True)
    monkeypatch.setattr(conv, "otel_span", _fake_otel_span)

    g = graphistry.nodes(pd.DataFrame({"id": ["a", "b"]}), "id").edges(
        pd.DataFrame({"s": ["a"], "d": ["b"], "w": [1.5]}), "s", "d"
    )
    with caplog.at_level(logging.DEBUG, logger=conv.logger.name):
        for directed, weights, lightest, want_path in [
            (False, None, False, "ewise_add"),
            (False, "w", True, "ewise_add"),
            (False, "w", False, "coo_2e"),
            (True, "w", False, "coo_directed"),
        ]:
            with index_trace() as steps:
                conv._to_graphblas_with_data(
                    g, directed=directed, weights=weights, lightest_parallel_edge=lightest
                )
            assert len(steps) == 1
            assert steps[0]["op"] == "cpu_graph_conversion"
            assert steps[0]["plugin"] == "GraphBLAS"
            assert steps[0]["lookup_path"] == "arrow"
            assert steps[0]["matrix_build_path"] == want_path
            assert steps[0]["pairs_materialized"] is False
            gb_spans = [s for s in spans if s.name == "graphistry.plugins.graphblas.to_graphblas"]
            assert gb_spans[-1].attrs["graphistry.matrix_build_path"] == want_path
            assert gb_spans[-1].attrs["graphistry.pairs_materialized"] is False

    assert "matrix_build_path=ewise_add" in caplog.text
    assert "matrix_build_path=coo_2e" in caplog.text
    assert "matrix_build_path=coo_directed" in caplog.text


def test_fallback_reason_redacts_user_ids(monkeypatch, caplog):
    from contextlib import contextmanager
    import logging
    from graphistry.compute.gfql.index.api import index_trace
    import graphistry.plugins._cpu_graph_substrate as sub

    sentinel = "secret_user_email@example.com"
    spans = []

    class _FakeSpan:
        def __init__(self, name, attrs):
            self.name = name
            self.attrs = dict(attrs or {})

        def set_attribute(self, key, value):
            self.attrs[key] = value

    @contextmanager
    def _fake_otel_span(name, attrs=None):
        span = _FakeSpan(name, attrs)
        spans.append(span)
        yield span

    monkeypatch.setattr(sub, "otel_enabled", lambda: True)
    monkeypatch.setattr(sub, "otel_span", _fake_otel_span)

    nodes = pd.Series([1, sentinel], dtype="object")
    src = pd.Series([1], dtype="object")
    dst = pd.Series([sentinel], dtype="object")
    g = graphistry.nodes(pd.DataFrame({"id": nodes}), "id").edges(
        pd.DataFrame({"s": src, "d": dst}), "s", "d"
    )
    with caplog.at_level(logging.DEBUG, logger=sub.logger.name):
        with index_trace() as steps:
            sub.prepare_dense_graph_input(g, False, {}, plugin_name="igraph")

    assert len(steps) == 1
    assert steps[0]["lookup_path"] == "pandas_fallback"
    assert steps[0]["fallback_reason"] == "arrow_index_in:ArrowInvalid"
    assert sentinel not in str(steps[0]["fallback_reason"])
    assert sentinel not in caplog.text
    for span in spans:
        for val in span.attrs.values():
            assert sentinel not in str(val)


def test_dense_graph_input_pairs_emits_otel_span(monkeypatch):
    from contextlib import contextmanager
    import graphistry.plugins._cpu_graph_substrate as sub

    spans = []

    class _FakeSpan:
        def __init__(self, name, attrs):
            self.name = name
            self.attrs = dict(attrs or {})

        def set_attribute(self, key, value):
            self.attrs[key] = value

    @contextmanager
    def _fake_otel_span(name, attrs=None):
        span = _FakeSpan(name, attrs)
        spans.append(span)
        yield span

    monkeypatch.setattr(sub, "otel_enabled", lambda: True)
    monkeypatch.setattr(sub, "otel_span", _fake_otel_span)

    g = graphistry.nodes(pd.DataFrame({"id": ["a", "b"]}), "id").edges(
        pd.DataFrame({"s": ["a"], "d": ["b"]}), "s", "d"
    )
    data = sub.prepare_dense_graph_input(g, False, {}, plugin_name="igraph")
    assert not any(s.name == "graphistry.plugins.cpu_substrate.materialize_pairs" for s in spans)

    _ = data.pairs
    mat_spans = [s for s in spans if s.name == "graphistry.plugins.cpu_substrate.materialize_pairs"]
    assert len(mat_spans) == 1
    assert mat_spans[0].attrs["graphistry.plugin"] == "igraph"
    assert mat_spans[0].attrs["graphistry.pairs_materialized"] is True
    assert mat_spans[0].attrs["graphistry.edge_count"] == 1

    # Accessing pairs a second time should not emit another span
    _ = data.pairs
    mat_spans = [s for s in spans if s.name == "graphistry.plugins.cpu_substrate.materialize_pairs"]
    assert len(mat_spans) == 1


def test_compute_graphblas_triangles_emits_otel_debug_and_trace(monkeypatch, caplog):
    from contextlib import contextmanager
    import logging
    from graphistry.compute.gfql.index.api import index_trace
    import graphistry.plugins._cpu_graph_substrate as sub
    import graphistry.plugins.graphblas as gb_mod

    spans = []

    class _FakeSpan:
        def __init__(self, name, attrs):
            self.name = name
            self.attrs = dict(attrs or {})

        def set_attribute(self, key, value):
            self.attrs[key] = value

    @contextmanager
    def _fake_otel_span(name, attrs=None):
        span = _FakeSpan(name, attrs)
        spans.append(span)
        yield span

    class _FakeMatrix:
        @staticmethod
        def from_coo(*args, **kwargs):
            return _FakeMatrix()

    class _FakeGB:
        Matrix = _FakeMatrix
        dtypes = type("D", (), {"FP64": "FP64"})
        binary = type("B", (), {"plus": "plus"})

    monkeypatch.setattr(gb_mod, "_graphblas", lambda: _FakeGB)
    monkeypatch.setattr(gb_mod, "_triangle_counts", lambda _adj: np.array([1, 1, 1], dtype=np.int64))
    monkeypatch.setattr(sub, "otel_enabled", lambda: True)
    monkeypatch.setattr(sub, "otel_span", _fake_otel_span)
    monkeypatch.setattr(gb_mod, "otel_enabled", lambda: True)
    monkeypatch.setattr(gb_mod, "otel_span", _fake_otel_span)

    g = graphistry.nodes(pd.DataFrame({"id": ["a", "b", "c"]}), "id").edges(
        pd.DataFrame({"s": ["a", "b", "c"], "d": ["b", "c", "a"]}), "s", "d"
    )
    with caplog.at_level(logging.DEBUG, logger=gb_mod.logger.name):
        with index_trace() as steps:
            out = g.compute_graphblas("triangles")

    assert "triangles" in out._nodes.columns
    assert len(steps) == 1
    assert steps[0]["op"] == "cpu_graph_conversion"
    assert steps[0]["matrix_build_path"] == "coo_2e"
    assert steps[0]["pairs_materialized"] is True
    gb_spans = [s for s in spans if s.name == "graphistry.plugins.graphblas.to_graphblas"]
    assert len(gb_spans) == 1
    assert gb_spans[0].attrs["graphistry.matrix_build_path"] == "coo_2e"
    assert gb_spans[0].attrs["graphistry.pairs_materialized"] is True
    assert "matrix_build_path=coo_2e" in caplog.text
    assert "pairs_materialized=True" in caplog.text


def test_gfql_explain_ignores_cpu_graph_conversion_for_index_summary(monkeypatch):
    from graphistry.compute.gfql.index.api import record_cpu_graph_conversion

    g = graphistry.nodes(pd.DataFrame({"id": ["a", "b"]}), "id").edges(
        pd.DataFrame({"s": ["a"], "d": ["b"]}), "s", "d"
    )
    orig_gfql = g.gfql

    def _gfql_with_conversion(*args, **kwargs):
        res = orig_gfql(*args, **kwargs)
        record_cpu_graph_conversion(
            plugin="GraphBLAS",
            lookup_path="arrow",
            fallback_reason=None,
            node_dtype="object",
            source_dtype="object",
            destination_dtype="object",
            matrix_build_path="ewise_add",
            pairs_materialized=False,
        )
        return res

    monkeypatch.setattr(g, "gfql", _gfql_with_conversion)
    report = g.gfql_explain("MATCH (a)-[e]->(b) RETURN b.id")
    assert report["error"] is None
    assert report["used_index"] is False
    assert any(s.get("op") == "cpu_graph_conversion" for s in report["steps"])
    # Verify record_cpu_graph_conversion is a no-op outside index_trace()
    assert (
        record_cpu_graph_conversion(
            plugin="GraphBLAS",
            lookup_path="arrow",
            fallback_reason=None,
            node_dtype="object",
            source_dtype="object",
            destination_dtype="object",
        )
        is None
    )


def test_gfql_explain_call_graphblas_mocked(monkeypatch):
    import graphistry.plugins.graphblas as gb_mod
    import graphistry.plugins.graphblas._conversion as conv

    class _FakeMatrix:
        nrows = 2
        nvals = 1

        @staticmethod
        def from_coo(*args, **kwargs):
            return _FakeMatrix()

        def ewise_add(self, other, op=None):
            return self

        @property
        def T(self):
            return self

    class _FakeGB:
        Matrix = _FakeMatrix
        dtypes = type("D", (), {"FP64": "FP64"})
        binary = type("B", (), {"plus": "plus", "any": "any"})

    monkeypatch.setattr(conv, "_graphblas", lambda: _FakeGB)
    monkeypatch.setattr(gb_mod, "_graphblas", lambda: _FakeGB)
    monkeypatch.setattr(gb_mod, "_pagerank", lambda *_args, **_kwargs: np.array([0.5, 0.5], dtype=np.float64))

    g = graphistry.nodes(pd.DataFrame({"id": ["a", "b"]}), "id").edges(
        pd.DataFrame({"s": ["a"], "d": ["b"]}), "s", "d"
    )
    report = g.gfql_explain("CALL graphistry.graphblas.pagerank.write()")
    assert report["error"] is None
    assert report["used_index"] is False
    conv_steps = [s for s in report["steps"] if s.get("op") == "cpu_graph_conversion"]
    assert len(conv_steps) == 1
    assert conv_steps[0]["plugin"] == "GraphBLAS"
    assert conv_steps[0]["lookup_path"] == "arrow"
    assert conv_steps[0]["matrix_build_path"] == "coo_directed"
    assert conv_steps[0]["pairs_materialized"] is False
