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


def _polars_frames(ids, src, dst):
    pl = pytest.importorskip("polars")
    return pl.DataFrame({"id": ids}), pl.DataFrame({"s": src, "d": dst})


def _force_threads(monkeypatch, pl, value):
    monkeypatch.setattr(pl, "thread_pool_size", lambda: value)


@pytest.mark.parametrize(
    "ids,src,dst",
    [
        (["z", "a", "m"], ["a", "z", "a"], ["m", "a", "z"]),
        ([10, 30, 20], [30, 10, 30], [20, 10, 30]),
        ([0, 1], [0, 1], [1, 0]),
    ],
)
def test_polars_replace_strict_fast_path_matches_arrow(monkeypatch, ids, src, dst):
    pl = pytest.importorskip("polars")
    nodes, edges = _polars_frames(ids, src, dst)
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")

    _force_threads(monkeypatch, pl, 8)
    fast = prepare_dense_graph_input(graph, use_vids=False, params={})

    _force_threads(monkeypatch, pl, 1)
    arrow = prepare_dense_graph_input(graph, use_vids=False, params={})

    assert fast.src_ids.dtype == np.int64 and fast.dst_ids.dtype == np.int64
    assert fast.src_ids.ndim == 1 and fast.dst_ids.ndim == 1
    assert fast.src_ids.flags.c_contiguous and fast.dst_ids.flags.c_contiguous
    assert np.array_equal(fast.src_ids, arrow.src_ids)
    assert np.array_equal(fast.dst_ids, arrow.dst_ids)


def test_polars_replace_strict_fast_path_engages_only_with_threads(monkeypatch):
    pl = pytest.importorskip("polars")
    from graphistry.plugins import _cpu_graph_substrate as substrate

    nodes, edges = _polars_frames(["a", "b"], ["b"], ["a"])
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    engaged = []
    original = substrate._polars_replace_strict_pair

    def spy(*args, **kwargs):
        out = original(*args, **kwargs)
        engaged.append(out is not None)
        return out

    monkeypatch.setattr(substrate, "_polars_replace_strict_pair", spy)

    _force_threads(monkeypatch, pl, 1)
    prepare_dense_graph_input(graph, use_vids=False, params={})
    assert engaged == [False]

    _force_threads(monkeypatch, pl, 8)
    prepare_dense_graph_input(graph, use_vids=False, params={})
    assert engaged == [False, True]


@pytest.mark.parametrize(
    "ids,src,dst,message",
    [
        (["a", "a"], ["a"], ["a"], "duplicate node IDs are not supported by test"),
        (["a", None], ["a"], ["a"], "test cannot preserve null node IDs"),
        (["a", "b"], ["a"], [None], "test cannot preserve null edge endpoint IDs"),
        (["a", "b"], ["a"], ["missing"], "unknown endpoint IDs"),
    ],
)
def test_polars_replace_strict_validation_contract(monkeypatch, ids, src, dst, message):
    pl = pytest.importorskip("polars")
    nodes, edges = _polars_frames(ids, src, dst)
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    _force_threads(monkeypatch, pl, 8)
    with pytest.raises(ValueError, match=message):
        prepare_dense_graph_input(graph, use_vids=False, params={}, plugin_name="test")


def test_polars_replace_strict_empty_nodes_rejects_edges(monkeypatch):
    pl = pytest.importorskip("polars")
    nodes = pl.DataFrame({"id": pl.Series([], dtype=pl.String)})
    edges = pl.DataFrame({"s": ["a"], "d": ["a"]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    _force_threads(monkeypatch, pl, 8)
    with pytest.raises(ValueError, match="unknown endpoint IDs"):
        prepare_dense_graph_input(graph, use_vids=False, params={})


def test_polars_replace_strict_empty_edges(monkeypatch):
    pl = pytest.importorskip("polars")
    nodes = pl.DataFrame({"id": ["a", "b"]})
    edges = pl.DataFrame({
        "s": pl.Series([], dtype=pl.String),
        "d": pl.Series([], dtype=pl.String),
    })
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    _force_threads(monkeypatch, pl, 8)
    out = prepare_dense_graph_input(graph, use_vids=False, params={})
    assert out.src_ids.shape == (0,) and out.dst_ids.shape == (0,)
    assert out.src_ids.dtype == np.int64 and out.dst_ids.dtype == np.int64
