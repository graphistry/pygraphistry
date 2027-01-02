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


def test_dense_endpoint_ids_categorical_stays_arrow_native(monkeypatch):
    from graphistry.plugins import _cpu_graph_substrate as substrate

    def _forbid_pandas_fallback(_series):
        raise AssertionError("unexpected pandas fallback")

    monkeypatch.setattr(substrate, "series_to_numpy", _forbid_pandas_fallback)

    nodes = pd.Series(pd.Categorical(["a", "b", "c"], categories=["a", "b", "c"]))
    src = pd.Series(pd.Categorical(["c", "a"], categories=["c", "b", "a"]))
    dst = pd.Series(pd.Categorical(["b", "c"], categories=["b", "c", "a"]))

    assert substrate.dense_endpoint_ids(nodes, src, plugin_name="test").tolist() == [2, 0]
    src_ids, dst_ids = substrate._dense_endpoint_ids_pair(nodes, src, dst, plugin_name="test")
    assert src_ids.tolist() == [2, 0]
    assert dst_ids.tolist() == [1, 2]


def test_dense_endpoint_ids_string_view_and_dict_string_view_stay_arrow_native(monkeypatch):
    import pyarrow as pa
    from graphistry.plugins import _cpu_graph_substrate as substrate

    def _forbid_pandas_fallback(_series):
        raise AssertionError("unexpected pandas fallback")

    monkeypatch.setattr(substrate, "series_to_numpy", _forbid_pandas_fallback)

    sv_nodes = pd.Series(pa.array(["n0", "n1", "n2"], type=pa.string_view()), dtype=pd.ArrowDtype(pa.string_view()))
    sv_src = pd.Series(pa.array(["n2", "n0"], type=pa.string_view()), dtype=pd.ArrowDtype(pa.string_view()))
    sv_dst = pd.Series(pa.array(["n1", "n2"], type=pa.string_view()), dtype=pd.ArrowDtype(pa.string_view()))

    assert substrate.dense_endpoint_ids(sv_nodes, sv_src, plugin_name="test").tolist() == [2, 0]
    src_ids, dst_ids = substrate._dense_endpoint_ids_pair(sv_nodes, sv_src, sv_dst, plugin_name="test")
    assert src_ids.tolist() == [2, 0]
    assert dst_ids.tolist() == [1, 2]

    dict_sv_nodes = pa.array(["n0", "n1", "n2"], type=pa.string_view()).dictionary_encode()
    assert substrate.dense_endpoint_ids(sv_nodes, sv_src, node_array=dict_sv_nodes, plugin_name="test").tolist() == [
        2,
        0,
    ]


def test_prepare_dense_graph_input_categorical_and_string_view_stay_arrow_native(monkeypatch):
    import pyarrow as pa
    from graphistry.plugins import _cpu_graph_substrate as substrate

    def _forbid_pandas_fallback(_series):
        raise AssertionError("unexpected pandas fallback")

    monkeypatch.setattr(substrate, "series_to_numpy", _forbid_pandas_fallback)

    cat_graph = graphistry.nodes(
        pd.DataFrame({"id": pd.Categorical(["a", "b", "c"], categories=["a", "b", "c"])}), "id"
    ).edges(
        pd.DataFrame({
            "s": pd.Categorical(["c", "a"], categories=["c", "b", "a"]),
            "d": pd.Categorical(["b", "c"], categories=["b", "c", "a"]),
        }),
        "s",
        "d",
    )
    prepared_cat = prepare_dense_graph_input(cat_graph, use_vids=False, params={})
    assert prepared_cat.pairs.tolist() == [[2, 1], [0, 2]]

    sv_type = pd.ArrowDtype(pa.string_view())
    sv_graph = graphistry.nodes(
        pd.DataFrame({"id": pd.Series(pa.array(["x", "y"], type=pa.string_view()), dtype=sv_type)}), "id"
    ).edges(
        pd.DataFrame({
            "s": pd.Series(pa.array(["y"], type=pa.string_view()), dtype=sv_type),
            "d": pd.Series(pa.array(["x"], type=pa.string_view()), dtype=sv_type),
        }),
        "s",
        "d",
    )
    prepared_sv = prepare_dense_graph_input(sv_graph, use_vids=False, params={})
    assert prepared_sv.pairs.tolist() == [[1, 0]]


@pytest.mark.parametrize("node_dtype", [np.int64, np.uint64])
def test_dense_endpoint_ids_int_uint_nodes_vs_float64_endpoints(node_dtype):
    from graphistry.plugins._cpu_graph_substrate import _dense_endpoint_ids_pair, dense_endpoint_ids

    exact_val = 2**53
    unrepresentable = 2**53 + 1
    nodes = pd.Series(np.asarray([exact_val, unrepresentable], dtype=node_dtype))
    endpoints_hit = pd.Series(np.asarray([float(exact_val)], dtype=np.float64))

    assert dense_endpoint_ids(nodes, endpoints_hit, plugin_name="test").tolist() == [0]
    s_ids, d_ids = _dense_endpoint_ids_pair(nodes, endpoints_hit, endpoints_hit, plugin_name="test")
    assert s_ids.tolist() == [0]
    assert d_ids.tolist() == [0]

    nodes_only_big = pd.Series(np.asarray([unrepresentable], dtype=node_dtype))
    with pytest.raises(ValueError, match="unknown endpoint IDs"):
        dense_endpoint_ids(nodes_only_big, endpoints_hit, plugin_name="test")


def test_dense_endpoint_ids_chunked_node_array():
    import pyarrow as pa
    from graphistry.plugins._cpu_graph_substrate import dense_endpoint_ids

    nodes = pd.Series(["a", "b", "c"])
    ends = pd.Series(["c", "a"])
    chunked = pa.chunked_array([pa.array(["a", "b"]), pa.array(["c"])])
    assert dense_endpoint_ids(nodes, ends, node_array=chunked, plugin_name="test").tolist() == [2, 0]

    chunked_sv = pa.chunked_array([
        pa.array(["a", "b"], type=pa.string_view()),
        pa.array(["c"], type=pa.string_view()),
    ])
    assert dense_endpoint_ids(nodes, ends, node_array=chunked_sv, plugin_name="test").tolist() == [2, 0]

    chunked_dict_sv = pa.chunked_array([
        pa.array(["a", "b"], type=pa.string_view()).dictionary_encode(),
        pa.array(["c"], type=pa.string_view()).dictionary_encode(),
    ])
    assert dense_endpoint_ids(nodes, ends, node_array=chunked_dict_sv, plugin_name="test").tolist() == [2, 0]


def test_dense_endpoint_ids_empty_categorical_and_string_view():
    import pyarrow as pa
    from graphistry.plugins._cpu_graph_substrate import _dense_endpoint_ids_pair, dense_endpoint_ids

    sv_type = pd.ArrowDtype(pa.string_view())
    empty_sv = pd.Series(pa.array([], type=pa.string_view()), dtype=sv_type)
    assert dense_endpoint_ids(empty_sv, empty_sv, plugin_name="test").tolist() == []
    s_ids, d_ids = _dense_endpoint_ids_pair(empty_sv, empty_sv, empty_sv, plugin_name="test")
    assert s_ids.tolist() == []
    assert d_ids.tolist() == []

    empty_cat = pd.Series(pd.Categorical([], categories=["a", "b"]))
    assert dense_endpoint_ids(empty_cat, empty_cat, plugin_name="test").tolist() == []
    s_ids, d_ids = _dense_endpoint_ids_pair(empty_cat, empty_cat, empty_cat, plugin_name="test")
    assert s_ids.tolist() == []
    assert d_ids.tolist() == []


def test_dense_endpoint_ids_rejects_string_binary_vs_numeric_mismatch():
    import pyarrow as pa
    from graphistry.plugins._cpu_graph_substrate import _dense_endpoint_ids_pair, dense_endpoint_ids

    cat_nodes = pd.Series(pd.Categorical(["01", "2"]))
    int_endpoints = pd.Series([1, 2], dtype=np.int64)
    with pytest.raises(ValueError, match="unknown endpoint IDs"):
        dense_endpoint_ids(cat_nodes, int_endpoints, plugin_name="test")
    with pytest.raises(ValueError, match="unknown endpoint IDs"):
        _dense_endpoint_ids_pair(cat_nodes, int_endpoints, int_endpoints, plugin_name="test")

    sv_nodes = pd.Series(pa.array(["01", "2"], type=pa.string_view()), dtype=pd.ArrowDtype(pa.string_view()))
    with pytest.raises(ValueError, match="unknown endpoint IDs"):
        dense_endpoint_ids(sv_nodes, int_endpoints, plugin_name="test")
    with pytest.raises(ValueError, match="unknown endpoint IDs"):
        _dense_endpoint_ids_pair(sv_nodes, int_endpoints, int_endpoints, plugin_name="test")

    # Mixed source/destination types where one matches and one mismatches
    str_endpoints = pd.Series(["01", "2"])
    with pytest.raises(ValueError, match="unknown endpoint IDs"):
        _dense_endpoint_ids_pair(cat_nodes, str_endpoints, int_endpoints, plugin_name="test")


def test_normalize_arrow_id_array_promotes_dict_string_and_binary_to_large():
    import pyarrow as pa
    from graphistry.plugins._cpu_graph_substrate import _normalize_arrow_id_array

    dict_str = pa.array(["a", "b", "a"], type=pa.string()).dictionary_encode()
    norm_str = _normalize_arrow_id_array(dict_str)
    assert norm_str.type == pa.large_string()
    assert norm_str.to_pylist() == ["a", "b", "a"]

    dict_bin = pa.array([b"a", b"b", b"a"], type=pa.binary()).dictionary_encode()
    norm_bin = _normalize_arrow_id_array(dict_bin)
    assert norm_bin.type == pa.large_binary()
    assert norm_bin.to_pylist() == [b"a", b"b", b"a"]

    chunked_dict_str = pa.chunked_array([dict_str, dict_str])
    norm_chunked = _normalize_arrow_id_array(chunked_dict_str)
    assert norm_chunked.type == pa.large_string()
    assert norm_chunked.to_pylist() == ["a", "b", "a", "a", "b", "a"]


def test_normalize_arrow_id_array_falls_back_when_view_cast_unsupported(
    monkeypatch,
):
    import pyarrow as pa
    import pyarrow.compute as pc
    from graphistry.plugins import _cpu_graph_substrate as substrate

    real_cast = pc.cast

    def _reject_view_cast(arr, target_type, *args, **kwargs):
        if str(arr.type) in ("string_view", "binary_view") and arr.type != target_type:
            raise pa.ArrowNotImplementedError(
                f"Unsupported cast from {arr.type} to {target_type} using function cast"
            )
        return real_cast(arr, target_type, *args, **kwargs)

    def _forbid_pandas_fallback(_series):
        raise AssertionError("unexpected pandas fallback")

    sv_nodes = pd.Series(pa.array(["n0", "n1", "n2"], type=pa.string_view()), dtype=pd.ArrowDtype(pa.string_view()))
    sv_src = pd.Series(pa.array(["n2", "n0"], type=pa.string_view()), dtype=pd.ArrowDtype(pa.string_view()))

    monkeypatch.setattr(substrate.pc, "cast", _reject_view_cast)
    monkeypatch.setattr(substrate, "series_to_numpy", _forbid_pandas_fallback)

    assert substrate.dense_endpoint_ids(sv_nodes, sv_src, plugin_name="test").tolist() == [2, 0]

    dict_sv = pa.array(["n0", "n1", "n2"], type=pa.string_view()).dictionary_encode()
    assert substrate.dense_endpoint_ids(sv_nodes, sv_src, node_array=dict_sv, plugin_name="test").tolist() == [2, 0]

    sv_chunked_nulls = pa.chunked_array([pa.array(["a", None], type=pa.string_view()), pa.array([], type=pa.string_view())])
    norm_sv_chunked = substrate._normalize_arrow_id_array(sv_chunked_nulls)
    assert norm_sv_chunked.type == pa.large_string()
    assert norm_sv_chunked.to_pylist() == ["a", None]

    sv_empty = pa.array([], type=pa.string_view())
    norm_sv_empty = substrate._normalize_arrow_id_array(sv_empty)
    assert norm_sv_empty.type == pa.large_string()
    assert norm_sv_empty.to_pylist() == []

    bv = pa.array([b"a", b"b"], type=pa.binary_view())
    norm_bv = substrate._normalize_arrow_id_array(bv)
    assert norm_bv.type == pa.large_binary()
    assert norm_bv.to_pylist() == [b"a", b"b"]

    dict_bv = pa.chunked_array([bv.dictionary_encode()])
    norm_dict_bv = substrate._normalize_arrow_id_array(dict_bv)
    assert norm_dict_bv.type == pa.large_binary()
    assert norm_dict_bv.to_pylist() == [b"a", b"b"]
