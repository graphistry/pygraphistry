"""Regression tests for exact integer width narrowing in Polars GFQL hops (#2820)."""

import pandas as pd
import pytest

import graphistry
from graphistry.compute.gfql.index import index_trace, with_index_policy
from graphistry.tests.gpu_lanes import POLARS_GPU_LANE

pl = pytest.importorskip("polars")

POLARS_ENGINES = [
    "polars",
    pytest.param("polars-gpu", marks=pytest.mark.skipif(not POLARS_GPU_LANE, reason="GPU lane")),
]


def _make_graph(node_ids, node_dtype, edge_rows, seed_ids, seed_dtype="uint64"):
    nodes = pd.DataFrame({"id": pd.Series(node_ids, dtype=node_dtype)})
    edges = pd.DataFrame(
        {
            "s": pd.Series([row[0] for row in edge_rows], dtype=edge_rows[0][3]),
            "d": pd.Series([row[1] for row in edge_rows], dtype=edge_rows[0][3]),
            "eid": pd.Series([row[2] for row in edge_rows], dtype="int64"),
        }
    )
    seeds = pd.DataFrame({"id": pd.Series(seed_ids, dtype=seed_dtype)})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d").bind(edge="eid")
    return g, nodes, edges, seeds


@pytest.mark.parametrize("engine", POLARS_ENGINES)
@pytest.mark.parametrize(
    ("missing_dst", "node_dtype", "expected_node_pl"),
    [
        (2**32, "uint32", pl.UInt32),
        (11, "uint32", pl.UInt32),
        (2**32, "uint64", pl.UInt64),
    ],
)
@pytest.mark.parametrize("policy", ["off", pytest.param("force", marks=pytest.mark.route_engaged("index-hop"))])
def test_polars_hop_missing_wide_destination_and_controls_2820(
    engine, missing_dst, node_dtype, expected_node_pl, policy
):
    g, nodes, edges, seeds = _make_graph(
        [10], node_dtype, [(10, missing_dst, 10, "uint64")], [10]
    )
    orig_nodes, orig_edges = g._nodes, g._edges
    expected = g.hop(seeds, hops=1, direction="forward", engine="pandas")

    with index_trace() as trace:
        out = with_index_policy(g, policy).hop(
            seeds, hops=1, direction="forward", engine=engine
        )

    assert len(out._nodes) == len(expected._nodes) == 0
    assert len(out._edges) == len(expected._edges) == 0
    assert out._nodes.schema["id"] == expected_node_pl
    assert out._edges.schema["s"] == pl.UInt64
    assert out._edges.schema["d"] == pl.UInt64
    assert g._nodes is orig_nodes and g._edges is orig_edges
    assert str(nodes["id"].dtype) == node_dtype
    assert str(edges["d"].dtype) == "uint64"
    assert str(seeds["id"].dtype) == "uint64"

    hop_steps = [step for step in trace if step.get("op") == "hop"]
    if policy == "off":
        assert hop_steps == []
    else:
        assert any(
            step.get("path") == "scan" and step.get("decision_code") == "index_path_unavailable"
            for step in hop_steps
        )


@pytest.mark.parametrize("engine", POLARS_ENGINES)
@pytest.mark.parametrize("direction", ["forward", "reverse", "undirected"])
@pytest.mark.parametrize("hops", [1, 2])
@pytest.mark.parametrize("policy", ["off", pytest.param("force", marks=pytest.mark.route_engaged("index-hop"))])
def test_polars_hop_no_wraparound_to_zero_and_keeps_matching_edge_2820(
    engine, direction, hops, policy
):
    if direction == "reverse":
        edge_rows = [(2**32, 10, 100, "uint64"), (20, 10, 200, "uint64")]
    else:
        edge_rows = [(10, 2**32, 100, "uint64"), (10, 20, 200, "uint64")]
    g, _nodes, _edges, seeds = _make_graph(
        [0, 10, 20], "uint32", edge_rows, [10, 2**32]
    )
    expected = g.hop(seeds, hops=hops, direction=direction, engine="pandas")

    with index_trace() as trace:
        out = with_index_policy(g, policy).hop(
            seeds, hops=hops, direction=direction, engine=engine
        )

    assert sorted(out._nodes["id"].to_list()) == sorted(expected._nodes["id"].tolist())
    assert sorted(out._nodes["id"].to_list()) == [10, 20]
    assert 0 not in out._nodes["id"].to_list()
    assert out._edges["eid"].to_list() == [200]
    assert out._nodes.schema["id"] == pl.UInt32
    assert out._edges.schema["s"] == pl.UInt64
    assert out._edges.schema["d"] == pl.UInt64

    hop_steps = [step for step in trace if step.get("op") == "hop"]
    if policy == "off":
        assert hop_steps == []
    else:
        assert any(
            step.get("path") == "scan" and step.get("decision_code") == "index_path_unavailable"
            for step in hop_steps
        )


def test_polars_hop_signed_overflow_and_nullable_zero_no_false_match_2820():
    nodes = pl.DataFrame({"id": pl.Series([None, 0, 10, 20], dtype=pl.Int32)})
    edges = pl.DataFrame(
        {
            "s": pl.Series([10, 10, 10], dtype=pl.Int64),
            "d": pl.Series([2**32, -(2**31) - 1, 20], dtype=pl.Int64),
            "eid": pl.Series([100, 101, 200], dtype=pl.Int64),
        }
    )
    seeds = pl.DataFrame({"id": pl.Series([10, 2**32], dtype=pl.Int64)})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d").bind(edge="eid")

    out = with_index_policy(g, "off").hop(seeds, hops=2, direction="forward", engine="polars")
    assert sorted(out._nodes["id"].to_list()) == [10, 20]
    assert out._edges["eid"].to_list() == [200]
    assert out._nodes.schema["id"] == pl.Int32


@pytest.mark.parametrize("engine", POLARS_ENGINES)
@pytest.mark.parametrize("hops, expected", [(1, [11]), (2, [11, 12])])
def test_polars_hop_keeps_an_explicit_target_wider_than_the_node_ids(engine, hops, expected):
    nodes = pd.DataFrame({"id": pd.Series([0, 10], dtype="uint32")})
    edges = pd.DataFrame({
        "s": pd.Series([10, 10], dtype="uint64"),
        "d": pd.Series([2**32, 0], dtype="uint64"),
        "eid": [11, 12],
    })
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    seeds = pd.DataFrame({"id": pd.Series([10], dtype="uint32")})
    target = pd.DataFrame({"id": pd.Series([2**32], dtype="uint64")})
    out = g.hop(seeds, hops=hops, direction="forward", target_wave_front=target, engine=engine)
    baseline = g.hop(seeds, hops=hops, direction="forward", target_wave_front=target, engine="pandas")
    assert sorted(out._edges["eid"].to_list()) == expected
    assert sorted(baseline._edges["eid"].tolist()) == expected


def test_id_join_dtype_picks_a_lossless_integer_type_or_keeps_the_node_type():
    import polars as pl
    from graphistry.compute.gfql.lazy.engine.polars.dtypes import id_join_dtype

    assert id_join_dtype(pl.UInt32, pl.UInt64, None) == pl.UInt64
    assert id_join_dtype(pl.Int64, pl.Int32) == pl.Int64
    assert id_join_dtype(pl.Int8, pl.UInt32) == pl.Int64
    assert id_join_dtype(pl.UInt8, pl.Int8) == pl.Int16
    assert id_join_dtype(pl.Int64, pl.UInt64) == pl.Int64
    assert id_join_dtype(pl.UInt64, pl.Int8) == pl.UInt64
    assert id_join_dtype(pl.String, pl.Int64) == pl.String
    assert id_join_dtype(pl.Int64, pl.Float64) == pl.Int64


def _edge_ids(g, seeds, engine, **kwargs):
    return sorted(g.hop(seeds, engine=engine, **kwargs)._edges["eid"].to_list())


@pytest.mark.parametrize("engine", POLARS_ENGINES)
@pytest.mark.parametrize("hops", [1, 2])
def test_polars_hop_seeds_wider_than_the_graph_keep_graph_dtypes(engine, hops):
    nodes = pd.DataFrame({"id": pd.Series([1, 2, 3], dtype="int32")})
    edges = pd.DataFrame({"s": pd.Series([1, 2], dtype="int32"), "d": pd.Series([2, 3], dtype="int32"), "eid": [11, 12]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    seeds = pd.DataFrame({"id": pd.Series([1, 2**40], dtype="int64")})
    out = g.hop(seeds, hops=hops, direction="forward", engine=engine)
    assert sorted(out._edges["eid"].to_list()) == [11, 12][:hops]
    assert str(out._nodes.schema["id"]) == "Int32"
    assert str(out._edges.schema["s"]) == "Int32"


@pytest.mark.parametrize("engine", POLARS_ENGINES)
@pytest.mark.parametrize("hops", [1, 2])
def test_polars_hop_unsigned_edge_above_signed_node_range_matches_nothing(engine, hops):
    nodes = pd.DataFrame({"id": pd.Series([0, 10, -1], dtype="int64")})
    edges = pd.DataFrame({
        "s": pd.Series([10, 10, 2**64 - 1], dtype="uint64"),
        "d": pd.Series([2**63, 0, 10], dtype="uint64"),
        "eid": [11, 12, 13],
    })
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    seeds = pd.DataFrame({"id": pd.Series([10, -1], dtype="int64")})
    assert _edge_ids(g, seeds, engine, hops=hops, direction="forward") == [12]


@pytest.mark.parametrize("engine", POLARS_ENGINES)
def test_polars_hop_float_seeds_do_not_wrap_a_wide_endpoint(engine):
    nodes = pd.DataFrame({"id": pd.Series([0, 10], dtype="uint32")})
    edges = pd.DataFrame({"s": pd.Series([10], dtype="uint64"), "d": pd.Series([2**32], dtype="uint64"), "eid": [11]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    seeds = pd.DataFrame({"id": pd.Series([10.0], dtype="float64")})
    out = g.hop(seeds, hops=1, direction="forward", engine=engine)
    assert out._edges["eid"].to_list() == []
    assert out._nodes["id"].to_list() == []


def test_polars_hop_labels_and_source_match_with_wider_edges_keep_node_dtype():
    nodes = pd.DataFrame({"id": pd.Series([0, 10, 20], dtype="uint32"), "kind": ["a", "b", "a"]})
    edges = pd.DataFrame({"s": pd.Series([10, 0], dtype="uint64"), "d": pd.Series([0, 20], dtype="uint64"), "eid": [11, 12]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    seeds = pd.DataFrame({"id": pd.Series([10], dtype="uint32")})
    labeled = g.hop(seeds, hops=2, direction="forward", label_node_hops="h", engine="polars")
    assert str(labeled._nodes.schema["id"]) == "UInt32"
    assert dict(zip(labeled._nodes["id"].to_list(), labeled._nodes["h"].to_list())) == {10: None, 0: 1, 20: 2}
    matched = g.hop(seeds, hops=2, direction="forward", source_node_match={"kind": "b"}, engine="polars")
    assert sorted(matched._edges["eid"].to_list()) == [11]
    assert str(matched._nodes.schema["id"]) == "UInt32"


_CAST_CASES = [
    ("UInt64", "Int64", [2**63 - 1, 2**63, 2**64 - 1], [2**63 - 1, None, None]),
    ("Int64", "UInt64", [-1, 0, 2**63 - 1], [None, 0, 2**63 - 1]),
    ("Int64", "Int32", [-2**31 - 1, -2**31, 2**31 - 1, 2**31, None], [None, -2**31, 2**31 - 1, None, None]),
    ("UInt8", "Int8", [127, 128], [127, None]),
    ("Int8", "UInt64", [-1, 5], [None, 5]),
    ("UInt64", "UInt32", [2**32, 5], [None, 5]),
    ("UInt8", "Int16", [0, 255], [0, 255]),
]


@pytest.mark.parametrize(
    "gpu", [False, pytest.param(True, marks=pytest.mark.skipif(not POLARS_GPU_LANE, reason="GPU lane"))]
)
@pytest.mark.parametrize("source, target, values, expected", _CAST_CASES)
def test_cast_id_expr_nulls_integers_the_target_cannot_hold(gpu, source, target, values, expected):
    import polars as pl
    from graphistry.compute.gfql.lazy.engine.polars.dtypes import cast_id_expr

    by_name = {str(dt): dt for dt in (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64)}
    source_dtype, target_dtype = by_name[source], by_name[target]
    plan = pl.DataFrame({"x": pl.Series(values, dtype=source_dtype)}).lazy().select(cast_id_expr("x", source_dtype, target_dtype))
    out = plan.collect(engine="gpu") if gpu else plan.collect()
    assert out.schema["x"] == target_dtype
    assert out["x"].to_list() == expected


@pytest.mark.parametrize("engine", POLARS_ENGINES)
@pytest.mark.parametrize("hops", [1, 2])
def test_polars_hop_target_wider_than_the_graph_matches_pandas(engine, hops):
    nodes = pd.DataFrame({"id": pd.Series([1, 2, 3], dtype="int32")})
    edges = pd.DataFrame({"s": pd.Series([1, 2], dtype="int32"), "d": pd.Series([2, 3], dtype="int32"), "eid": [11, 12]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    seeds = pd.DataFrame({"id": pd.Series([1], dtype="int32")})
    target = pd.DataFrame({"id": pd.Series([3, 2**40], dtype="int64")})
    kwargs = dict(hops=hops, direction="forward", target_wave_front=target)
    expected = sorted(g.hop(seeds, engine="pandas", **kwargs)._edges["eid"].tolist())
    assert _edge_ids(g, seeds, engine, **kwargs) == expected


@pytest.mark.parametrize("hops", [1, 2])
def test_polars_hop_unsigned_edge_above_signed_node_range_matches_pandas(hops):
    nodes = pd.DataFrame({"id": pd.Series([0, 10, -1], dtype="int64")})
    edges = pd.DataFrame({
        "s": pd.Series([10, 10, 2**64 - 1], dtype="uint64"),
        "d": pd.Series([2**63, 0, 10], dtype="uint64"),
        "eid": [11, 12, 13],
    })
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    seeds = pd.DataFrame({"id": pd.Series([10, -1], dtype="int64")})
    assert sorted(g.hop(seeds, hops=hops, direction="forward", engine="pandas")._edges["eid"].tolist()) == [12]
