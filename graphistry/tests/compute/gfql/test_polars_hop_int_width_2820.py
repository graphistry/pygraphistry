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
@pytest.mark.parametrize("policy", ["off", "force"])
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
@pytest.mark.parametrize("policy", ["off", "force"])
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
