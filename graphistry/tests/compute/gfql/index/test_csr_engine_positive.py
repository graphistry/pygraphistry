"""Observe actual host builder selection through native frame entry points."""

import numpy as np
import pytest
from graphistry.Engine import Engine
from graphistry.compute.gfql.index import build
from graphistry.compute.gfql.index.registry import EDGE_OUT_ADJ


@pytest.mark.parametrize("engine", [Engine.POLARS, Engine.POLARS_GPU])
@pytest.mark.parametrize("size", [99_999, 100_000, 100_001])
def test_polars_host_csr(monkeypatch, engine, size):
    monkeypatch.delenv("GFQL_POLARS_CSR_MIN_ROWS", raising=False)
    pl = pytest.importorskip("polars")
    keys = np.random.default_rng(2730).permutation(np.arange(size, dtype=np.int64))
    frame = pl.DataFrame({"id": keys, "src": keys // 8, "dst": np.arange(size)})
    calls = []
    helper = build._csr_from_keys_polars

    def spy(values):
        result = helper(values)
        calls.append(result is not None)
        return result

    monkeypatch.setattr(build, "_csr_from_keys_polars", spy)
    adj = build.build_adjacency_index(frame, EDGE_OUT_ADJ, "src", "dst", None, engine, ("src", "dst"))
    node = build.build_node_id_index(frame, "id", engine)
    prop = build.build_property_index(frame, "src", engine)
    assert calls == [size >= 100_000] * 3
    assert node is not None and prop is not None
    np.testing.assert_array_equal(keys[node.row_positions], np.arange(size))
    for idx in (adj, prop):
        np.testing.assert_array_equal(keys[idx.row_positions] // 8, np.arange(size) // 8)
        np.testing.assert_array_equal(np.sort(idx.row_positions), np.arange(size))


@pytest.mark.parametrize("engine", [Engine.POLARS, Engine.POLARS_GPU])
@pytest.mark.parametrize("setting,expected", [("6", False), ("5", True), ("4", True), ("0", True), ("off", False)])
def test_host_sort_override(monkeypatch, engine, setting, expected):
    pl = pytest.importorskip("polars")
    monkeypatch.setenv("GFQL_POLARS_CSR_MIN_ROWS", setting)
    frame = pl.DataFrame({"src": [3, None, 1, 3, 2, 1], "dst": list(range(6))})
    calls = []
    helper = build._csr_from_keys_polars

    def spy(values):
        result = helper(values)
        calls.append((len(values), result is not None))
        return result

    monkeypatch.setattr(build, "_csr_from_keys_polars", spy)
    adj = build.build_adjacency_index(frame, EDGE_OUT_ADJ, "src", "dst", None, engine, ("src", "dst"))
    assert calls == [(5, expected)]
    np.testing.assert_array_equal(adj.keys_sorted, [1, 2, 3])
    np.testing.assert_array_equal(adj.group_offsets, [0, 2, 3, 5])
    assert sorted(adj.row_positions[:2]) == [2, 5]
    assert list(adj.row_positions[2:3]) == [4]
    assert sorted(adj.row_positions[3:]) == [0, 3]


@pytest.mark.parametrize("bad", ["", "-1", "1.5", "true", "１２", "1_000", "9223372036854775808", "9" * 100])
def test_host_sort_invalid_only_when_eligible(monkeypatch, bad):
    monkeypatch.setenv("GFQL_POLARS_CSR_MIN_ROWS", bad)
    for values, engine in [([1, 1, 2], Engine.POLARS), ([2, 1], Engine.PANDAS), ([2., 1.], Engine.POLARS)]:
        keys, _, _ = build._csr_from_keys(np.array(values), np, engine=engine)
        np.testing.assert_array_equal(keys, [1, 2])
    with pytest.raises(ValueError, match="GFQL_POLARS_CSR_MIN_ROWS"):
        build._csr_from_keys(np.array([2, 1]), np, engine=Engine.POLARS)


def test_host_sort_optional_dependency(monkeypatch):
    import sys

    monkeypatch.setenv("GFQL_POLARS_CSR_MIN_ROWS", "0")
    monkeypatch.setitem(sys.modules, "polars", None)
    keys, offsets, positions = build._csr_from_keys(np.array([2, 1]), np, engine=Engine.POLARS)
    np.testing.assert_array_equal(keys, [1, 2])
    np.testing.assert_array_equal(offsets, [0, 1, 2])
    np.testing.assert_array_equal(positions, [1, 0])


def test_host_sort_retry_and_prepared_query(monkeypatch):
    import graphistry

    pl = pytest.importorskip("polars")
    edges = pl.DataFrame({"src": [0, 0, 1], "dst": [2, 1, 2], "eid": [10, 11, 12]})
    nodes = pl.DataFrame({"id": [0, 1, 2]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst", edge="eid")
    setting = "GFQL_POLARS_CSR_MIN_ROWS"
    monkeypatch.setenv(setting, "typo")
    forward = graph.gfql_index_edges("forward", "polars")
    with pytest.raises(ValueError, match=setting):
        forward.gfql_index_edges("reverse", "polars")
    assert set(forward.show_indexes()["kind"]) == {"edge_out_adj"}

    monkeypatch.setenv(setting, "off")
    prepared = forward.gfql_index_edges("reverse", "polars").create_index("node_id", engine="polars")
    assert set(prepared.show_indexes()["kind"]) == {"edge_out_adj", "edge_in_adj", "node_id"}
    monkeypatch.setenv(setting, "typo")
    query = "MATCH (a)-[e]->(b) WHERE b.id IN [2] RETURN e.eid AS eid ORDER BY eid"
    for policy in ("use", "off"):
        result = prepared.gfql(query, engine="polars", index_policy=policy)
        assert result._nodes["eid"].to_list() == [10, 12]
