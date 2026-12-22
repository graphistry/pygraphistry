"""User columns that look like pandas merge suffixes (``pos_x``, ``pos_y``) survive traversal unchanged (#2795)."""
from graphistry.tests.gpu_lanes import POLARS_GPU_LANE
from graphistry.tests.gpu_lanes import CUDF_LANE

import pandas as pd
import pytest

import graphistry
from graphistry.compute.ast import e_forward, e_reverse, e_undirected, n


_ENGINES = ["pandas", "cudf", "polars", "polars-gpu"]

# 1 -> 2 -> 3, plus 4 -> 1, which no forward query from node 1 reaches
_NODES = pd.DataFrame({
    "id": [1, 2, 3, 4],
    "pos": [4, 5, 6, 7],
    "pos_x": [1.0, None, 3.0, 4.0],
    "pos_y": [10, 20, 30, 40],
    "tag_x": ["a", "b", None, "d"],
    "tag_y": ["p", "q", "r", "s"],
})
_EDGES = pd.DataFrame({
    "s": [1, 2, 4],
    "d": [2, 3, 1],
    "val": [1, 2, 3],
    "val_x": [7, 8, 9],
    "val_y": [70.0, None, 90.0],
})

_QUERIES = {
    "one hop": ([n({"id": 1}), e_forward(), n()], [1, 2], [7]),
    "two hops": ([n({"id": 1}), e_forward(hops=2), n()], [1, 2, 3], [7, 8]),
    "two hops reverse": ([n({"id": 3}), e_reverse(hops=2), n()], [1, 2, 3], [7, 8]),
    "one hop undirected": ([n({"id": 1}), e_undirected(), n()], [1, 2, 4], [7, 9]),
    "two named steps": (
        [n({"id": 1}), e_forward(name="e1"), n(name="m"), e_forward(name="e2"), n()], [1, 2, 3], [7, 8]
    ),
}


def _graph(nodes, edges, engine):
    if engine in {"polars", "polars-gpu"}:
        pytest.importorskip("polars", reason=f"{engine} engine lane requires Polars")
    if engine == "cudf" and not CUDF_LANE:
        pytest.skip("cudf tests need TEST_CUDF=1")
    if engine == "polars-gpu" and not POLARS_GPU_LANE:
        pytest.skip("requires actual polars-gpu")
    if engine == "cudf":
        import cudf
        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)
    elif engine in {"polars", "polars-gpu"}:
        import polars as pl
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _assert_payload_unchanged(frame, source, key, expected_keys):
    """Values, nulls, dtypes and column names of the source survive for exactly the expected rows."""
    source_columns = list(source.columns)
    assert [c for c in frame.columns if c in source_columns] == source_columns
    assert {k: frame[k].dtype for k in source_columns} == {k: source[k].dtype for k in source_columns}
    if hasattr(frame, "to_pandas"):
        frame, source = frame.to_pandas(), source.to_pandas()
    expected = source[source[key].isin(expected_keys)].sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(frame[source_columns].sort_values(key).reset_index(drop=True), expected)


@pytest.mark.parametrize("engine", _ENGINES)
@pytest.mark.parametrize("with_base_column", [True, False], ids=["with pos/val", "without pos/val"])
@pytest.mark.parametrize("query", sorted(_QUERIES))
def test_suffix_named_columns_keep_values_and_dtypes(engine, with_base_column, query):
    ops, node_ids, edge_vals = _QUERIES[query]
    nodes = _NODES if with_base_column else _NODES.drop(columns=["pos"])
    edges = _EDGES if with_base_column else _EDGES.drop(columns=["val"])
    g = _graph(nodes, edges, engine)
    out = g.gfql(ops, engine=engine)
    _assert_payload_unchanged(out._nodes, g._nodes, "id", node_ids)
    _assert_payload_unchanged(out._edges, g._edges, "val_x", edge_vals)
    if not with_base_column:
        assert "pos" not in out._nodes.columns
        assert "val" not in out._edges.columns


@pytest.mark.parametrize("engine", _ENGINES)
def test_empty_result_keeps_suffix_named_columns(engine):
    g = _graph(_NODES, _EDGES, engine)
    out = g.gfql([n({"id": 99}), e_forward(hops=2), n()], engine=engine)
    assert len(out._nodes) == 0 and len(out._edges) == 0
    assert set(_NODES.columns) <= set(out._nodes.columns)
    assert set(_EDGES.columns) <= set(out._edges.columns)


@pytest.mark.parametrize("engine", ["pandas", "cudf"])
def test_alias_colliding_with_a_column_still_resolves(engine):
    # A real merge artifact: the alias `pos` meets the user's `pos`, and the alias marker wins.
    nodes = _NODES.drop(columns=["pos_x", "pos_y"])
    out = _graph(nodes, _EDGES, engine).gfql([n({"id": 1}, name="pos"), e_forward(hops=2), n()], engine=engine)
    frame = out._nodes.to_pandas() if engine == "cudf" else out._nodes
    assert dict(zip(frame["id"], frame["pos"])) == {1: True, 2: False, 3: False}
    assert not {"pos_x", "pos_y"} & set(frame.columns)
    assert {"tag_x", "tag_y"} <= set(frame.columns)


@pytest.mark.parametrize("engine", ["pandas", "cudf"])
def test_seed_hop_labels_still_resolve(engine):
    g = _graph(_NODES, _EDGES, engine)
    out = g.gfql([n({"id": 1}), e_forward(hops=2, label_node_hops="seed_hop", label_seeds=True), n()], engine=engine)
    frame = out._nodes.to_pandas() if engine == "cudf" else out._nodes
    assert dict(zip(frame["id"], frame["seed_hop"])) == {1: 0, 2: 1, 3: 2}
    _assert_payload_unchanged(out._nodes, g._nodes, "id", [1, 2, 3])
