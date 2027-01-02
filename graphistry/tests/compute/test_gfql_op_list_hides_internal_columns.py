"""A colliding alias never leaks an internal column on the op-list surface.

On polars the chain keeps a shadowed user column under the shadow-restore name ONLY while a
compiled Cypher pipeline runs (its row pipeline reads the value back for ``alias.alias``);
on the op-list surface the marker simply shadows the column, as on pandas and cuDF. Nothing
is stripped from results, so user-defined columns (the ``name=`` marker, requested hop
labels, even a caller's own ``__gfql_``-prefixed column) and pipelines composed from
successive ``gfql([...])`` calls are untouched.
"""
from graphistry.tests.gpu_lanes import CUDF_LANE
import os

import pandas as pd
import pytest

import graphistry
from graphistry.compute.ast import e_forward, n
from graphistry.compute.gfql.same_path_types import col, compare

NODES = pd.DataFrame({"id": [1, 2, 3], "kind": ["P", "P", "C"]})
EDGES = pd.DataFrame({"s": [1, 2], "d": [3, 3], "type": ["K", "L"], "w": [7, 8]})
SHADOW = [n(name="a"), e_forward({"type": "K"}, name="type"), n(name="b")]


def _graph(engine):
    nodes, edges = NODES, EDGES
    if engine == "polars":
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    elif engine == "cudf":
        if not CUDF_LANE:
            pytest.skip("cuDF lane runs with TEST_CUDF=1")
        cudf = pytest.importorskip("cudf")
        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _pd(df):
    return df.to_pandas() if hasattr(df, "to_pandas") else df


@pytest.mark.parametrize("engine", ["pandas", "cudf", "polars"])
def test_op_list_result_has_no_internal_columns_and_keeps_the_user_marker(engine):
    res = _graph(engine).gfql(SHADOW, engine=engine)
    edges = _pd(res._edges)
    assert not [c for c in edges.columns if str(c).startswith("__gfql_")], list(edges.columns)
    assert not [c for c in _pd(res._nodes).columns if str(c).startswith("__gfql_")]
    assert edges["type"].tolist() == [True] and str(edges["type"].dtype) == "bool"
    assert edges["w"].tolist() == [7]


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_cypher_still_reads_the_shadowed_user_value(engine):
    rows = _pd(_graph(engine).gfql("MATCH (a)-[type:K]->(b) RETURN type.type AS t, type.w AS w", engine=engine)._nodes)
    assert rows.to_dict("records") == [{"t": "K", "w": 7}]
    assert not [c for c in rows.columns if str(c).startswith("__gfql_")]


@pytest.mark.parametrize("engine", ["pandas", "cudf"])
def test_user_requested_hop_labels_survive(engine):
    res = _graph(engine).gfql([n({"id": 1}), e_forward(hops=2, label_node_hops="hops", label_edge_hops="ehops"), n()], engine=engine)
    assert "hops" in _pd(res._nodes).columns and "ehops" in _pd(res._edges).columns
    assert not [c for c in _pd(res._nodes).columns if str(c).startswith("__gfql_")]


def test_deprecated_chain_surface_is_clean_too():
    pytest.importorskip("polars")
    with pytest.warns(DeprecationWarning):
        res = _graph("polars").chain(SHADOW, engine="polars")
    assert not [c for c in res._edges.columns if str(c).startswith("__gfql_")]


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_a_user_column_with_the_internal_prefix_is_kept(engine):
    """Only columns the chain added are hidden; a caller's own `__gfql_`-prefixed column passes through."""
    g = _graph(engine)
    nodes = g._nodes.with_columns(**{"__gfql_mine__": 1}) if engine == "polars" else g._nodes.assign(__gfql_mine__=1)
    res = g.nodes(nodes, "id").gfql([n(), e_forward(), n()], engine=engine)
    assert "__gfql_mine__" in _pd(res._nodes).columns


def _hop_graph(engine="pandas", **node_columns):
    nodes = pd.DataFrame({"id": [1, 2, 3, 4, 5], "w": [10, 20, 30, 40, 50], **node_columns})
    edges = pd.DataFrame({"s": [1, 2, 3, 4], "d": [2, 3, 4, 5], "eid": ["e1", "e2", "e3", "e4"]})
    if engine == "cudf":
        if not CUDF_LANE:
            pytest.skip("cuDF lane runs with TEST_CUDF=1")
        cudf = pytest.importorskip("cudf")
        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _hop_columns(res):
    return (
        sorted(c for c in res._nodes.columns if "hop" in c),
        sorted(c for c in res._edges.columns if "hop" in c),
    )


WINDOW = e_forward(hops=4, output_min_hops=2)
AUTO_LABELLED_CHAINS = {
    "output_min_hops": [n({"id": 1}), WINDOW, n()],
    "output_max_hops": [n({"id": 1}), e_forward(hops=4, output_max_hops=2), n()],
    "min_hops": [n({"id": 1}), e_forward(min_hops=2, max_hops=3), n()],
    "prune_to_endpoints": [n({"id": 1}), e_forward(min_hops=2, max_hops=2, prune_to_endpoints=True), e_forward(), n()],
    "two_windowed_edges": [n({"id": 1}), e_forward(min_hops=2, max_hops=2), n(), e_forward(min_hops=1, max_hops=2), n()],
    "leading_edge": [e_forward(min_hops=2, max_hops=3)],
}


@pytest.mark.parametrize("engine", ["pandas", "cudf"])
@pytest.mark.parametrize("shape", list(AUTO_LABELLED_CHAINS))
def test_hop_labels_the_chain_added_for_itself_are_hidden(engine, shape):
    res = _hop_graph(engine).gfql(AUTO_LABELLED_CHAINS[shape], engine=engine)
    assert len(res._edges) > 0
    assert sorted(res._nodes.columns) == ["id", "w"]
    assert sorted(res._edges.columns) == ["d", "eid", "s"]


@pytest.mark.parametrize("engine", ["pandas", "cudf"])
def test_windowed_queries_on_an_earlier_result_do_not_pile_up_label_columns(engine):
    first = _hop_graph(engine).gfql(AUTO_LABELLED_CHAINS["output_min_hops"], engine=engine)
    second = first.gfql([n({"id": 2}), e_forward(hops=2, output_min_hops=2), n()], engine=engine)
    assert _hop_columns(second) == ([], [])
    assert sorted(_pd(second._edges)["eid"].tolist()) == ["e3"]


@pytest.mark.parametrize("engine", ["pandas", "cudf"])
def test_same_path_where_query_hides_hop_labels(engine):
    ops = [n({"id": 1}, name="a"), WINDOW, n(name="b")]
    res = _hop_graph(engine).gfql(ops, where=[compare(col("a", "w"), "<", col("b", "w"))], engine=engine)
    assert len(res._edges) > 0
    assert _hop_columns(res) == ([], [])


@pytest.mark.parametrize(
    "requested,expected",
    [
        ({"label_node_hops": "nhop"}, (["nhop"], [])),
        ({"label_edge_hops": "ehop"}, ([], ["ehop"])),
        ({"label_edge_hops": "__gfql_output_edge_hop__"}, ([], ["__gfql_output_edge_hop__"])),
    ],
)
def test_only_the_requested_hop_label_survives_a_windowed_chain(requested, expected):
    res = _hop_graph().gfql([n({"id": 1}), e_forward(hops=4, output_min_hops=2, **requested), n()])
    assert _hop_columns(res) == expected


def test_a_user_column_with_the_internal_hop_label_name_is_kept():
    res = _hop_graph(**{"__gfql_output_node_hop__": [9, 9, 9, 9, 9]}).gfql(AUTO_LABELLED_CHAINS["output_min_hops"])
    assert _hop_columns(res) == (["__gfql_output_node_hop__"], [])
    assert res._nodes["__gfql_output_node_hop__"].dropna().unique().tolist() == [9]
