"""Parity pins for the semi-join endpoint/role lane of the Polars single-pass one-hop responder.

Covers filtered undirected hops in both single-bound orientations (source filter on ``n0`` and
destination filter on ``n2``), named and unnamed aliases, and graph shapes whose node ids carry
duplicate rows, nulls, colliding temp/alias columns, dtype drift, chunking or laziness.
"""
from typing import List, Optional, Tuple

import pandas as pd
import pytest

import graphistry
import graphistry.compute.gfql.lazy.engine.polars.chain as pchain
import graphistry.compute.gfql.lazy.engine.polars.chain_specializations.hotpaths as hot
from graphistry.compute.ast import ASTObject, e_undirected, n
from graphistry.compute.gfql.identifiers import cypher_pipeline
from graphistry.compute.predicates.numeric import ge
from graphistry.tests.compute.gfql.routes.switch import routes_off

pl = pytest.importorskip("polars")

NODES = pd.DataFrame({"key": [1, 2, 3, 4, 5, 6], "degree": [2, 3, 1, 1, 1, 5], "score": [0.9, 0.8, 0.2, 0.1, 0.3, 0.7]})
EDGES = pd.DataFrame({"s": [1, 1, 2, 3, 3, 4, 6], "d": [2, 3, 3, 1, 1, 5, 1], "eid": [0, 1, 2, 3, 4, 5, 6]})


def _ops(*, side: str = "source", named: bool = True, n0_named: Optional[bool] = None, n2_named: Optional[bool] = None) -> List[ASTObject]:
    src_filter = {"degree": ge(2)}
    dst_filter = {"degree": ge(2)}
    n0_name = ("n" if named else None) if n0_named is None else ("n" if n0_named else None)
    n2_name = ("m" if named else None) if n2_named is None else ("m" if n2_named else None)
    if side == "source":
        n0, n2 = n(src_filter, name=n0_name), n(name=n2_name)
    else:
        n0, n2 = n(name=n0_name), n(dst_filter, name=n2_name)
    return [n0, e_undirected(name="e" if named else None), n2]


def _case_frames(case: str) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[str], bool, bool]:
    if case == "base":
        return NODES, EDGES, "eid", False, False
    if case == "alias-tail":
        return NODES.assign(n=True, m=True), EDGES.assign(e=True), "eid", False, False
    if case == "row-col-collision":
        return NODES.assign(**{"__gfql_gfql_row_0__": [9, 8, 7, 6, 5, 4]}), EDGES, "eid", False, False
    if case == "dup-node-ids":
        return pd.concat([NODES, NODES.iloc[[0]].assign(degree=9)], ignore_index=True), EDGES, "eid", False, False
    if case == "null-node-id":
        nodes = pd.DataFrame({"key": [1.0, None, 2.0, 3.0, 6.0], "degree": [2, 3, 1, 1, 5], "score": [0.9, 0.8, 0.2, 0.1, 0.7]})
        edges = pd.DataFrame({"s": [1.0, None, 2.0, 3.0, 6.0], "d": [2.0, 2.0, None, 1.0, 1.0], "eid": [0, 1, 2, 3, 4]})
        return nodes, edges, "eid", False, False
    if case == "nan-node-id":
        return (pd.DataFrame({"key": [1.0, float("nan"), 2.0, 6.0], "degree": [2, 2, 1, 5], "score": [0.9, 0.8, 0.2, 0.7]}),
                pd.DataFrame({"s": [1.0, float("nan"), 2.0, 6.0], "d": [2.0, 2.0, 1.0, 1.0], "eid": [0, 1, 2, 3]}),
                "eid", False, False)
    if case == "bound-dangling":
        return (pd.DataFrame({"key": [1, 2], "degree": [5, 1], "score": [0.9, 0.2]}),
                pd.DataFrame({"s": [1], "d": [99], "eid": [0]}), "eid", False, False)
    if case == "empty-filtered":
        return pd.DataFrame({"key": [1, 2, 3], "degree": [0, 0, 0], "score": [0.1, 0.2, 0.3]}), \
               pd.DataFrame({"s": [1, 2], "d": [2, 3], "eid": [0, 1]}), "eid", False, False
    if case == "chunked":
        return NODES, EDGES, "eid", False, True
    if case == "lazy":
        return NODES, EDGES, "eid", True, False
    if case == "same-endpoint-col":
        return NODES, pd.DataFrame({"x": [1, 1, 2, 3, 3, 4, 6], "eid": [0, 1, 2, 3, 4, 5, 6]}), "eid", False, False
    raise AssertionError(case)


CASES = ["base", "alias-tail", "row-col-collision", "dup-node-ids", "null-node-id", "nan-node-id",
         "bound-dangling", "empty-filtered", "chunked", "lazy", "same-endpoint-col"]


def _graph(nodes, edges, edge_bind, lazy=False, chunked=False, same_col=False, nan_to_null=True):
    node_frame = pl.from_pandas(nodes, nan_to_null=nan_to_null)
    edge_frame = pl.from_pandas(edges, nan_to_null=nan_to_null)
    if chunked and node_frame.height > 1:
        half = node_frame.height // 2
        node_frame = pl.concat([node_frame.slice(0, half), node_frame.slice(half)], rechunk=False)
        eh = edge_frame.height // 2
        edge_frame = pl.concat([edge_frame.slice(0, eh), edge_frame.slice(eh)], rechunk=False)
    src, dst = ("x", "x") if same_col else ("s", "d")
    graph = graphistry.nodes(node_frame, "key").edges(edge_frame, src, dst, edge_bind)
    if lazy:
        graph = graph.nodes(node_frame.lazy(), "key").edges(edge_frame.lazy(), src, dst, edge_bind)
    return graph


def _general(graph, ops, cypher: bool = False):
    with routes_off(["polars-plain", "polars-seeded"]):
        if cypher:
            with cypher_pipeline():
                return graph.gfql(ops, engine="polars", index_policy="off")
        return graph.gfql(ops, engine="polars", index_policy="off")


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("side", ["source", "destination"])
@pytest.mark.parametrize("named", [True, False], ids=["named", "unnamed"])
@pytest.mark.parametrize("cypher", [False, True], ids=["op-list", "cypher-pipeline"])
def test_semijoin_onehop_matches_the_general_chain_exactly(case, side, named, cypher):
    nodes, edges, edge_bind, lazy, chunked = _case_frames(case)
    graph = _graph(nodes, edges, edge_bind, lazy=lazy, chunked=chunked,
                   same_col=(case == "same-endpoint-col"), nan_to_null=(case != "nan-node-id"))
    if case == "nan-node-id":
        assert graph._nodes["key"].is_nan().sum() == 1
        assert graph._edges["s"].is_nan().sum() == 1
    ops = _ops(side=side, named=named)

    def run(target):
        if cypher:
            with cypher_pipeline():
                return target.gfql(ops, engine="polars", index_policy="off")
        return target.gfql(ops, engine="polars", index_policy="off")

    served = run(graph)
    general = _general(graph, ops, cypher=cypher)
    from polars.testing import assert_frame_equal
    assert_frame_equal(served._nodes, general._nodes)
    assert_frame_equal(served._edges, general._edges)


@pytest.mark.parametrize("side", ["source", "destination"])
@pytest.mark.parametrize("named", [True, False], ids=["named", "unnamed"])
@pytest.mark.route_engaged("polars-plain")
@pytest.mark.parametrize("case, expected", [("base", [1, 2, 3, 6]), ("bound-dangling", [])])
def test_semijoin_onehop_is_served_by_the_plain_lane(side, named, case, expected, monkeypatch):
    nodes, edges, edge_bind, _, _ = _case_frames(case)
    graph = _graph(nodes, edges, edge_bind)
    ops = _ops(side=side, named=named)
    served: List[bool] = []
    real = pchain._plain_single_hop_polars

    def spy(*args, **kwargs):
        out = real(*args, **kwargs)
        served.append(out is not None)
        return out

    join = pl.DataFrame.join
    semi_joins: List[bool] = []

    def watch_join(frame, other, *args, **kwargs):
        if kwargs.get("how") == "semi" and kwargs.get("on") == "key":
            semi_joins.append("degree" in frame.columns)
        return join(frame, other, *args, **kwargs)

    monkeypatch.setattr(pchain, "_plain_single_hop_polars", spy)
    monkeypatch.setattr(pl.DataFrame, "join", watch_join)
    result = graph.gfql(ops, engine="polars", index_policy="off")
    assert served and all(served)
    assert result._nodes["key"].to_list() == expected
    assert semi_joins == ([True, False] if named else [True])


def test_edge_endpoint_dtypes_are_restored_after_the_semijoin_lane():
    nodes = pl.from_pandas(NODES)
    edges = pl.from_pandas(EDGES).with_columns(pl.col("s", "d").cast(pl.Int32))
    graph = graphistry.nodes(nodes, "key").edges(edges, "s", "d", "eid")
    served = hot._plain_single_hop_polars(graph, _ops(side="source", named=True))
    assert served is not None
    assert served._edges.schema["s"] == pl.Int32 and served._edges.schema["d"] == pl.Int32
    general = _general(graph, _ops(side="source", named=True))
    from polars.testing import assert_frame_equal
    assert_frame_equal(served._nodes, general._nodes)
    assert_frame_equal(served._edges, general._edges)


def test_gpu_target_declines_the_filtered_undirected_shape(monkeypatch):
    from graphistry.compute.gfql import lazy
    from graphistry.compute.gfql.lazy import ExecutionTarget

    monkeypatch.setattr(lazy, "active_target", lambda: ExecutionTarget.GPU)
    assert hot._plain_single_hop_polars(_graph(NODES, EDGES, "eid"), _ops(side="source", named=True)) is None


@pytest.mark.parametrize("side", ["source", "destination"])
@pytest.mark.parametrize("n0_named,n2_named", [(True, False), (False, True)], ids=["n0-only", "n2-only"])
@pytest.mark.parametrize("cypher", [False, True], ids=["op-list", "cypher-pipeline"])
def test_single_alias_semijoin_onehop_matches_the_general_chain(side, n0_named, n2_named, cypher):
    graph = _graph(NODES, EDGES, "eid")
    ops = _ops(side=side, named=True, n0_named=n0_named, n2_named=n2_named)
    if cypher:
        with cypher_pipeline():
            served = graph.gfql(ops, engine="polars", index_policy="off")
        general = _general(graph, ops, cypher=True)
    else:
        served = graph.gfql(ops, engine="polars", index_policy="off")
        general = _general(graph, ops, cypher=False)
    from polars.testing import assert_frame_equal
    assert_frame_equal(served._nodes, general._nodes)
    assert_frame_equal(served._edges, general._edges)
