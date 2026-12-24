"""A kept edge's endpoint outside the hop output window keeps its node attributes (#2844)."""
from graphistry.tests.gpu_lanes import CUDF_LANE

import pandas as pd
import pytest

import graphistry
from graphistry.compute.ast import e_forward, e_reverse, e_undirected, n


# 1 -> 2 -> 3 -> 4
_NODES = pd.DataFrame({"id": [1, 2, 3, 4], "w": [10, 20, 30, 40], "t": ["a", "b", "c", "d"]})
_EDGES = pd.DataFrame({"s": [1, 2, 3], "d": [2, 3, 4]})


def _run(ops, engine, nodes=_NODES, edges=_EDGES):
    if engine == "cudf":
        if not CUDF_LANE:
            pytest.skip("cudf tests need TEST_CUDF=1")
        import cudf
        nodes, edges = None if nodes is None else cudf.from_pandas(nodes), cudf.from_pandas(edges)
    g = graphistry.edges(edges, "s", "d") if nodes is None else graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    out = g.gfql(ops, engine=engine)._nodes
    out = out.to_pandas() if engine == "cudf" else out
    return out.sort_values("id").reset_index(drop=True)


@pytest.mark.parametrize("engine", ["pandas", "cudf"])
@pytest.mark.parametrize("seed,edge,ids", [
    (1, e_forward(hops=3, output_min_hops=2), [2, 3, 4]),
    (1, e_forward(hops=3, output_max_hops=2), [1, 2, 3]),
    (4, e_reverse(hops=3, output_min_hops=2), [1, 2, 3]),
    (1, e_undirected(hops=3, output_min_hops=2), [2, 3, 4]),
], ids=["min", "max", "reverse", "undirected"])
def test_boundary_node_keeps_attributes_and_dtypes(engine, seed, edge, ids):
    out = _run([n({"id": seed}), edge, n()], engine)
    expected = _NODES[_NODES["id"].isin(ids)].reset_index(drop=True)
    pd.testing.assert_frame_equal(out[["id", "w", "t"]], expected)


@pytest.mark.parametrize("engine", ["pandas", "cudf"])
def test_alias_named_like_a_column_does_not_take_its_values(engine):
    out = _run([n({"id": 1}), e_forward(hops=3, output_min_hops=2), n(name="t")], engine)
    assert out["w"].tolist() == [20, 30, 40]
    assert pd.isna(out["t"][0]) and out["t"].tolist()[1:] == [True, True]


@pytest.mark.parametrize("engine", ["pandas", "cudf"])
def test_duplicate_node_ids_do_not_duplicate_the_boundary_node(engine):
    nodes = pd.concat([_NODES, _NODES.assign(w=0)], ignore_index=True)
    out = _run([n({"id": 1}), e_forward(hops=3, output_min_hops=2), n()], engine, nodes)
    assert out["id"].tolist() == [2, 3, 4]
    assert out["w"].tolist() == [20, 30, 40]


@pytest.mark.parametrize("engine", ["pandas", "cudf"])
def test_edges_only_graph_returns_the_same_ids(engine):
    out = _run([n({"id": 1}), e_forward(hops=3, output_min_hops=2), n()], engine, None)
    assert out["id"].tolist() == [2, 3, 4]
