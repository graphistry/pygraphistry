"""Traversal results do not depend on the edge frame's index: same answer as after reset_index."""

import pandas as pd
import pytest

import graphistry
from graphistry.compute.ast import e_forward, e_reverse, e_undirected, n
from graphistry.tests.gpu_lanes import skip_unless_cudf

NODES = pd.DataFrame({"id": [1, 2, 3, 4, 5]})
LEFT = pd.DataFrame({"s": [1, 2], "d": [2, 3]})
RIGHT = pd.DataFrame({"s": [3, 4], "d": [4, 5]})
BOTH = pd.concat([LEFT, RIGHT], ignore_index=True)

FRAMES = {
    "concatenated": lambda: pd.concat([LEFT, RIGHT]),
    "repeated-label": lambda: BOTH.set_axis([0, 0, 0, 0]),
    "named": lambda: pd.concat([LEFT, RIGHT]).rename_axis("part"),
    "named-like-source": lambda: pd.concat([LEFT, RIGHT]).rename_axis("s"),
    "unique-control": lambda: BOTH.set_axis([10, 7, 30, 2]),
}

QUERIES = {
    "hop-one": lambda g, seeds, engine: g.hop(nodes=seeds(1), hops=1, engine=engine),
    "hop-two": lambda g, seeds, engine: g.hop(nodes=seeds(1), hops=2, engine=engine),
    "hop-reverse": lambda g, seeds, engine: g.hop(nodes=seeds(5), hops=2, direction="reverse", engine=engine),
    "hop-undirected": lambda g, seeds, engine: g.hop(nodes=seeds(3), hops=1, direction="undirected", engine=engine),
    "chain-multi-hop": lambda g, seeds, engine: g.chain([n({"id": 1}), e_forward(hops=2), n()], engine=engine),
    "chain-two-steps": lambda g, seeds, engine: g.chain([n({"id": 1}), e_forward(), n(), e_forward(), n()], engine=engine),
    "chain-reverse": lambda g, seeds, engine: g.chain([n({"id": 5}), e_reverse(hops=2), n()], engine=engine),
    "chain-undirected": lambda g, seeds, engine: g.chain([n({"id": 3}), e_undirected(), n()], engine=engine),
}


def _frame(pdf, engine):
    if engine == "cudf":
        skip_unless_cudf()
        import cudf

        return cudf.from_pandas(pdf)
    return pdf


def _answer(edges, query, engine):
    g = graphistry.nodes(_frame(NODES, engine), "id").edges(_frame(edges, engine), "s", "d")
    out = QUERIES[query](g, lambda i: _frame(pd.DataFrame({"id": [i]}), engine), engine)
    out_nodes = out._nodes if engine == "pandas" else out._nodes.to_pandas()
    out_edges = out._edges if engine == "pandas" else out._edges.to_pandas()
    assert not [col for col in out_edges.columns if str(col).startswith("__gfql_")]
    return (
        sorted(out_nodes["id"].tolist()),
        sorted(zip(out_edges["s"].tolist(), out_edges["d"].tolist())),
    )


@pytest.mark.parametrize("engine", ["pandas", "cudf"])
@pytest.mark.parametrize("query", QUERIES)
@pytest.mark.parametrize("frame", FRAMES)
def test_answer_is_independent_of_the_edge_index(engine, frame, query):
    edges = FRAMES[frame]()
    expected = _answer(edges.reset_index(drop=True), query, engine)
    assert expected[1]
    assert _answer(edges, query, engine) == expected


@pytest.mark.parametrize("engine", ["pandas", "cudf"])
@pytest.mark.parametrize("query", QUERIES)
def test_empty_edge_frame(engine, query):
    edges = BOTH.iloc[0:0]
    assert _answer(edges, query, engine)[1] == []


def test_row_order_and_the_input_frame_are_unchanged():
    edges = pd.DataFrame({"s": [3, 1, 2], "d": [4, 2, 3]}, index=[9, 4, 7])
    before = edges.copy()
    g = graphistry.nodes(NODES, "id").edges(edges, "s", "d")
    for out in (g.gfql([n(), e_forward(), n()], engine="pandas"), g.hop(hops=2, engine="pandas")):
        assert out._edges[["s", "d"]].values.tolist() == [[3, 4], [1, 2], [2, 3]]
    pd.testing.assert_frame_equal(edges, before)
