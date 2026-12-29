import pandas as pd
import pytest

import graphistry
from graphistry.Engine import series_to_pylist
from graphistry.tests.gpu_lanes import CUDF_LANE


@pytest.fixture(params=["pandas", "cudf", "polars"])
def frame_engine(request):
    if request.param == "cudf" and not CUDF_LANE:
        pytest.skip("cuDF coverage requires TEST_CUDF=1")
    if request.param != "pandas":
        pytest.importorskip(request.param)
    return request.param


def _graph(frame_engine, edges, bind_edge):
    nodes = pd.DataFrame({"id": sorted(set(edges["s"]) | set(edges["d"]))})
    edges = pd.DataFrame(edges)
    if frame_engine == "cudf":
        import cudf

        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)
    elif frame_engine == "polars":
        import polars as pl

        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    return graph.bind(edge="key") if bind_edge else graph


@pytest.mark.parametrize("bind_edge", [False, True])
@pytest.mark.parametrize(
    "edges, expected",
    [
        ({"s": [1, 2, 2], "d": [2, 3, 4], "key": [11, 22, 33]}, [11, 11]),
        ({"s": [1], "d": [1], "key": [99]}, []),
    ],
)
def test_relationship_projection_preserves_match_rows(frame_engine, bind_edge, edges, expected):
    graph = _graph(frame_engine, edges, bind_edge)
    result = graph.gfql("MATCH ()-[x]->()-[y]->() RETURN x.key AS k")._nodes
    assert sorted(series_to_pylist(result["k"])) == expected


@pytest.mark.parametrize("bind_edge", [False, True])
@pytest.mark.parametrize(
    "edges, expected",
    [
        ({"s": [1, 2, 2], "d": [2, 3, 4], "key": [11, 22, 33]}, [11, 22, 33]),
        ({"s": [1], "d": [1], "key": [99]}, [99]),
    ],
)
def test_one_hop_projection_keeps_edge_rows(frame_engine, bind_edge, edges, expected):
    graph = _graph(frame_engine, edges, bind_edge)
    result = graph.gfql("MATCH ()-[x]->() RETURN x.key AS k")._nodes
    assert sorted(series_to_pylist(result["k"])) == expected


# #2697: the same edge-only projections under a WHERE clause.
_WHERE_EDGES = {
    "s": ["n4", "n3", "n3", "n1"],
    "d": ["n3", "n2", "n4", "n1"],
    "key": ["e0", "e1", "e2", "e3"],
    "v": [0, 0, 1, 0],
}
_WHERE_FANOUT_EDGES = {
    "s": ["a", "b", "b"],
    "d": ["b", "c", "d"],
    "key": ["ab", "bc", "bd"],
    "v": [7, 7, 7],
}
_WHERE_STALE_ROLE_EDGES = {
    "s": ["a", "b", "c"],
    "d": ["b", "c", "d"],
    "key": ["ab", "bc", "cd"],
    "v": [1, 1, 2],
}


def _rows(result, columns):
    return sorted(zip(*(series_to_pylist(result[column]) for column in columns)))


@pytest.mark.parametrize("bind_edge", [False, True])
@pytest.mark.parametrize(
    "edges, where, projection, expected",
    [
        # self-loop e3 must not play both r1 and r2
        (_WHERE_EDGES, "r1.v = r2.v", "r1.key AS k", [("e0",)]),
        (_WHERE_EDGES, "r1.v = r2.v", "r2.key AS k", [("e1",)]),
        (_WHERE_EDGES, "r1.v = r2.v", "r1.key AS k, r2.key AS k2", [("e0", "e1")]),
        # fan-out: one row per match, not per edge
        (_WHERE_FANOUT_EDGES, "r1.v = r2.v", "r1.key AS k", [("ab",), ("ab",)]),
        (_WHERE_FANOUT_EDGES, "r1.v = r2.v", "r2.key AS k", [("bc",), ("bd",)]),
        (
            _WHERE_FANOUT_EDGES,
            "r1.v = r2.v",
            "r1.key AS k, r2.key AS k2",
            [("ab", "bc"), ("ab", "bd")],
        ),
        # bc is a valid r1 only for the failing match (bc, cd): it must not leak
        (_WHERE_STALE_ROLE_EDGES, "r1.v = r2.v", "r1.key AS k", [("ab",)]),
        (_WHERE_STALE_ROLE_EDGES, "r1.v = r2.v", "r2.key AS k", [("bc",)]),
        # edge-only and node predicates
        (_WHERE_EDGES, "r1.v = 0", "r1.key AS k", [("e0",), ("e0",)]),
        (_WHERE_EDGES, "r2.v = 0", "r2.key AS k", [("e0",), ("e1",)]),
        (_WHERE_EDGES, "p.id = 'n4'", "r2.key AS k", [("e1",), ("e2",)]),
        (_WHERE_FANOUT_EDGES, "q.id = 'd'", "r1.key AS k", [("ab",)]),
    ],
)
def test_multihop_edge_projection_with_where_matches_mixed_projection(
    frame_engine, bind_edge, edges, where, projection, expected
):
    graph = _graph(frame_engine, edges, bind_edge)
    match = f"MATCH (p)-[r1]->(m)-[r2]->(q) WHERE {where}"
    columns = [part.split(" AS ")[1] for part in projection.split(", ")]
    edge_only = graph.gfql(f"{match} RETURN {projection}")._nodes
    mixed = graph.gfql(f"{match} RETURN {projection}, p.id AS j")._nodes
    assert _rows(edge_only, columns) == expected
    assert _rows(mixed, columns) == expected
