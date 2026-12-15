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
