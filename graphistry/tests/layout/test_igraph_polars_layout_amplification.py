"""Host-only paired Polars/pandas matrix for every declared igraph layout."""

import random

import pandas as pd
import pytest

import graphistry
from graphistry.plugins.igraph import layout_algs


IDS = ([0, 1, 2, 3, 4], ["a", "b", "c", "d", "e"])
EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 3), (1, 4)]


def _graph(engine, ids):
    polars = pytest.importorskip("polars") if engine == "polars" else None
    values = list(ids)
    nodes = pd.DataFrame({"id": values, "type": [index % 2 == 0 for index in range(len(values))]})
    edges = pd.DataFrame({"src": [values[a] for a, _ in EDGES], "dst": [values[b] for _, b in EDGES]})
    if engine == "polars":
        nodes, edges = polars.from_pandas(nodes), polars.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


@pytest.mark.parametrize("layout", sorted(set(layout_algs)))
@pytest.mark.parametrize("ids", IDS, ids=["int64", "string"])
@pytest.mark.parametrize("directed", [False, True], ids=["undirected", "directed"])
def test_layout_igraph_polars_matches_pandas(layout, ids, directed):
    igraph = pytest.importorskip("igraph")
    polars = pytest.importorskip("polars")
    results = {}
    for engine in ("pandas", "polars"):
        igraph.set_random_number_generator(random.Random(20261130))
        params = {"types": "type"} if layout == "bipartite" else {}
        results[engine] = _graph(engine, ids).layout_igraph(layout, directed=directed, params=params)
        expected = pd.DataFrame if engine == "pandas" else polars.DataFrame
        assert isinstance(results[engine]._nodes, expected)
        assert isinstance(results[engine]._edges, expected)
    pd.testing.assert_frame_equal(
        results["polars"]._nodes.to_pandas().reset_index(drop=True),
        results["pandas"]._nodes.reset_index(drop=True),
        check_dtype=False,
        check_exact=False,
        rtol=1e-8,
        atol=1e-10,
    )
    pd.testing.assert_frame_equal(
        results["polars"]._edges.to_pandas().reset_index(drop=True),
        results["pandas"]._edges.reset_index(drop=True),
        check_dtype=False,
    )
