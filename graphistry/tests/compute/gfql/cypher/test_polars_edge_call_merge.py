"""NetworkX edge-writing CALLs must merge back on the selected frame engine."""

import os

import pandas as pd
import pytest

import graphistry


@pytest.mark.parametrize("engine", ["pandas", "polars", "cudf"])
def test_edge_betweenness_write_call_merges_properties_on_engine(engine):
    if engine == "cudf":
        if os.environ.get("TEST_CUDF") != "1":
            pytest.skip("cuDF tests need TEST_CUDF=1")
        cudf = pytest.importorskip("cudf")

    nodes = pd.DataFrame({"id": ["a", "b", "c"]})
    edges = pd.DataFrame(
        {
            "eid": [10, 11],
            "src": ["a", "b"],
            "dst": ["b", "c"],
            "weight": [7, 8],
        }
    )
    if engine == "polars":
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    elif engine == "cudf":
        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)

    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    result = graph.gfql(
        "CALL graphistry.nx.edge_betweenness_centrality.write({directed: false})",
        engine=engine,
    )

    actual = result._edges
    if hasattr(actual, "to_pandas"):
        actual = actual.to_pandas()
    actual = actual.sort_values("eid").reset_index(drop=True)
    assert actual["eid"].tolist() == [10, 11]
    assert actual["weight"].tolist() == [7, 8]
    assert actual["edge_betweenness_centrality"].tolist() == pytest.approx([2 / 3, 2 / 3])
