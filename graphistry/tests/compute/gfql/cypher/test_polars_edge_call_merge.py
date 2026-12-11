"""Polars NetworkX write calls preserve graph properties."""

from typing import Dict, List

import pandas as pd
import pytest

import graphistry
from graphistry.Engine import is_polars_df
from graphistry.tests.gpu_lanes import POLARS_GPU_LANE, skip_unless_cudf


def _records(frame: object, engine: str) -> List[Dict[str, object]]:
    if is_polars_df(frame):
        import polars as pl

        if isinstance(frame, pl.LazyFrame):
            frame = frame.collect()
        return frame.to_dicts()
    if engine == "cudf":
        skip_unless_cudf()
        import cudf

        if not isinstance(frame, cudf.DataFrame):
            pytest.fail(f"expected cuDF output, got {type(frame)}")
        return frame.to_pandas().to_dict(orient="records")
    if isinstance(frame, pd.DataFrame):
        return frame.to_dict(orient="records")
    pytest.fail(f"unsupported output frame: {type(frame)}")


@pytest.mark.parametrize(
    "engine",
    [
        "pandas",
        "polars",
        pytest.param("polars-gpu", marks=pytest.mark.skipif(not POLARS_GPU_LANE, reason="requires TEST_POLARS_GPU=1")),
        "cudf",
    ],
)
def test_edge_betweenness_write_call_merges_properties_on_engine(engine):
    if engine == "cudf":
        skip_unless_cudf()
        import cudf

    nodes = pd.DataFrame({"id": ["a", "b", "c"]})
    edges = pd.DataFrame(
        {
            "eid": [10, 11],
            "src": ["a", "b"],
            "dst": ["b", "c"],
            "weight": [7, 8],
        }
    )
    if engine in {"polars", "polars-gpu"}:
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    elif engine == "cudf":
        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)

    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    result = graph.gfql(
        "CALL graphistry.nx.edge_betweenness_centrality.write({directed: false})",
        engine=engine,
    )

    actual = sorted(_records(result._edges, engine), key=lambda row: row["eid"])
    assert [row["eid"] for row in actual] == [10, 11]
    assert [row["weight"] for row in actual] == [7, 8]
    assert [row["edge_betweenness_centrality"] for row in actual] == pytest.approx([2 / 3, 2 / 3])


@pytest.mark.parametrize(
    "engine",
    [
        "polars",
        pytest.param("polars-gpu", marks=pytest.mark.skipif(not POLARS_GPU_LANE, reason="requires TEST_POLARS_GPU=1")),
    ],
)
def test_pagerank_write_call_merges_node_properties_on_engine(engine):
    pl = pytest.importorskip("polars")
    nodes = pl.DataFrame({"id": ["a", "b", "c"], "label": ["A", "B", "C"]})
    edges = pl.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")

    result = graph.gfql(
        "CALL graphistry.nx.pagerank.write({alpha: 0.85, out_col: 'rank'})",
        engine=engine,
    )

    actual = sorted(_records(result._nodes, engine), key=lambda row: row["id"])
    assert [row["id"] for row in actual] == ["a", "b", "c"]
    assert [row["label"] for row in actual] == ["A", "B", "C"]
    assert sum(row["rank"] for row in actual) == pytest.approx(1.0)
