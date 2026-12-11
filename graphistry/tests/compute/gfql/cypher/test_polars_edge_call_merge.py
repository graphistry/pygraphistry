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


def _assert_polars_result_frames(result, engine: str) -> None:
    if engine in {"polars", "polars-gpu"}:
        assert is_polars_df(result._nodes)
        assert is_polars_df(result._edges)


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

    _assert_polars_result_frames(result, engine)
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

    _assert_polars_result_frames(result, engine)
    actual = sorted(_records(result._nodes, engine), key=lambda row: row["id"])
    assert [row["id"] for row in actual] == ["a", "b", "c"]
    assert [row["label"] for row in actual] == ["A", "B", "C"]
    assert sum(row["rank"] for row in actual) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "engine",
    [
        "pandas",
        "polars",
        pytest.param("polars-gpu", marks=pytest.mark.skipif(not POLARS_GPU_LANE, reason="requires TEST_POLARS_GPU=1")),
    ],
)
def test_pagerank_write_call_overwrites_existing_output_column_like_pandas(engine):
    nodes_pdf = pd.DataFrame(
        {"id": ["a", "b", "c"], "rank": [99.0, 98.0, 97.0], "label": ["A", "B", "C"]}
    )
    edges_pdf = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    nodes, edges = nodes_pdf, edges_pdf
    if engine in {"polars", "polars-gpu"}:
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)

    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    result = graph.gfql(
        "CALL graphistry.nx.pagerank.write({alpha: 0.85, out_col: 'rank'})",
        engine=engine,
    )
    _assert_polars_result_frames(result, engine)

    actual = sorted(_records(result._nodes, engine), key=lambda row: row["id"])
    pandas_graph = graphistry.nodes(nodes_pdf, "id").edges(edges_pdf, "src", "dst")
    pandas_result = pandas_graph.gfql(
        "CALL graphistry.nx.pagerank.write({alpha: 0.85, out_col: 'rank'})",
        engine="pandas",
    )
    expected = sorted(_records(pandas_result._nodes, "pandas"), key=lambda row: row["id"])
    assert [row["id"] for row in actual] == [row["id"] for row in expected]
    assert [row["label"] for row in actual] == [row["label"] for row in expected]
    assert [row["label"] for row in actual] == ["A", "B", "C"]
    assert [row["rank"] for row in actual] == pytest.approx([row["rank"] for row in expected])


@pytest.mark.parametrize(
    "engine",
    [
        "pandas",
        "polars",
        pytest.param("polars-gpu", marks=pytest.mark.skipif(not POLARS_GPU_LANE, reason="requires TEST_POLARS_GPU=1")),
    ],
)
def test_pagerank_write_call_handles_empty_graph_like_pandas(engine):
    nodes_pdf = pd.DataFrame({"id": pd.Series([], dtype="object"), "label": pd.Series([], dtype="object")})
    edges_pdf = pd.DataFrame(
        {"src": pd.Series([], dtype="object"), "dst": pd.Series([], dtype="object")}
    )
    nodes, edges = nodes_pdf, edges_pdf
    if engine in {"polars", "polars-gpu"}:
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)

    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    result = graph.gfql(
        "CALL graphistry.nx.pagerank.write({alpha: 0.85, out_col: 'rank'})",
        engine=engine,
    )
    _assert_polars_result_frames(result, engine)

    pandas_graph = graphistry.nodes(nodes_pdf, "id").edges(edges_pdf, "src", "dst")
    pandas_result = pandas_graph.gfql(
        "CALL graphistry.nx.pagerank.write({alpha: 0.85, out_col: 'rank'})",
        engine="pandas",
    )
    assert _records(result._nodes, engine) == _records(pandas_result._nodes, "pandas")
    assert _records(result._edges, engine) == _records(pandas_result._edges, "pandas")
