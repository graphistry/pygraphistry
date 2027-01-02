"""Empty required MATCH keeps the written RETURN schema through OPTIONAL MATCH."""
import pandas as pd
import pytest

import graphistry
from graphistry.tests.compute.gfql.polars_test_utils import to_pandas_any
from graphistry.tests.gpu_lanes import CUDF_LANE, POLARS_GPU_LANE


@pytest.fixture(params=[
    "pandas", "polars",
    pytest.param("cudf", marks=pytest.mark.skipif(not CUDF_LANE, reason="cuDF lane off")),
    pytest.param("polars-gpu", marks=pytest.mark.skipif(not POLARS_GPU_LANE, reason="polars-gpu lane off")),
])
def graph_and_engine(request):
    engine = request.param
    nodes = pd.DataFrame({"id": [1, 2, 3, 4]})
    edges = pd.DataFrame({"s": [1, 2], "d": [2, 3], "type": ["F", "F"]})
    if engine in ("polars", "polars-gpu"):
        pl = pytest.importorskip("polars")
        if engine == "polars-gpu":
            pytest.importorskip("cudf", reason="polars-gpu lane requires a GPU")
            pytest.importorskip("cudf_polars", reason="polars-gpu lane requires cudf_polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    elif engine == "cudf":
        cudf = pytest.importorskip("cudf", reason="cuDF lane requires a GPU")
        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d"), engine


@pytest.mark.parametrize("optional, projection, columns", [
    ("OPTIONAL MATCH (a)-[:F]->(b)", "a.id AS a, b.id AS b", ["a", "b"]),
    ("OPTIONAL MATCH (a)-[:F]->(b) OPTIONAL MATCH (b)-[:F]->(c)",
     "c.id AS last, a.id AS first, b.id", ["last", "first", "b.id"]),
    ("OPTIONAL MATCH (a)-[:F]->(b)",
     "DISTINCT b.id AS `related id`, a.id AS original ORDER BY original LIMIT 5",
     ["related id", "original"]),
], ids=["one-arm", "two-arms-written-order", "distinct-order-limit"])
def test_empty_required_match_preserves_return_columns(graph_and_engine, optional, projection, columns):
    g, engine = graph_and_engine
    query = f"MATCH (a {{id: 99}}) {optional} RETURN {projection}"
    out = g.gfql(query, engine=engine)._nodes

    assert out is not None
    assert len(out) == 0
    assert list(out.columns) == columns


@pytest.mark.parametrize("seed, expected", [
    (1, [{"last": 3, "first": 1, "b.id": 2}]),
    (4, [{"last": None, "first": 4, "b.id": None}]),
], ids=["matched-arms", "unmatched-arms"])
def test_nonempty_required_match_keeps_rows(graph_and_engine, seed, expected):
    g, engine = graph_and_engine
    query = (f"MATCH (a {{id: {seed}}}) OPTIONAL MATCH (a)-[:F]->(b) "
             "OPTIONAL MATCH (b)-[:F]->(c) RETURN c.id AS last, a.id AS first, b.id")
    out = to_pandas_any(g.gfql(query, engine=engine)._nodes)
    assert out is not None
    assert list(out.columns) == ["last", "first", "b.id"]
    records = out.astype(object).where(out.notna(), None).to_dict("records")
    assert records == expected


@pytest.mark.parametrize("projection", [
    "a, b.id AS related",
    "DISTINCT a AS first, b.id AS related ORDER BY related",
    "b.id AS related, b AS second, a AS first",
])
def test_empty_required_match_with_whole_node(graph_and_engine, projection):
    g, engine = graph_and_engine
    query = f"MATCH (a {{id: 99}})-[:F]->(b) OPTIONAL MATCH (b)-[:F]->(c) RETURN {projection}"
    out = g.gfql(query, engine=engine)._nodes

    assert out is not None
    assert len(out) == 0
