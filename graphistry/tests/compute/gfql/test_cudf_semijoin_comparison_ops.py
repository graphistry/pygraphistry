"""cuDF same-path WHERE semijoin comparisons match the pandas route."""

import os

import pandas as pd
import pytest

import graphistry
from graphistry.Engine import series_to_pylist


OPS = ["=", "<>", "<", "<=", ">", ">="]


def _comparison_result(engine: str, op: str):
    nodes = pd.DataFrame({"id": ["a", "b", "c"]})
    edges = pd.DataFrame(
        {
            "s": ["a", "a", "b"],
            "d": ["b", "b", "c"],
            "eid": ["ab1", "ab2", "bc"],
            "t": [1, 2, 1],
        }
    )
    if engine == "cudf":
        import cudf

        nodes = cudf.from_pandas(nodes)
        edges = cudf.from_pandas(edges)
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    query = (
        f"MATCH ()-[r1]->(m)-[r2]->() WHERE r1.t {op} r2.t "
        "RETURN r1.eid AS eid ORDER BY eid"
    )
    result = graph.gfql(query, engine=engine)
    return series_to_pylist(result._nodes["eid"])


@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("semijoin", ["0", "1"])
def test_cudf_same_path_semijoin_comparisons_match_pandas(op, semijoin, monkeypatch):
    if os.environ.get("TEST_CUDF") != "1":
        pytest.skip("TEST_CUDF=1 required")
    pytest.importorskip("cudf")
    monkeypatch.setenv("GRAPHISTRY_EDGE_WHERE_SEMIJOIN", semijoin)

    pandas_rows = _comparison_result("pandas", op)
    cudf_rows = _comparison_result("cudf", op)

    assert cudf_rows == pandas_rows
