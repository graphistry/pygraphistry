"""Behavior coverage for the SciPy GFQL procedure call and result alignment."""

from importlib import metadata

import pandas as pd
import pytest

try:
    metadata.version("scipy")
except metadata.PackageNotFoundError:
    pytest.skip("SciPy procedure execution requires SciPy", allow_module_level=True)


def test_cypher_scipy_pagerank_executes_and_aligns_result_columns():
    import graphistry

    graph = graphistry.nodes(pd.DataFrame({"id": ["a", "b", "c"]}), "id").edges(
        pd.DataFrame({"src": ["a", "b"], "dst": ["b", "c"]}), "src", "dst"
    )

    rows = graph.gfql(
        "CALL graphistry.scipy.pagerank() YIELD nodeId, pagerank "
        "RETURN nodeId, pagerank ORDER BY nodeId"
    )

    assert rows._nodes is not None
    assert rows._nodes["nodeId"].tolist() == ["a", "b", "c"]
    assert set(rows._nodes.columns) == {"nodeId", "pagerank"}
    assert all(pd.notna(value) for value in rows._nodes["pagerank"])
    assert rows._nodes["pagerank"].sum() == pytest.approx(1.0)
