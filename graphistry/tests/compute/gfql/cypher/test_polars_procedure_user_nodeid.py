"""Regression coverage for Polars Cypher procedure projection names."""

from importlib.metadata import PackageNotFoundError, version

import pytest


def require_scipy() -> None:
    try:
        version("scipy")
    except PackageNotFoundError:
        pytest.skip("SciPy PageRank tests require the scipy distribution")
    pytest.importorskip("scipy")


@pytest.mark.parametrize("out_col", ["score", "rank"])
def test_polars_pagerank_write_preserves_user_nodeid_and_output_column(out_col):
    pl = pytest.importorskip("polars")
    require_scipy()
    import graphistry

    nodes = pl.DataFrame(
        {
            "id": ["a", "b"],
            "nodeId": ["user-a", "user-b"],
            "score": [91.0, 92.0],
            "rank": [81.0, 82.0],
        }
    )
    edges = pl.DataFrame({"src": ["a", "b"], "dst": ["b", "a"]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")

    result = graph.gfql(
        f"CALL graphistry.pagerank.write({{backend: 'scipy', out_col: '{out_col}'}})",
        engine="polars",
    )

    assert result._nodes is not None
    assert result._nodes.columns.count("nodeId") == 1
    assert result._nodes.columns.count(out_col) == 1
    assert result._nodes.get_column("id").to_list() == ["a", "b"]
    assert result._nodes.get_column("nodeId").to_list() == ["user-a", "user-b"]
    assert result._nodes.get_column(out_col).sum() == pytest.approx(1.0)
