"""What a caller with Polars LazyFrames sees. It imports nothing new, so it also runs on the merge-base and fails there."""
import pytest

import graphistry

pl = pytest.importorskip("polars")


@pytest.fixture
def lazy_graph():
    return graphistry.nodes(pl.LazyFrame({"id": [0, 1, 2]}), "id").edges(
        pl.LazyFrame({"s": [0, 1], "d": [1, 2]}), "s", "d")


@pytest.mark.parametrize("limit, message", [
    ({"max_nodes": 1}, "Graph has 3 nodes; exceeds max_nodes=1"),
    ({"max_edges": 1}, "Graph has 2 edges; exceeds max_edges=1"),
])
def test_static_plot_limits_count_lazy_rows(lazy_graph, limit, message):
    with pytest.raises(ValueError, match=message):
        lazy_graph.plot_static(**limit)


def test_materialize_nodes_reads_lazy_edges():
    nodes = graphistry.edges(pl.LazyFrame({"s": [0, 1], "d": [1, 2]}), "s", "d").materialize_nodes(engine="polars")._nodes
    nodes = nodes.collect() if isinstance(nodes, pl.LazyFrame) else nodes
    assert sorted(nodes["id"].to_list()) == [0, 1, 2]
