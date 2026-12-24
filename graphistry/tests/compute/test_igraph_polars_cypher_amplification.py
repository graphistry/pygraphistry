"""Cypher calls that execute each igraph result-conversion family on Polars."""

import pytest

import graphistry

@pytest.mark.parametrize(
    "query, expected_node_columns, expected_edge_rows",
    [
        (
            "CALL graphistry.igraph.pagerank() YIELD nodeId, pagerank RETURN nodeId, pagerank",
            {"nodeId", "pagerank"},
            0,
        ),
        ("CALL graphistry.igraph.spanning_tree.write()", {"id"}, 4),
        (
            "CALL graphistry.igraph.articulation_points() YIELD nodeId, articulation_points RETURN nodeId, articulation_points",
            {"nodeId", "articulation_points"},
            0,
        ),
    ],
    ids=["vector-row", "graph-write", "list-row"],
)
def test_cypher_igraph_return_families_keep_polars(query, expected_node_columns, expected_edge_rows):
    polars = pytest.importorskip("polars")
    pytest.importorskip("igraph")
    nodes = polars.DataFrame({"id": [0, 1, 2, 3, 4]})
    edges = polars.DataFrame(
        {"src": [0, 1, 2, 3, 0, 2], "dst": [1, 2, 3, 4, 2, 4]}
    )
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")

    result = graph.gfql(query)

    assert isinstance(result._nodes, polars.DataFrame)
    assert isinstance(result._edges, polars.DataFrame)
    assert set(result._nodes.columns) == expected_node_columns
    assert result._nodes.height == 5
    assert result._edges.height == expected_edge_rows
