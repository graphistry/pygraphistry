"""Successive hop stages keep their own distance labels (#2821)."""
import pandas as pd
import pytest

import graphistry
from graphistry.compute.ast import n, e_forward


@pytest.fixture
def successive_graph():
    nodes = pd.DataFrame({
        "id": [1, 2, 3, 4, 5],
        "w": pd.Series([10, 20, 30, 40, 50], dtype="Int64"),
    })
    edges = pd.DataFrame({
        "eid": ["e1", "e2", "e3", "e4"],
        "s": [1, 2, 3, 2],
        "d": [2, 3, 4, 5],
    })
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d", edge="eid")


def test_successive_output_windows_keep_second_stage_node_and_edge_labels(successive_graph):
    out = successive_graph.gfql([
        n({"id": 1}),
        e_forward(hops=1, output_min_hops=1, output_max_hops=1,
                  label_node_hops="node_hop_a", label_edge_hops="edge_hop_a"),
        e_forward(hops=2, output_min_hops=2, output_max_hops=2,
                  label_node_hops="node_hop_b", label_edge_hops="edge_hop_b"),
        n(),
    ], engine="pandas")

    nodes = out._nodes.sort_values("id").set_index("id")
    assert list(nodes.index) == [1, 2, 3, 4]
    assert nodes.loc[2, "node_hop_a"] == 1
    assert pd.isna(nodes.loc[2, "node_hop_b"])
    # Node 4 only belongs to the second output window; its stage-2 distance must survive.
    assert pd.isna(nodes.loc[4, "node_hop_a"])
    assert nodes.loc[4, "node_hop_b"] == 2

    edges = out._edges.sort_values("eid").set_index("eid")
    assert list(edges.index) == ["e1", "e3"]
    assert edges.loc["e1", "edge_hop_a"] == 1
    assert pd.isna(edges.loc["e1", "edge_hop_b"])
    assert pd.isna(edges.loc["e3", "edge_hop_a"])
    assert edges.loc["e3", "edge_hop_b"] == 2
