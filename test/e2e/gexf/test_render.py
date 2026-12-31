"""Render a PyGraphistry export using only the data read by NetworkX."""

from pathlib import Path

import pandas as pd
import pytest

import graphistry
from graphistry.plugins.gexf import gexf_to_dfs

nx = pytest.importorskip("networkx")
pytest.importorskip("matplotlib")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image, ImageColor


def _render(graph, path: Path) -> None:
    fig = Figure(figsize=(3.2, 2.2), dpi=100, facecolor="white")
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 320), ylim=(0, 220))
    ax.set_axis_off()

    positions, colors, sizes = {}, [], []
    for node, viz in graph.nodes.data("viz"):
        positions[node] = (viz["position"]["x"], viz["position"]["y"])
        colors.append(tuple(viz["color"][c] / 255 for c in "rgb"))
        sizes.append(viz["size"])

    nx.draw_networkx_nodes(graph, positions, ax=ax, node_color=colors, node_size=sizes)
    nx.draw_networkx_edges(graph, positions, ax=ax, node_size=sizes, edge_color="black", width=2)
    canvas.print_png(path)


@pytest.mark.parametrize(
    "directed, bound, node_only",
    [(True, True, False), (False, False, False), (True, False, True)],
    ids=["directed", "undirected", "nodes-only"],
)
def test_gexf_render(tmp_path, directed, bound, node_only):
    nodes = pd.DataFrame(
        {
            "node_id": ["a", "b", "c"],
            "label": ["São Paulo", "A & B", "東京 <東>"],
            "group": ["west", "central", "east"],
            "viz_x": [40.0, 160.0, 280.0],
            "viz_y": [40.0, 180.0, 40.0],
            "viz_color": ["#2277BB", "#EE9944", "#009966"],
            "viz_size": [300.0, 500.0, 700.0],
        }
    )
    # A repeated index should not turn into two identical edge IDs.
    edges = pd.DataFrame(
        {
            "source": ["a", "b"],
            "target": ["b", "c"],
            "relation": ["A & B", "東"],
        },
        index=[5, 5],
    )
    if node_only:
        edges = edges.iloc[:0]
    if bound:
        edges["edge_id"] = ["e1", "e2"]

    g = graphistry.nodes(nodes, "node_id").edges(edges, "source", "target")
    g = g.bind(point_title="label", edge="edge_id" if bound else None)
    path = tmp_path / "graph.gexf"
    g.to_gexf(str(path), directed=directed)

    read_edges, read_nodes, _ = gexf_to_dfs(str(path))
    pd.testing.assert_frame_equal(read_nodes[nodes.columns], nodes)
    assert list(read_edges.source) == list(edges.source)
    assert list(read_edges.target) == list(edges.target)

    graph = nx.read_gexf(path)
    assert graph.is_directed() == directed
    assert set(graph) == set(nodes.node_id)
    assert graph.number_of_edges() == len(edges)
    for row in nodes.itertuples():
        attrs = graph.nodes[row.node_id]
        assert (attrs["label"], attrs["group"]) == (row.label, row.group)
        assert attrs["viz"]["size"] == row.viz_size
    if not node_only:
        ids = ["e1", "e2"] if bound else ["0", "1"]
        assert read_edges.edge_id.tolist() == ids
        assert read_edges.relation.tolist() == edges.relation.tolist()
        for row, edge_id in zip(edges.itertuples(), ids):
            attrs = graph[row.source][row.target]
            assert (attrs["id"], attrs["relation"]) == (edge_id, row.relation)

    png = tmp_path / "graph.png"
    _render(graph, png)
    with Image.open(png) as image:
        # One data unit per pixel. PNG rows start at the top.
        for row in nodes.itertuples():
            center = (int(row.viz_x), image.height - int(row.viz_y))
            assert image.getpixel(center)[:3] == ImageColor.getrgb(row.viz_color)
        for midpoint in [(100, 110), (220, 110)]:
            pixel = image.getpixel(midpoint)[:3]
            if node_only:
                assert pixel == (255, 255, 255)
            else:
                assert max(pixel) < 128
