import pandas as pd
import pytest

import graphistry
from graphistry.compute.engine_coercion import ensure_pandas
from graphistry.compute.gfql.policy.stats import extract_graph_stats
from graphistry.compute.lazy_frames import ensure_eager, frame_columns, frame_row_count, is_lazy

pl = pytest.importorskip("polars")


@pytest.fixture
def lazy_graph(tmp_path):
    pl.DataFrame({"id": [0, 1, 2]}).write_parquet(tmp_path / "nodes.parquet")
    pl.DataFrame({"s": [0, 1], "d": [1, 2]}).write_parquet(tmp_path / "edges.parquet")
    return graphistry.nodes(pl.scan_parquet(tmp_path / "nodes.parquet"), "id").edges(
        pl.scan_parquet(tmp_path / "edges.parquet"), "s", "d")


def _spy_collect_shapes(monkeypatch):
    shapes = []
    original = pl.LazyFrame.collect

    def spy(frame, *args, **kwargs):
        out = original(frame, *args, **kwargs)
        shapes.append(out.shape)
        return out

    monkeypatch.setattr(pl.LazyFrame, "collect", spy)
    return shapes


@pytest.mark.parametrize("frame", [pd.DataFrame({"a": [1, 2]}), pl.DataFrame({"a": [1, 2]})])
def test_eager_frames_are_not_lazy_and_keep_their_answers(frame) -> None:
    assert not is_lazy(frame)
    assert frame_columns(frame) == ["a"]
    assert frame_row_count(frame) == 2
    assert ensure_eager(frame) is frame


def test_lazy_probes_read_only_what_they_need(monkeypatch) -> None:
    frame = pl.LazyFrame({"a": [1, 2, 3]}).filter(pl.col("a") > 1)
    shapes = _spy_collect_shapes(monkeypatch)
    assert is_lazy(frame)
    assert frame_columns(frame) == ["a"]
    assert shapes == []
    assert frame_row_count(frame) == 2
    assert shapes == [(1, 1)]
    assert ensure_eager(frame)["a"].to_list() == [2, 3]


def test_policy_stats_count_lazy_frames(monkeypatch, lazy_graph) -> None:
    shapes = _spy_collect_shapes(monkeypatch)
    stats = extract_graph_stats(lazy_graph)
    assert shapes == [(1, 1), (1, 1)]
    assert (stats["nodes"], stats["edges"]) == (3, 2)
    assert stats["edge_bytes"] > 0


@pytest.mark.parametrize("limit, message", [
    ({"max_nodes": 1}, "Graph has 3 nodes; exceeds max_nodes=1"),
    ({"max_edges": 1}, "Graph has 2 edges; exceeds max_edges=1"),
])
def test_plot_static_limits_apply_to_lazy_frames(lazy_graph, limit, message) -> None:
    with pytest.raises(ValueError, match=message):
        lazy_graph.plot_static(**limit)


def test_render_graphviz_limits_apply_to_lazy_frames(lazy_graph) -> None:
    with pytest.raises(ValueError, match="Graph has 2 edges; exceeds max_edges=1"):
        lazy_graph.render_graphviz(max_edges=1)


def test_ensure_pandas_accepts_a_lazy_frame() -> None:
    out = ensure_pandas(pl.LazyFrame({"a": [1, 2]}))
    assert isinstance(out, pd.DataFrame) and out["a"].tolist() == [1, 2]


@pytest.mark.parametrize("lazy", [True, False])
def test_plot_static_mermaid_on_polars_matches_pandas(lazy_graph, lazy) -> None:
    nodes, edges = lazy_graph._nodes.collect(), lazy_graph._edges.collect()
    pandas_graph = graphistry.nodes(nodes.to_pandas(), "id").edges(edges.to_pandas(), "s", "d")
    polars_graph = lazy_graph if lazy else graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    assert polars_graph.plot_static(engine="mermaid-code") == pandas_graph.plot_static(engine="mermaid-code")
    assert is_lazy(polars_graph._edges) is lazy


@pytest.mark.parametrize("source, destination, ids", [("s", "d", [0, 1, 2]), ("s", "s", [0, 1])])
def test_materialize_nodes_reads_only_endpoints_and_keeps_edges_lazy(
    monkeypatch, lazy_graph, source, destination, ids,
) -> None:
    wide = lazy_graph._edges.with_columns(pl.lit("x").alias("payload"))
    g = graphistry.edges(wide, source, destination)
    shapes = _spy_collect_shapes(monkeypatch)
    out = g.materialize_nodes(engine="polars")
    assert sorted(out._nodes[out._node].to_list()) == ids
    assert is_lazy(out._edges)
    # Older Polars also collects inside eager operations, so bound the width instead of listing it.
    assert max(width for _, width in shapes) == len({source, destination})


def test_materialize_nodes_of_empty_lazy_edges() -> None:
    empty = pl.LazyFrame({"s": [], "d": []}, schema={"s": pl.Int64, "d": pl.Int64})
    out = graphistry.edges(empty, "s", "d").materialize_nodes(engine="polars")
    assert out._nodes.shape == (0, 1)


def test_layout_graphviz_accepts_lazy_frames(lazy_graph) -> None:
    pytest.importorskip("pygraphviz")
    out = lazy_graph.layout_graphviz("dot")._nodes
    assert {"id", "x", "y"} <= set(frame_columns(out)) and frame_row_count(out) == 3


@pytest.mark.parametrize("method", ["plot_static", "render_graphviz"])
def test_edge_limit_is_checked_before_nodes_are_derived(monkeypatch, lazy_graph, method) -> None:
    g = graphistry.edges(lazy_graph._edges, "s", "d")
    shapes = _spy_collect_shapes(monkeypatch)
    with pytest.raises(ValueError, match="Graph has 2 edges; exceeds max_edges=1"):
        getattr(g, method)(max_edges=1)
    assert shapes == [(1, 1)]


@pytest.mark.parametrize("limits, message", [
    ({"max_nodes": 3, "max_edges": 2}, None),
    ({"max_nodes": 2, "max_edges": 2}, "Graph has 3 nodes; exceeds max_nodes=2"),
    ({"max_nodes": 3, "max_edges": 1}, "Graph has 2 edges; exceeds max_edges=1"),
], ids=["at_both_limits", "one_node_over", "one_edge_over"])
def test_a_lazy_graph_at_its_limits_is_plotted_and_one_over_is_refused(lazy_graph, limits, message) -> None:
    if message is None:
        assert lazy_graph.plot_static(engine="mermaid-code", **limits)
        return
    with pytest.raises(ValueError, match=message):
        lazy_graph.plot_static(engine="mermaid-code", **limits)
