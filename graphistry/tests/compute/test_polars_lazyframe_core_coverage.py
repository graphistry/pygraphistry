"""Regression coverage for Polars LazyFrame inputs across PlotterBase, ComputeMixin, collapse, and filter_by_dict."""
from typing import Callable, List, Tuple
from unittest.mock import patch
import warnings

import pandas as pd
import pytest

import graphistry
from graphistry.compute.collapse import collapse_by
from graphistry.compute.filter_by_dict import (
    filter_by_dict,
    filter_edges_by_dict,
    filter_nodes_by_dict,
    resolve_filter_column,
)
from graphistry.compute.lazy_frames import is_lazy
from graphistry.compute.util import generate_safe_column_name

pl = pytest.importorskip("polars")


def _spy_collect_shapes(monkeypatch: pytest.MonkeyPatch) -> List[Tuple[int, int]]:
    shapes: List[Tuple[int, int]] = []
    original = pl.LazyFrame.collect

    def spy(frame, *args, **kwargs):
        out = original(frame, *args, **kwargs)
        shapes.append(out.shape)
        return out

    monkeypatch.setattr(pl.LazyFrame, "collect", spy)
    return shapes


def _build_graph(nodes_kind: str, edges_kind: str):
    n_pd = pd.DataFrame({"id": ["a", "b", "c"], "type": ["p", "p", "q"], "score": [1, 2, 3]})
    e_pd = pd.DataFrame({"s": ["a", "b"], "d": ["b", "c"], "w": [10, 20]})
    frames = {
        "lazy": (pl.DataFrame(n_pd).lazy(), pl.DataFrame(e_pd).lazy()),
        "eager": (pl.DataFrame(n_pd), pl.DataFrame(e_pd)),
        "pandas": (n_pd, e_pd),
        "none": (None, None),
    }
    nodes = frames[nodes_kind][0]
    edges = frames[edges_kind][1]
    g = graphistry.edges(edges, "s", "d")
    if nodes is not None:
        g = g.nodes(nodes, "id")
    return g


@pytest.fixture
def lazy_graph():
    return _build_graph("lazy", "lazy")


@pytest.fixture
def empty_lazy_graph():
    n = pl.LazyFrame(
        {"id": [], "type": [], "score": []},
        schema={"id": pl.String, "type": pl.String, "score": pl.Int64},
    )
    e = pl.LazyFrame(
        {"s": [], "d": [], "w": []},
        schema={"s": pl.String, "d": pl.String, "w": pl.Int64},
    )
    return graphistry.nodes(n, "id").edges(e, "s", "d")


# --- PlotterBase ---


def test_plotterbase_binding_and_metadata_stay_lazy(monkeypatch, lazy_graph) -> None:
    shapes = _spy_collect_shapes(monkeypatch)
    styled = (
        lazy_graph
        .encode_point_color("type")
        .encode_edge_color("w")
        .encode_point_size("score")
        .encode_edge_size("w")
        .addStyle(bg={"color": "black"})
        .settings(height=400)
    )
    assert is_lazy(styled._nodes)
    assert is_lazy(styled._edges)
    assert shapes == []
    au = styled._make_arrow_dataset(styled._edges, styled._nodes, "n", "d", None)
    assert au is not None
    assert shapes == []


def test_plotterbase_plot_skip_upload_accepts_lazy_frames(lazy_graph) -> None:
    with patch.object(lazy_graph._pygraphistry, "refresh", return_value=None):
        au = lazy_graph.plot(render=False, skip_upload=True)
    assert au is not None
    assert au.edges.num_rows == 2
    assert au.nodes.num_rows == 3


def test_plotterbase_to_arrow_accepts_lazy_frames(lazy_graph) -> None:
    assert lazy_graph.to_arrow(lazy_graph._edges).num_rows == 2
    assert lazy_graph.to_arrow(lazy_graph._nodes).num_rows == 3


@pytest.mark.parametrize(
    "columns, expected_title",
    [
        (["id", "Title", "score"], "Title"),
        (["id", "display_name", "score"], "display_name"),
        (["id", "score"], "id"),
    ],
    ids=["exact_match", "substring_match", "node_id_fallback"],
)
def test_plotterbase_infer_labels_reads_schema_only_for_lazy_frames(
    monkeypatch, columns, expected_title
) -> None:
    data = {col: ["a", "b"] for col in columns}
    g = graphistry.nodes(pl.LazyFrame(data), "id").edges(
        pl.LazyFrame({"s": ["a"], "d": ["b"]}), "s", "d"
    )
    shapes = _spy_collect_shapes(monkeypatch)
    out = g.infer_labels()
    assert out._point_title == expected_title
    assert shapes == []


def test_plotterbase_infer_labels_handles_eager_polars_dataframe() -> None:
    g = graphistry.nodes(pl.DataFrame({"id": ["a", "b"], "label": ["x", "y"]}), "id").edges(
        pl.DataFrame({"s": ["a"], "d": ["b"]}), "s", "d"
    )
    assert g.infer_labels()._point_title == "label"


# --- ComputeMixin ---


@pytest.mark.parametrize(
    "nodes_kind, edges_kind",
    [
        ("lazy", "lazy"),
        ("lazy", "pandas"),
        ("pandas", "lazy"),
        ("none", "lazy"),
    ],
)
@pytest.mark.parametrize(
    "method, expected_col",
    [
        ("get_indegrees", "degree_in"),
        ("get_outdegrees", "degree_out"),
        ("get_degrees", "degree"),
    ],
)
def test_compute_degrees_accept_lazy_frames(nodes_kind, edges_kind, method, expected_col) -> None:
    g = _build_graph(nodes_kind, edges_kind)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        out = getattr(g, method)()
    assert expected_col in out._nodes.columns
    assert len(out._nodes) == 3


def test_compute_degrees_empty_lazy_graph(empty_lazy_graph) -> None:
    assert len(empty_lazy_graph.get_indegrees()._nodes) == 0
    assert len(empty_lazy_graph.get_outdegrees()._nodes) == 0
    deg = empty_lazy_graph.get_degrees()._nodes
    assert len(deg) == 0 and {"degree", "degree_in", "degree_out"} <= set(deg.columns)


@pytest.mark.parametrize(
    "selector",
    [["a", "b"], {"type": ["p"]}],
    ids=["list", "dict"],
)
def test_keep_nodes_accepts_lazy_frames(lazy_graph, selector) -> None:
    out = lazy_graph.keep_nodes(selector)
    assert sorted(out._nodes["id"].tolist()) == ["a", "b"]
    assert len(out._edges) == 1


@pytest.mark.parametrize(
    "nodes_kind, edges_kind",
    [
        ("lazy", "lazy"),
        ("eager", "eager"),
        ("lazy", "pandas"),
        ("pandas", "lazy"),
        ("none", "lazy"),
    ],
)
def test_drop_nodes_accepts_polars_frames(nodes_kind, edges_kind) -> None:
    g = _build_graph(nodes_kind, edges_kind)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        out = g.drop_nodes(["c"])
    assert len(out._edges) == 1
    assert out._edges["s"].tolist() == ["a"] and out._edges["d"].tolist() == ["b"]
    if out._nodes is not None:
        assert sorted(out._nodes["id"].tolist()) == ["a", "b"]


def test_drop_nodes_empty_selector_returns_graph_unchanged(monkeypatch, lazy_graph) -> None:
    shapes = _spy_collect_shapes(monkeypatch)
    out = lazy_graph.drop_nodes([])
    assert out is lazy_graph
    assert shapes == []


def test_materialize_nodes_reuse_with_polars_engine_does_not_collect(
    monkeypatch, lazy_graph
) -> None:
    shapes = _spy_collect_shapes(monkeypatch)
    out = lazy_graph.materialize_nodes(reuse=True, engine="polars")
    assert is_lazy(out._nodes) and is_lazy(out._edges)
    assert shapes == []


def test_hop_and_chain_accept_lazy_frames(lazy_graph) -> None:
    seeds = pl.DataFrame({"id": ["a"]})
    hopped = lazy_graph.hop(nodes=seeds, hops=1, engine="polars")
    assert sorted(hopped._nodes["id"].to_list()) == ["a", "b"]
    assert len(hopped._edges) == 1

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        chained = lazy_graph.chain(
            [graphistry.n({"type": "p"}), graphistry.e_forward(), graphistry.n()],
            engine="polars",
        )
    assert len(chained._edges) == 2
    assert sorted(chained._nodes["id"].to_list()) == ["a", "b", "c"]


# --- filter_by_dict ---


def test_resolve_filter_column_reads_schema_only_for_lazy_frame(monkeypatch, lazy_graph) -> None:
    shapes = _spy_collect_shapes(monkeypatch)
    assert resolve_filter_column(lazy_graph._nodes, "type", "p") == ("type", "p")
    assert shapes == []


def test_filter_by_dict_empty_dict_does_not_collect(monkeypatch, lazy_graph) -> None:
    shapes = _spy_collect_shapes(monkeypatch)
    assert filter_by_dict(lazy_graph._nodes, {}) is lazy_graph._nodes
    assert shapes == []


@pytest.mark.parametrize(
    "query, expected_count",
    [
        ({"type": "p"}, 2),
        ({"score": graphistry.gt(1)}, 2),
        ({"label__p": True}, 2),
    ],
    ids=["equality", "gt_predicate", "label_rewrite"],
)
def test_filter_by_dict_accepts_lazy_frame(lazy_graph, query, expected_count) -> None:
    out = filter_by_dict(lazy_graph._nodes, query)
    assert len(out) == expected_count


def test_filter_nodes_and_edges_by_dict_accept_lazy_frames(lazy_graph, empty_lazy_graph) -> None:
    n_out = filter_nodes_by_dict(lazy_graph, {"type": "p"})
    assert len(n_out._nodes) == 2 and is_lazy(n_out._edges)
    e_out = filter_edges_by_dict(lazy_graph, {"w": graphistry.gt(15)})
    assert len(e_out._edges) == 1 and is_lazy(e_out._nodes)
    assert len(filter_by_dict(empty_lazy_graph._nodes, {"type": "p"})) == 0


# --- collapse & generate_safe_column_name ---


@pytest.mark.parametrize("kind", ["lazy", "eager"])
def test_collapse_by_accepts_polars_frames_without_warning(kind) -> None:
    g = _build_graph(kind, kind)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = collapse_by(g, "a", "a", "p", "type", {}, verbose=False)
    perf_warnings = [w for w in caught if issubclass(w.category, pl.exceptions.PerformanceWarning)]
    assert perf_warnings == []
    assert out._nodes is not None and out._edges is not None
    assert out._node == "node_final"


def test_generate_safe_column_name_reads_schema_only_for_lazy_frame(
    monkeypatch, lazy_graph
) -> None:
    shapes = _spy_collect_shapes(monkeypatch)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        col = generate_safe_column_name("node_collapse", lazy_graph._nodes)
    perf_warnings = [w for w in caught if issubclass(w.category, pl.exceptions.PerformanceWarning)]
    assert perf_warnings == []
    assert shapes == []
    assert "node_collapse" in col
