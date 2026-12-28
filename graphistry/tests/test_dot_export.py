import pandas as pd
import numpy as np
import pytest

import graphistry
import graphistry.dot_export as dot_export
from graphistry.dot_export import to_dot, to_mermaid


def _small_graph():
    nodes = pd.DataFrame({"id": ["a", "b", "c"], "name": ["A", "B", "C"]})
    edges = pd.DataFrame({"s": ["a", "b"], "d": ["b", "c"]})
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def test_dot_small_graph():
    out = to_dot(_small_graph())
    assert out.startswith("digraph G {")
    assert '  "a" [label="a"];' in out
    assert '  "a" -> "b";' in out
    assert '  "b" -> "c";' in out


def test_mermaid_small_graph():
    out = to_mermaid(_small_graph())
    assert out.startswith("flowchart LR")
    assert '  n0["a"]' in out
    assert "  n0 --> n1" in out
    assert "  n1 --> n2" in out


def test_max_nodes_drops_dangling_edges():
    nodes = pd.DataFrame({"id": ["a", "b", "c", "d"], "name": ["A", "B", "C", "D"]})
    edges = pd.DataFrame({"s": ["a", "b", "c"], "d": ["b", "c", "d"]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")

    dot = to_dot(g, max_nodes=2)
    assert '"d"' not in dot
    assert '  "a" -> "b";' in dot
    assert '  "b" -> "c";' not in dot

    mermaid = to_mermaid(g, max_nodes=2)
    assert "n0 --> n1" in mermaid
    assert "n1 --> n2" not in mermaid


def test_empty_graph():
    g = graphistry.nodes(pd.DataFrame({"id": []}), "id").edges(pd.DataFrame({"s": [], "d": []}), "s", "d")
    assert to_dot(g) == "digraph G {\n}\n"
    assert to_mermaid(g) == "flowchart LR\n"


def test_unbound_graph_exports_empty_diagrams():
    g = graphistry.bind()
    assert to_dot(g) == "digraph G {\n}\n"
    assert to_mermaid(g) == "flowchart LR\n"


def test_mermaid_literal_markup_and_hash_are_text():
    graph = graphistry.nodes(pd.DataFrame({"id": ["<br/> #quot;"]}), "id")
    assert 'n0["#60;br/#62; #35;quot;"]' in to_mermaid(graph)


def test_quotes_are_escaped():
    nodes = pd.DataFrame({"id": ['a"b'], "name": ["x"]})
    edges = pd.DataFrame({"s": ['a"b'], "d": ['a"b']})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")

    dot = to_dot(g)
    assert '"a\\"b" [label="a\\"b"];' in dot
    assert '"a\\"b" -> "a\\"b";' in dot

    mermaid = to_mermaid(g)
    assert 'n0["a#quot;b"]' in mermaid


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_edges_only_graph_exports_derived_nodes(engine):
    edges = pd.DataFrame({"s": ["a", "b"], "d": ["b", "c"]})
    if engine == "polars":
        pl = pytest.importorskip("polars")

        edges = pl.from_pandas(edges)
    g = graphistry.edges(edges, "s", "d")

    assert (
        to_dot(g)
        == 'digraph G {\n  "a" [label="a"];\n  "b" [label="b"];\n  "c" [label="c"];\n  "a" -> "b";\n  "b" -> "c";\n}\n'
    )
    assert to_mermaid(g) == 'flowchart LR\n  n0["a"]\n  n1["b"]\n  n2["c"]\n  n0 --> n1\n  n1 --> n2\n'


def test_duplicate_edges_and_self_loop_are_deterministic():
    nodes = pd.DataFrame({"id": ["a", "b"]})
    edges = pd.DataFrame({"s": ["a", "a", "b", "b"], "d": ["b", "b", "a", "a"]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")

    assert to_dot(g) == 'digraph G {\n  "a" [label="a"];\n  "b" [label="b"];\n  "a" -> "b";\n  "b" -> "a";\n}\n'
    assert to_mermaid(g) == 'flowchart LR\n  n0["a"]\n  n1["b"]\n  n0 --> n1\n  n1 --> n0\n'


def test_self_loop_is_exported_once():
    nodes = pd.DataFrame({"id": ["a"]})
    edges = pd.DataFrame({"s": ["a", "a"], "d": ["a", "a"]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")

    assert to_dot(g).count('  "a" -> "a";') == 1
    assert to_mermaid(g).count("  n0 --> n0") == 1


def test_edge_with_missing_endpoint_is_dropped():
    nodes = pd.DataFrame({"id": ["a", "b"]})
    edges = pd.DataFrame({"s": ["a", "b"], "d": ["b", "missing"]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")

    assert '  "b" -> "missing";' not in to_dot(g)
    assert "n1 --> missing" not in to_mermaid(g)


def test_mixed_ids_sort_and_dedup_as_text():
    nodes = pd.DataFrame({"id": [1, "1", 10, 2]})
    edges = pd.DataFrame({"s": [1, "1", 10], "d": ["1", 10, 2]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")

    dot = to_dot(g)
    mermaid = to_mermaid(g)
    assert [line for line in dot.splitlines()[1:-1] if "[label=" in line] == [
        '  "1" [label="1"];',
        '  "10" [label="10"];',
        '  "2" [label="2"];',
    ]
    assert "  n0 --> n1" in mermaid


def test_escaping_covers_backslash_newline_quote_and_unicode():
    nodes = pd.DataFrame({"id": ['a\\b"c\nd é']})
    edges = pd.DataFrame({"s": ['a\\b"c\nd é'], "d": ['a\\b"c\nd é']})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    escaped = 'a\\\\b\\"c\\nd é'

    dot = to_dot(g)
    mermaid = to_mermaid(g)
    assert f'  "{escaped}" [label="{escaped}"];' in dot
    assert f'  "{escaped}" -> "{escaped}";' in dot
    assert '  n0["a\\b#quot;c<br/>d é"]' in mermaid


def test_exact_max_nodes_keeps_touching_edge_and_next_node_is_dropped():
    nodes = pd.DataFrame({"id": ["a", "b", "z"]})
    edges = pd.DataFrame({"s": ["a", "b"], "d": ["b", "z"]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")

    dot = to_dot(g, max_nodes=2)
    mermaid = to_mermaid(g, max_nodes=2)
    assert '  "a" -> "b";' in dot and '"z"' not in dot and '"b" -> "z";' not in dot
    assert "n0 --> n1" in mermaid and "n2" not in mermaid


def test_max_edges_caps_after_deduplication():
    nodes = pd.DataFrame({"id": ["a", "b", "c", "d"]})
    edges = pd.DataFrame({"s": ["d", "a", "a", "a"], "d": ["a", "d", "b", "c"]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")

    dot = to_dot(g, max_edges=2)
    mermaid = to_mermaid(g, max_edges=2)
    assert dot.count(" -> ") == 2
    assert '  "a" -> "b";' in dot and '  "a" -> "c";' in dot
    assert mermaid.count(" --> ") == 2


def test_pandas_index_fallback_when_no_binding_or_id_column():
    nodes = pd.DataFrame({"name": ["A", "B", "C"]}, index=["x", "a", "y"])
    edges = pd.DataFrame({"s": ["x", "a"], "d": ["a", "y"]})
    g = graphistry.nodes(nodes).edges(edges, "s", "d")

    assert g._node is None
    assert '  "a" -> "y";' in to_dot(g)
    assert to_mermaid(g) == 'flowchart LR\n  n0["a"]\n  n1["x"]\n  n2["y"]\n  n0 --> n2\n  n1 --> n0\n'


@pytest.mark.parametrize("frame_type", ["pandas", "polars"])
def test_null_node_ids_and_endpoints_drop_consistently(frame_type):
    nodes = pd.DataFrame({"id": ["a", None, "b"]})
    edges = pd.DataFrame({"s": ["a", None, "b"], "d": ["b", "a", None]})
    if frame_type == "polars":
        pl = pytest.importorskip("polars")

        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")

    dot = to_dot(g)
    mermaid = to_mermaid(g)
    assert "None" not in dot and "None" not in mermaid
    assert '  "a" -> "b";' in dot
    assert "n0 --> n1" in mermaid


@pytest.mark.parametrize("frame_type", ["pandas", "polars"])
def test_boolean_ids_keep_python_casing(frame_type):
    nodes = pd.DataFrame({"id": [True, False]})
    edges = pd.DataFrame({"s": [True, True], "d": [False, False]})
    if frame_type == "polars":
        pl = pytest.importorskip("polars")

        nodes_frame, edges_frame = pl.from_pandas(nodes), pl.from_pandas(edges)
    else:
        nodes_frame, edges_frame = nodes, edges
    g = graphistry.nodes(nodes_frame, "id").edges(edges_frame, "s", "d")

    assert to_dot(g) == 'digraph G {\n  "False" [label="False"];\n  "True" [label="True"];\n  "True" -> "False";\n}\n'


def test_pandas_indexed_node_id_does_not_ambiguate_sort():
    nodes = pd.DataFrame({"id": [True, False]}).set_index("id", drop=False)
    edges = pd.DataFrame({"s": [True], "d": [False]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")

    assert to_dot(g) == 'digraph G {\n  "False" [label="False"];\n  "True" [label="True"];\n  "True" -> "False";\n}\n'
    assert to_mermaid(g) == 'flowchart LR\n  n0["False"]\n  n1["True"]\n  n1 --> n0\n'


def test_edges_only_mixed_object_ids_canonicalize_before_dedup():
    forward = pd.DataFrame({"s": [True, 1, None], "d": ["a", "b", "c"]})
    reverse = pd.DataFrame({"s": [None, 1, True], "d": ["c", "b", "a"]})

    expected_dot = (
        "digraph G {\n"
        '  "1" [label="1"];\n'
        '  "True" [label="True"];\n'
        '  "a" [label="a"];\n'
        '  "b" [label="b"];\n'
        '  "1" -> "b";\n'
        '  "True" -> "a";\n'
        "}\n"
    )
    expected_mermaid = 'flowchart LR\n  n0["1"]\n  n1["True"]\n  n2["a"]\n  n3["b"]\n  n0 --> n3\n  n1 --> n2\n'

    assert to_dot(graphistry.edges(forward, "s", "d")) == expected_dot
    assert to_mermaid(graphistry.edges(forward, "s", "d")) == expected_mermaid
    assert to_dot(graphistry.edges(reverse, "s", "d")) == expected_dot
    assert to_mermaid(graphistry.edges(reverse, "s", "d")) == expected_mermaid


@pytest.mark.parametrize("frame_type", ["pandas", "polars"])
def test_nullable_boolean_ids_preserve_missing_nodes_and_endpoints(frame_type):
    nodes = pd.DataFrame({"id": pd.Series([True, None, False], dtype="boolean")})
    edges = pd.DataFrame({"s": pd.Series([True, None], dtype="boolean"), "d": pd.Series([True, True], dtype="boolean")})
    if frame_type == "polars":
        pl = pytest.importorskip("polars")

        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")

    for exporter in [to_dot, to_mermaid]:
        text = exporter(g)
        assert "None" not in text and "null" not in text.lower()
        if exporter is to_dot:
            assert '  "True" -> "True";' in text
            assert '  "False" -> "True";' not in text
        else:
            assert "n1 --> n1" in text
            assert "n0 --> n1" not in text


def test_null_source_and_destination_drop_separately():
    nodes = pd.DataFrame({"id": ["a", "b"]})
    edges = pd.DataFrame({"s": [None, "a", "a"], "d": ["b", None, "b"]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")

    assert to_dot(g) == 'digraph G {\n  "a" [label="a"];\n  "b" [label="b"];\n  "a" -> "b";\n}\n'
    assert to_mermaid(g) == 'flowchart LR\n  n0["a"]\n  n1["b"]\n  n0 --> n1\n'


def test_same_source_destination_binding_exports_one_key_pair():
    nodes = pd.DataFrame({"id": ["a", "b"]})
    edges = pd.DataFrame({"s": ["a", "a"], "unused": ["b", "c"]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "s")

    assert g._source == g._destination == "s"
    assert to_dot(g) == 'digraph G {\n  "a" [label="a"];\n  "b" [label="b"];\n  "a" -> "a";\n}\n'
    assert to_mermaid(g) == 'flowchart LR\n  n0["a"]\n  n1["b"]\n  n0 --> n0\n'


def test_negative_caps_are_rejected():
    g = _small_graph()
    with pytest.raises(ValueError, match="non-negative"):
        to_dot(g, max_nodes=-1)
    with pytest.raises(ValueError, match="non-negative"):
        to_dot(g, max_edges=-1)
    with pytest.raises(ValueError, match="non-negative"):
        to_mermaid(g, max_nodes=-1)
    with pytest.raises(ValueError, match="non-negative"):
        to_mermaid(g, max_edges=-1)


@pytest.mark.parametrize("edges_only", [False, True], ids=["node_table", "edges_only"])
def test_large_numeric_input_reduces_before_host_conversion(monkeypatch, edges_only):
    size = 200_001
    nodes = pd.DataFrame({"id": np.arange(size)})
    edges = pd.DataFrame(
        {
            "s": np.arange(150_000) % size,
            "d": (np.arange(150_000) + 1) % size,
        }
    )
    if edges_only:
        g = graphistry.edges(edges, "s", "d")
    else:
        g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")

    lengths = []
    original = dot_export.series_to_pylist

    def track_conversion(values):
        lengths.append(len(values))
        return original(values)

    monkeypatch.setattr(dot_export, "series_to_pylist", track_conversion)
    dot = to_dot(g, max_nodes=64, max_edges=128)
    mermaid = to_mermaid(g, max_nodes=64, max_edges=128)

    assert len(lengths) > 0 and max(lengths) <= 128
    assert "value-0000064" not in dot and "n64" not in mermaid


def test_empty_edges_only_graph_exports_headers_only():
    edges = pd.DataFrame({"s": [], "d": []})
    g = graphistry.edges(edges, "s", "d")

    assert to_dot(g) == "digraph G {\n}\n"
    assert to_mermaid(g) == "flowchart LR\n"


@pytest.mark.parametrize("exporter", [to_dot, to_mermaid])
def test_pandas_and_polars_graphs_export_identical_text(exporter):
    nodes = pd.DataFrame({"id": ["a", "b", "c"], "name": ["A", "B", "C"]})
    edges = pd.DataFrame({"s": ["a", "b"], "d": ["b", "c"]})
    pl = pytest.importorskip("polars")

    pandas_g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    polars_g = graphistry.nodes(pl.from_pandas(nodes), "id").edges(pl.from_pandas(edges), "s", "d")
    assert exporter(pandas_g) == exporter(polars_g)


@pytest.mark.parametrize("lazy_side", ["both", "nodes", "edges", "edges_only"])
@pytest.mark.parametrize("limits", [{}, {"max_edges": 2}, {"max_edges": 0}, {"max_nodes": 0}, {"max_nodes": 2}], ids=str)
@pytest.mark.parametrize("empty_edges", [False, True], ids=["edges", "empty_edges"])
def test_lazy_polars_frames_export_like_eager_ones(lazy_side, limits, empty_edges):
    pl = pytest.importorskip("polars")
    big = 2**53 + 1
    nodes = pl.DataFrame({"id": [big, 3, None, 1, 2]})
    edges = pl.DataFrame({"s": [big, 1, 1, 2, None, 3], "d": [1, 2, 2, 2, 1, big]})
    if empty_edges:
        edges = edges.clear()

    def graph(node_table, edge_table):
        bound = graphistry.edges(edge_table, "s", "d")
        return bound if lazy_side == "edges_only" else bound.nodes(node_table, "id")

    node_table = nodes.lazy() if lazy_side in ("both", "nodes") else nodes
    edge_table = edges if lazy_side == "nodes" else edges.lazy()
    g = graph(node_table, edge_table)
    for exporter in (to_dot, to_mermaid):
        assert exporter(g, **limits) == exporter(graph(nodes, edges), **limits)
    assert g._edges is edge_table and (lazy_side == "edges_only" or g._nodes is node_table)
    if not limits and not empty_edges:
        assert f'"{big}" -> "1"' in to_dot(g)


def test_lazy_edges_are_limited_before_they_are_collected(monkeypatch):
    pl = pytest.importorskip("polars")
    nodes = pl.DataFrame({"id": range(100)})
    edges = pl.DataFrame({"s": range(99), "d": range(1, 100)})
    g = graphistry.nodes(nodes, "id").edges(edges.lazy(), "s", "d")
    heights = []
    original = dot_export.ensure_eager_df

    def track_collect(frame):
        result = original(frame)
        if isinstance(frame, pl.LazyFrame):
            heights.append(result.height)
        return result

    monkeypatch.setattr(dot_export, "ensure_eager_df", track_collect)
    assert to_dot(g, max_nodes=100, max_edges=5).count("->") == 5
    assert heights == [5]
