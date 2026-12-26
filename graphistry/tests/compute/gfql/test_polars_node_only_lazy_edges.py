"""A Cypher query with no relationship pattern must not collect a lazy edge frame."""
from typing import List

import pytest

import graphistry
from graphistry.compute.ast import ASTCall, call
from graphistry.tests.gpu_lanes import POLARS_GPU_LANE

pl = pytest.importorskip("polars")

ENGINES = ["polars", pytest.param("polars-gpu", marks=pytest.mark.skipif(
    not POLARS_GPU_LANE, reason="requires TEST_POLARS_GPU=1 and cudf-polars"))]

NODE_ONLY_QUERIES = {
    "filter_order_limit": (
        "MATCH (n) WHERE n.kind = 'post' AND n.score = 1 "
        "RETURN n.id AS id, n.score AS score ORDER BY id LIMIT 3"),
    "distinct": "MATCH (n) RETURN DISTINCT n.kind AS kind ORDER BY kind",
    "point_lookup": "MATCH (n) WHERE n.id = 3 RETURN n.id AS id, n.kind AS kind",
    "skip_limit": "MATCH (n) RETURN n.id AS id ORDER BY id SKIP 2 LIMIT 4",
    "with_filter": (
        "MATCH (n) WITH n.kind AS kind, n.score AS score WHERE score > 1 "
        "RETURN kind, score ORDER BY score, kind LIMIT 5"),
    "grouped_count": (
        "MATCH (n) WHERE n.score >= 2 RETURN n.kind AS kind, count(n) AS c ORDER BY kind"),
}

EDGE_QUERIES = {
    "one_hop": (
        "MATCH (a)-[e {rel: 'F'}]->(b) WHERE a.id IN [0, 1] "
        "RETURN a.id AS s, b.id AS d ORDER BY s, d LIMIT 100"),
    "two_hop_count": "MATCH (a)-[]->(b)-[]->(c) RETURN count(*) AS n",
    "edge_count": "MATCH (a)-[e]->(b) RETURN count(*) AS n",
}


@pytest.fixture
def parquet_graph(tmp_path):
    nodes = pl.DataFrame({
        "id": list(range(10)),
        "kind": ["post", "user"] * 5,
        "score": [1, 2, 3, 1, 2, 3, 1, 2, 3, 1],
    })
    edges = pl.DataFrame({
        "s": [0, 0, 1, 2, 2, 3, 9],
        "d": [1, 2, 2, 3, 3, 3, 0],
        "rel": ["F", "F", "G", "F", "F", "G", "F"],
    })
    nodes_path = tmp_path / "nodes.parquet"
    edges_path = tmp_path / "EDGE_SCAN_MARKER.parquet"
    nodes.write_parquet(nodes_path)
    edges.write_parquet(edges_path)
    return nodes_path, edges_path


def _lazy_graph(paths):
    nodes_path, edges_path = paths
    return graphistry.nodes(pl.scan_parquet(nodes_path), "id").edges(pl.scan_parquet(edges_path), "s", "d")


def _eager_graph(paths):
    nodes_path, edges_path = paths
    return graphistry.nodes(pl.read_parquet(nodes_path), "id").edges(pl.read_parquet(edges_path), "s", "d")


def _records(result) -> List[dict]:
    frame = result._nodes
    if isinstance(frame, pl.LazyFrame):
        frame = frame.collect()
    return frame.to_dicts()


def _spy_edge_scan_collects(monkeypatch) -> List[str]:
    seen: List[str] = []
    original_collect = pl.LazyFrame.collect
    original_collect_all = pl.collect_all

    def note(frame) -> None:
        plan = frame.explain(optimized=False)
        if "EDGE_SCAN_MARKER" in plan:
            seen.append(plan.splitlines()[0])

    def collect(frame, *args, **kwargs):
        note(frame)
        return original_collect(frame, *args, **kwargs)

    def collect_all(frames, *args, **kwargs):
        for frame in frames:
            note(frame)
        return original_collect_all(frames, *args, **kwargs)

    monkeypatch.setattr(pl.LazyFrame, "collect", collect)
    monkeypatch.setattr(pl, "collect_all", collect_all)
    return seen


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("name", sorted(NODE_ONLY_QUERIES))
def test_node_only_query_does_not_collect_lazy_edges(parquet_graph, monkeypatch, engine, name) -> None:
    query = NODE_ONLY_QUERIES[name]
    want = _records(_eager_graph(parquet_graph).gfql(query, engine="polars"))
    assert want, "fixture must give a non-empty answer"
    edge_collects = _spy_edge_scan_collects(monkeypatch)
    got = _records(_lazy_graph(parquet_graph).gfql(query, engine=engine))
    assert got == want
    assert edge_collects == []


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("name", sorted(EDGE_QUERIES))
def test_relationship_query_on_lazy_edges_keeps_its_answer(parquet_graph, engine, name) -> None:
    query = EDGE_QUERIES[name]
    want = _records(_eager_graph(parquet_graph).gfql(query, engine="polars"))
    assert want and want != [{"n": 0}], "fixture must give a non-empty answer"
    assert _records(_lazy_graph(parquet_graph).gfql(query, engine=engine)) == want


@pytest.mark.parametrize("function,params,needs_edges", [
    ("rows", {"table": "nodes"}, False),
    ("rows", {"table": "nodes", "source": "n"}, False),
    ("rows", {"table": "edges"}, True),
    ("rows", {}, True),
    ("rows", {"table": "nodes", "binding_ops": [{"type": "Node"}]}, True),
    ("rows", {"table": "nodes", "alias_endpoints": {}}, True),
    ("select", {"items": []}, False),
    ("with_", {"items": []}, False),
    ("where_rows", {}, False),
    ("order_by", {"keys": []}, False),
    ("limit", {"value": 1}, False),
    ("skip", {"value": 1}, False),
    ("distinct", {}, False),
    ("group_by", {"keys": [], "aggregations": []}, False),
    ("get_degrees", {}, True),
    ("semi_apply_mark", {}, True),
    ("count_table", {}, True),
    ("compute_cugraph", {"alg": "pagerank"}, True),
])
def test_call_needs_edges_defaults_to_true_outside_row_table_calls(function, params, needs_edges) -> None:
    from graphistry.compute.gfql.lazy.engine.polars.chain import _call_needs_edges

    assert _call_needs_edges(ASTCall(function, params)) is needs_edges


@pytest.mark.parametrize("engine", ENGINES)
def test_node_only_query_without_bound_nodes_still_reads_lazy_edges(parquet_graph, engine) -> None:
    _, edges_path = parquet_graph
    query = "MATCH (n) RETURN n.id AS id ORDER BY id"
    want = _records(graphistry.edges(pl.read_parquet(edges_path), "s", "d").gfql(query, engine="polars"))
    assert [row["id"] for row in want] == [0, 1, 2, 3, 9]
    got = _records(graphistry.edges(pl.scan_parquet(edges_path), "s", "d").gfql(query, engine=engine))
    assert got == want


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("name", sorted(set(NODE_ONLY_QUERIES) - {"grouped_count"}))
def test_node_only_result_edges_are_eager_and_empty(parquet_graph, name, engine) -> None:
    edges = _lazy_graph(parquet_graph).gfql(NODE_ONLY_QUERIES[name], engine=engine)._edges
    assert isinstance(edges, pl.DataFrame)
    assert edges.height == 0


ROW_TABLE_SHAPES = {
    "count_star": "MATCH (n) RETURN count(*) AS c",
    "search_any": [call("rows", {"table": "nodes"}),
                   call("search_any", {"alias": "n", "term": "post", "out_col": "hit"})],
}
GRAPHS = ["parquet_graph", "endpoints_only_graph"]


@pytest.fixture
def endpoints_only_graph(parquet_graph):
    nodes_path, edges_path = parquet_graph
    pl.read_parquet(edges_path).select(["s", "d"]).write_parquet(edges_path)
    return nodes_path, edges_path


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("name", sorted(ROW_TABLE_SHAPES))
@pytest.mark.parametrize("graph", GRAPHS)
def test_row_table_shapes_skip_lazy_edges(request, monkeypatch, graph, name, engine) -> None:
    paths = request.getfixturevalue(graph)
    query = ROW_TABLE_SHAPES[name]
    want = _records(_eager_graph(paths).gfql(query, engine="polars"))
    assert want
    edge_collects = _spy_edge_scan_collects(monkeypatch)
    result = _lazy_graph(paths).gfql(query, engine=engine)
    assert _records(result) == want
    assert edge_collects == []
    assert isinstance(result._edges, pl.DataFrame) and result._edges.height == 0


@pytest.mark.parametrize("graph", GRAPHS)
def test_edge_dependent_call_still_collects_lazy_edges(request, monkeypatch, graph) -> None:
    paths = request.getfixturevalue(graph)
    edge_collects = _spy_edge_scan_collects(monkeypatch)
    _lazy_graph(paths).gfql([call("count_table", {"table": "edges"})], engine="polars")
    assert edge_collects


@pytest.mark.parametrize("graph", GRAPHS)
def test_degree_call_keeps_lazy_edges_lazy(request, monkeypatch, graph) -> None:
    paths = request.getfixturevalue(graph)
    edge_collects = _spy_edge_scan_collects(monkeypatch)
    out = _lazy_graph(paths).gfql([call("get_degrees", {})], engine="polars")
    assert isinstance(out._nodes, pl.LazyFrame)
    assert edge_collects == []


@pytest.mark.parametrize("function,params,needs_edges", [
    ("count_table", {"table": "nodes"}, False),
    ("count_table", {"table": "edges"}, True),
    ("search_any", {}, False),
    ("filter_nodes_by_dict", {}, True),
    ("get_degrees", {}, True),
    ("hop", {}, True),
])
def test_count_and_search_call_truth_table(function, params, needs_edges) -> None:
    from graphistry.compute.gfql.lazy.engine.polars.chain import _call_needs_edges

    assert _call_needs_edges(ASTCall(function, params)) is needs_edges


@pytest.mark.parametrize("query,expected", [
    ("MATCH (n) RETURN count(*) AS c", [{"c": 5}]),
    ("MATCH (n) WHERE n.score > 0.0 RETURN count(*) AS c", [{"c": 2}]),
    ("MATCH (n) RETURN count(n.score) AS c", [{"c": 3}]),
])
def test_node_only_count_null_nan_parity_skips_lazy_edges(tmp_path, monkeypatch, query, expected) -> None:
    nodes_path = tmp_path / "nodes_nan.parquet"
    edges_path = tmp_path / "EDGE_SCAN_MARKER.parquet"
    pl.DataFrame({
        "id": [0, 1, 2, 3, 4],
        "score": [1.5, float("nan"), None, -2.0, 3.0],
    }).write_parquet(nodes_path)
    pl.DataFrame({"s": [0, 1], "d": [1, 2]}).write_parquet(edges_path)
    paths = (nodes_path, edges_path)
    want = _records(_eager_graph(paths).gfql(query, engine="polars"))
    assert want == expected
    edge_collects = _spy_edge_scan_collects(monkeypatch)
    result = _lazy_graph(paths).gfql(query, engine="polars")
    assert _records(result) == want
    assert edge_collects == []
    assert isinstance(result._edges, pl.DataFrame) and result._edges.height == 0
