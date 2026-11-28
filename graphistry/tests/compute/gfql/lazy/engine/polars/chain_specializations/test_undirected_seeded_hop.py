"""Single-pass Polars execution for a filtered one-hop undirected Cypher pattern."""
import pandas as pd
import pytest
import importlib.util

import graphistry
import graphistry.compute.gfql.lazy.engine.polars.chain_specializations.hotpaths as hot

pl = pytest.importorskip("polars")

QUERY = "GRAPH { MATCH (n)-[e]-(m) WHERE n.degree >= 2 }"


def _graph(engine):
    nodes = pd.DataFrame({"id": [0, 1, 2, 3, 4, 5, 8], "degree": [3, 2, 1, 0, 9, 2, 0]})
    edges = pd.DataFrame({
        "s": [0, 1, 1, 2, 4, 4, 0, None, 5, 5, 0, 1],
        "d": [1, 2, 3, 3, 4, 0, 10, 0, 2, 3, 1, 0],
        "payload": list(range(12)),
    })
    if engine == "polars":
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    elif engine == "cudf":
        cudf = pytest.importorskip("cudf")
        try:
            nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)
        except Exception as error:
            pytest.skip(f"cuDF GPU unavailable: {error}")
    elif engine == "polars-gpu":
        pytest.importorskip("cudf")
        if importlib.util.find_spec("cudf_polars") is None:
            pytest.skip("cudf-polars is unavailable")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _rows(graph):
    nodes = graph._nodes.to_pandas() if hasattr(graph._nodes, "to_pandas") else graph._nodes.copy()
    edges = graph._edges.to_pandas() if hasattr(graph._edges, "to_pandas") else graph._edges.copy()
    return (
        sorted((int(r.id), bool(r.n), bool(r.m)) for r in nodes.itertuples()),
        sorted((int(r.payload), bool(r.e)) for r in edges.itertuples()),
    )


@pytest.mark.parametrize("engine", ["pandas", "polars", "cudf", "polars-gpu"])
def test_filtered_undirected_hop_matches_reference_with_null_parallel_loop_and_dangling_edges(engine):
    reference = _graph("pandas").gfql(QUERY, engine="pandas")
    actual = _graph(engine).gfql(QUERY, engine=engine)
    assert _rows(actual) == _rows(reference)
    assert _rows(actual) == (
        [(0, True, True), (1, True, True), (2, False, True), (3, False, True), (4, True, True), (5, True, False)],
        [(0, True), (1, True), (2, True), (4, True), (5, True), (8, True), (9, True), (10, True), (11, True)],
    )


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_empty_seed_set_matches_reference(engine):
    query = "GRAPH { MATCH (n)-[e]-(m) WHERE n.degree >= 1000 }"
    reference = _graph("pandas").gfql(query, engine="pandas")
    actual = _graph(engine).gfql(query, engine=engine)
    assert _rows(actual) == _rows(reference) == ([], [])


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("predicate", ["e.payload > 2", "m.degree < 5"])
def test_edge_and_destination_filter_shapes_decline_and_match_reference(engine, predicate):
    query = f"GRAPH {{ MATCH (n)-[e]-(m) WHERE n.degree >= 2 AND {predicate} }}"
    reference = _graph("pandas").gfql(query, engine="pandas")
    actual = _graph(engine).gfql(query, engine=engine)
    assert _rows(actual) == _rows(reference)


@pytest.mark.route_engaged("polars-undirected-seeded")
def test_gfql_explain_and_plain_route_engage_for_single_pass(monkeypatch):
    graph = _graph("polars")
    report = graph.gfql_explain(QUERY, engine="polars", index_policy="off")
    assert report["engine"] == "polars" and report["error"] is None
    assert any(
        step.get("seam") == "polars_undirected_seeded_hop" and step.get("served") is True
        for step in report["steps"]
    )

    called = []
    original = hot._undirected_seeded_single_hop_polars

    def record(*args, **kwargs):
        called.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(hot, "_undirected_seeded_single_hop_polars", record)
    graph.gfql(QUERY, engine="polars", index_policy="off")
    assert called
