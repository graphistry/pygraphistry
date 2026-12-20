"""Execution boundaries for logical plans and observed index decisions."""
from unittest.mock import patch

import pandas as pd
import pytest

import graphistry
from graphistry import e_forward, n
from graphistry.compute.gfql.index import index_trace

QUERY = "MATCH (a {id: 0})-[e]->(b) RETURN b"


@pytest.fixture(params=["pandas", "polars", "cudf", "polars-gpu"])
def graph(request):
    engine = request.param
    if engine == "polars-gpu":
        pytest.importorskip("cudf_polars")
    lib = pytest.importorskip(engine.split("-")[0])
    nodes = lib.DataFrame({"id": list(range(128))})
    edges = lib.DataFrame({"s": list(range(127)), "d": list(range(1, 128))})
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d"), engine


@pytest.mark.parametrize("query", [QUERY, [n({"id": 0}), e_forward(), n()]])
def test_explain_never_dispatches_even_with_force(graph, query):
    g, engine = graph
    with patch.object(g, "gfql", side_effect=AssertionError("unexpected execution")) as run:
        plan = g.gfql_explain(query, engine=engine, index_policy="force")
        run.assert_not_called()
    assert plan["executed"] is False
    assert plan["operations"][0][:3] == ["node", "forward", "node"]
    assert "used_index" not in plan
    assert g.show_indexes().empty


def test_profile_runs_once_and_returns_that_result(graph):
    g, engine = graph
    g = g.gfql_index_all(engine=engine)
    with patch.object(g, "gfql", wraps=g.gfql) as run, index_trace() as outer:
        result, report = g.gfql_profile(QUERY, engine=engine, index_policy="force")
        run.assert_called_once_with(QUERY, engine=engine, index_policy="force")
        assert outer == []
    ids = result._nodes["b.id"]
    assert (ids.to_arrow().to_pylist() if engine == "cudf" else list(ids)) == [1]
    assert report["error"] is None
    scan = g.gfql_explain(QUERY, analyze=True, engine=engine, index_policy="off")
    assert not scan["used_index"] and scan["error"] is None


def test_execution_is_explicit_and_errors_are_distinct():
    g = graphistry.edges(pd.DataFrame({"s": [0], "d": [1]}), "s", "d")
    with patch.object(g, "gfql", side_effect=RuntimeError("failed")) as run:
        with pytest.raises(TypeError):
            g.gfql_explain(QUERY, analyze="false")
        run.assert_not_called()
        with pytest.raises(RuntimeError, match="failed"):
            g.gfql_profile(QUERY)
        assert run.call_count == 1
        assert g.gfql_explain(QUERY, analyze=True)["error"] == "RuntimeError: failed"
        assert run.call_count == 2


@pytest.mark.route_engaged("index-hop", "indexed-kernel")
def test_profile_reports_actual_index_use(graph):
    g, engine = graph
    indexed = g.gfql_index_all(engine=engine)
    _, report = indexed.gfql_profile(QUERY, engine=engine, index_policy="force")
    assert report["used_index"] and report["decision_code"] == "index_selected"
    assert any(step.get("op") != "fast_path" and step.get("path") == "index" for step in report["steps"])


def test_profile_distinguishes_shortcuts_from_index_access(graph):
    g, engine = graph
    query = "MATCH (a)-[e]->(b) RETURN b.id AS target"
    with patch.object(g, "gfql", wraps=g.gfql) as run:
        result, report = g.gfql_profile(query, engine=engine)
        run.assert_called_once()
    ids = result._nodes["target"]
    assert sorted(ids.to_arrow().to_pylist() if engine == "cudf" else list(ids)) == list(range(1, 128))
    assert not report["used_index"]
    shortcuts = [s for s in report["steps"] if s.get("op") == "fast_path"]
    assert all("path" not in s and "decision_code" not in s for s in shortcuts)

    legacy = g.gfql_explain(query, analyze=True, engine=engine)
    legacy_shortcuts = [s for s in legacy["steps"] if s.get("op") == "fast_path"]
    assert [(s["seam"], s["served"]) for s in shortcuts] == [
        (s["seam"], s["served"]) for s in legacy_shortcuts
    ]
    assert all(s["path"] == ("index" if s["served"] else "scan") for s in legacy_shortcuts)


@pytest.mark.route_engaged("bindings-skip-traversal")
def test_profile_records_served_bindings_shortcut(graph):
    g, engine = graph
    _, report = g.gfql_profile("MATCH (a)-[e]->(b) RETURN b.id AS target", engine=engine)
    assert any(
        s.get("seam") == "rows_bindings_skip_traversal" and s["served"]
        for s in report["steps"] if s.get("op") == "fast_path"
    )


def test_explain_index_statements_and_bindings_do_not_execute():
    g = graphistry.edges(pd.DataFrame({"s": [0], "d": [1]}), "s", "d")
    with patch.object(g, "gfql", side_effect=AssertionError("unexpected execution")) as run:
        ddl = "CREATE GFQL INDEX FOR edge_out_adj"
        assert g.gfql_explain(ddl)["operations"] == [["CreateIndex"]]
        assert g.gfql_explain("SHOW GFQL INDEXES")["operations"] == [["ShowIndexes"]]
        assert g.gfql_explain({"type": "ShowIndexes"})["operations"] == [["ShowIndexes"]]
        combined = g.gfql_explain(ddl + "; " + QUERY)["operations"]
        assert combined[0] == ["CreateIndex"]
        assert combined[1][:3] == ["node", "forward", "node"]
        dag = g.gfql_explain({"next": [n(), e_forward(), n()]})
        assert dag["operations"] == [["let next", "node", "forward", "node"]]
        named = g.gfql_explain("GRAPH g1 = GRAPH { MATCH (a)-[r]->(b) } USE g1 MATCH (x) RETURN x")
        assert named["operations"][0] == ["graph g1", "node", "forward", "node"]
        assert named["operations"][1][0] == "node"
        run.assert_not_called()
    assert g.show_indexes().empty


def test_explain_does_not_collect_lazy_inputs():
    pl = pytest.importorskip("polars")
    g = graphistry.edges(pl.DataFrame({"s": [0], "d": [1]}).lazy(), "s", "d")
    with patch.object(pl.LazyFrame, "collect", side_effect=AssertionError("unexpected collect")) as collect:
        plan = g.gfql_explain(QUERY, index_policy="auto")
        collect.assert_not_called()
    assert plan["engine"] == "polars"
    assert plan["operations"][0][:3] == ["node", "forward", "node"]


def test_partial_profile_preserves_failure_and_last_observed_decision():
    import json
    from graphistry.compute.gfql.index.api import _get_trace_steps

    g = graphistry.edges(pd.DataFrame({"s": [0], "d": [1]}), "s", "d")
    failure = MemoryError("sensitive query text")

    def fail(*args, **kwargs):
        _get_trace_steps().append({"op": "fast_path", "served": True, "path": "index", "type_value": "private"})
        raise failure

    with index_trace() as outer, patch.object(g, "gfql", side_effect=fail) as run:
        with pytest.raises(MemoryError) as caught:
            g.gfql_profile(QUERY, engine="pandas")
        assert caught.value is failure
        run.assert_called_once()
        assert _get_trace_steps() is outer and outer == []
    assert json.loads(json.dumps(failure.gfql_partial_profile)) == {
        "engine": "pandas", "index_policy": "use", "error_type": "MemoryError",
        "steps": [{"op": "fast_path", "decision_code": None}],
    }


def test_partial_profile_never_masks_read_only_error():
    class ReadOnlyError(Exception):
        def __setattr__(self, name, value):
            if name == "gfql_partial_profile":
                raise AttributeError(name)
            super().__setattr__(name, value)

    g = graphistry.edges(pd.DataFrame({"s": [0], "d": [1]}), "s", "d")
    failure = ReadOnlyError()
    with patch.object(g, "gfql", side_effect=failure), pytest.raises(ReadOnlyError) as caught:
        g.gfql_profile(QUERY)
    assert caught.value is failure
