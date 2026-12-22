from __future__ import annotations

from typing import Any, Dict, List, Tuple

import pandas as pd
import pytest

import graphistry
from graphistry.Engine import is_polars_df
from graphistry.compute.exceptions import ErrorCode, GFQLValidationError
from graphistry.compute.gfql.cypher.call_procedures import CompiledCypherProcedureCall
from graphistry.compute.gfql.cypher.procedures import networkx as nx_procedures
from graphistry.compute.gfql.cypher.procedures.networkx import (
    execute_networkx_graph_call,
    networkx_edge_rows,
    networkx_node_rows,
)


def _make_graph(engine: str, edges: List[Tuple[str, str]], nodes: List[str]) -> Any:
    if engine == "pandas":
        edges_df = pd.DataFrame(edges, columns=["src", "dst"])
        nodes_df = pd.DataFrame({"id": nodes})
    elif engine == "polars":
        pl = pytest.importorskip("polars")
        edges_df = pl.DataFrame({"src": [s for s, _ in edges], "dst": [d for _, d in edges]})
        nodes_df = pl.DataFrame({"id": nodes})
    else:
        raise ValueError(f"Unsupported engine: {engine}")
    return graphistry.edges(edges_df, "src", "dst").nodes(nodes_df, "id")


def _rows_to_score_map(result: Any, value_col: str = "pagerank") -> Dict[str, float]:
    nodes_df = result._nodes
    if is_polars_df(nodes_df):
        return {str(row["nodeId"]): float(row[value_col]) for row in nodes_df.iter_rows(named=True)}
    return {str(row["nodeId"]): float(row[value_col]) for _, row in nodes_df.iterrows()}


def _expected_pagerank(
    edges: List[Tuple[str, str]],
    nodes: List[str],
    *,
    directed: bool,
    alpha: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> Dict[str, float]:
    nx = pytest.importorskip("networkx")
    g_nx = nx.DiGraph() if directed else nx.Graph()
    g_nx.add_nodes_from(nodes)
    g_nx.add_edges_from(edges)
    node_list = list(g_nx.nodes())
    n = len(node_list)
    scores = {node: 1.0 / n for node in node_list}
    if directed:
        out_deg = {node: g_nx.out_degree(node) for node in node_list}
        preds = {node: list(g_nx.predecessors(node)) for node in node_list}
    else:
        out_deg = {node: len(g_nx.adj[node]) for node in node_list}
        preds = {node: list(g_nx.neighbors(node)) for node in node_list}
    for _ in range(max_iter):
        dangling = alpha * sum(scores[node] for node in node_list if out_deg[node] == 0) / n
        next_scores = {
            node: (1.0 - alpha) / n + dangling + alpha * sum(scores[p] / out_deg[p] for p in preds[node] if out_deg[p] > 0)
            for node in node_list
        }
        if sum(abs(next_scores[node] - scores[node]) for node in node_list) <= tol * n:
            return next_scores
        scores = next_scores
    return scores


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize(
    ("edges", "nodes", "top_directed", "top_undirected"),
    [
        ([("a", "b"), ("b", "c")], ["a", "b", "c"], "c", "b"),
        ([("c", "b"), ("b", "a")], ["a", "b", "c"], "a", "b"),
        ([("a", "b"), ("b", "c")], ["a", "b", "c", "d"], "c", "b"),
    ],
    ids=["forward", "reversed", "with_isolate"],
)
def test_nx_pagerank_directed_default_true_and_false_match_expected(
    engine: str,
    edges: List[Tuple[str, str]],
    nodes: List[str],
    top_directed: str,
    top_undirected: str,
) -> None:
    pytest.importorskip("networkx")
    g = _make_graph(engine, edges, nodes)

    res_default = g.gfql("CALL graphistry.nx.pagerank() YIELD nodeId, pagerank RETURN nodeId, pagerank")
    res_true = g.gfql("CALL graphistry.nx.pagerank({directed: true}) YIELD nodeId, pagerank RETURN nodeId, pagerank")
    res_param_true = g.gfql(
        "CALL graphistry.nx.pagerank({directed: $d}) YIELD nodeId, pagerank RETURN nodeId, pagerank",
        params={"d": True},
    )
    res_control = g.gfql(
        "CALL graphistry.nx.pagerank({alpha: 0.85}) YIELD nodeId, pagerank RETURN nodeId, pagerank"
    )
    res_false = g.gfql("CALL graphistry.nx.pagerank({directed: false}) YIELD nodeId, pagerank RETURN nodeId, pagerank")
    res_param_false = g.gfql(
        "CALL graphistry.nx.pagerank({directed: $d}) YIELD nodeId, pagerank RETURN nodeId, pagerank",
        params={"d": False},
    )

    expected_dir = _expected_pagerank(edges, nodes, directed=True)
    expected_undir = _expected_pagerank(edges, nodes, directed=False)

    for res in (res_default, res_true, res_param_true, res_control):
        scores = _rows_to_score_map(res)
        assert set(scores.keys()) == set(nodes)
        for node in nodes:
            assert scores[node] == pytest.approx(expected_dir[node], abs=1e-4)
        assert max(scores, key=lambda n: scores[n]) == top_directed

    for res in (res_false, res_param_false):
        scores = _rows_to_score_map(res)
        assert set(scores.keys()) == set(nodes)
        for node in nodes:
            assert scores[node] == pytest.approx(expected_undir[node], abs=1e-4)
        assert max(scores, key=lambda n: scores[n]) == top_undirected


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize(
    "query",
    [
        "CALL graphistry.nx.pagerank({directed: null}) YIELD nodeId, pagerank RETURN nodeId, pagerank",
        "CALL graphistry.nx.pagerank({directed: 0}) YIELD nodeId, pagerank RETURN nodeId, pagerank",
        "CALL graphistry.nx.pagerank({directed: 1}) YIELD nodeId, pagerank RETURN nodeId, pagerank",
        "CALL graphistry.nx.pagerank({directed: 'false'}) YIELD nodeId, pagerank RETURN nodeId, pagerank",
        "CALL graphistry.nx.pagerank.write({directed: null})",
        "CALL graphistry.nx.betweenness_centrality({directed: null}) YIELD nodeId, betweenness_centrality RETURN nodeId, betweenness_centrality",
        "CALL graphistry.nx.edge_betweenness_centrality({directed: null}) YIELD source, destination, edge_betweenness_centrality RETURN source, destination, edge_betweenness_centrality",
        "CALL graphistry.nx.k_core.write({directed: null})",
    ],
)
def test_nx_call_rejects_literal_null_and_non_bool_directed_before_execution(
    engine: str,
    query: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    g = _make_graph(engine, [("a", "b"), ("b", "c")], ["a", "b", "c"])

    def _fail_if_called(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("NetworkX graph conversion or algorithm must not be invoked on invalid options")

    monkeypatch.setattr(nx_procedures, "_networkx_graph", _fail_if_called)
    monkeypatch.setattr(nx_procedures, "_networkx_algorithm_result", _fail_if_called)

    with pytest.raises(GFQLValidationError) as exc_info:
        g.gfql(query)

    assert exc_info.value.code == ErrorCode.E108
    assert exc_info.value.context["field"] == "call.args.directed"


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("bad_directed", [None, 0, 1, "true", "false", [], {}])
def test_nx_call_rejects_param_null_and_non_bool_directed_before_execution(
    engine: str,
    bad_directed: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    g = _make_graph(engine, [("a", "b"), ("b", "c")], ["a", "b", "c"])

    def _fail_if_called(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("NetworkX graph conversion or algorithm must not be invoked on invalid options")

    monkeypatch.setattr(nx_procedures, "_networkx_graph", _fail_if_called)
    monkeypatch.setattr(nx_procedures, "_networkx_algorithm_result", _fail_if_called)

    with pytest.raises(GFQLValidationError) as exc_info:
        g.gfql(
            "CALL graphistry.nx.pagerank({directed: $d}) YIELD nodeId, pagerank RETURN nodeId, pagerank",
            params={"d": bad_directed},
        )

    assert exc_info.value.code == ErrorCode.E108
    assert exc_info.value.context["field"] == "call.args.directed"
    assert exc_info.value.context.get("value") == bad_directed


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize(
    ("query", "params", "expected_val"),
    [
        ("CALL graphistry.nx.pagerank({out_col: null}) YIELD nodeId, pagerank RETURN nodeId, pagerank", None, None),
        ("CALL graphistry.nx.pagerank({out_col: $col}) YIELD nodeId, pagerank RETURN nodeId, pagerank", {"col": None}, None),
        ("CALL graphistry.nx.pagerank({out_col: 123}) YIELD nodeId, pagerank RETURN nodeId, pagerank", None, 123),
        ("CALL graphistry.nx.pagerank({out_col: false}) YIELD nodeId, pagerank RETURN nodeId, pagerank", None, False),
    ],
)
def test_nx_call_rejects_null_and_non_str_out_col_before_execution(
    engine: str,
    query: str,
    params: Any,
    expected_val: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    g = _make_graph(engine, [("a", "b"), ("b", "c")], ["a", "b", "c"])

    def _fail_if_called(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("NetworkX graph conversion or algorithm must not be invoked on invalid options")

    monkeypatch.setattr(nx_procedures, "_networkx_graph", _fail_if_called)
    monkeypatch.setattr(nx_procedures, "_networkx_algorithm_result", _fail_if_called)

    with pytest.raises(GFQLValidationError) as exc_info:
        g.gfql(query, params=params)

    assert exc_info.value.code == ErrorCode.E108
    assert exc_info.value.context["field"] == "call.args.out_col"
    assert exc_info.value.context.get("value") == expected_val


def test_nx_runtime_boundary_rejects_none_directed(monkeypatch: pytest.MonkeyPatch) -> None:
    g = _make_graph("pandas", [("a", "b"), ("b", "c")], ["a", "b", "c"])

    def _fail_if_called(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("_networkx_graph must not be invoked when directed is None")

    monkeypatch.setattr(nx_procedures, "_networkx_graph", _fail_if_called)

    node_call = CompiledCypherProcedureCall(
        procedure="graphistry.nx.pagerank",
        backend="networkx",
        algorithm="pagerank",
        call_params={"directed": None},
        row_kind="node",
    )
    edge_call = CompiledCypherProcedureCall(
        procedure="graphistry.nx.edge_betweenness_centrality",
        backend="networkx",
        algorithm="edge_betweenness_centrality",
        call_params={"directed": None},
        row_kind="edge",
    )
    graph_call = CompiledCypherProcedureCall(
        procedure="graphistry.nx.k_core.write",
        backend="networkx",
        algorithm="k_core",
        call_params={"directed": None},
        result_kind="graph",
        row_kind="graph_only",
    )

    for fn, call in (
        (networkx_node_rows, node_call),
        (networkx_edge_rows, edge_call),
        (execute_networkx_graph_call, graph_call),
    ):
        with pytest.raises(GFQLValidationError) as exc_info:
            fn(g, call)
        assert exc_info.value.code == ErrorCode.E108
        assert exc_info.value.context["field"] == "call.args.directed"
        assert exc_info.value.context.get("value") is None
