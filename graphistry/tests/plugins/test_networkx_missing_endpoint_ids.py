"""NetworkX edge write-back rejects edges with a missing source or destination ID before scoring."""
from typing import Any, List

import pandas as pd
import pytest

import graphistry
from graphistry.compute.exceptions import GFQLValidationError

nx = pytest.importorskip("networkx")

CALL = "CALL graphistry.nx.edge_betweenness_centrality.write({out_col: 'score'})"


def _frames(engine: str, ids: List[Any], src: List[Any], dst: List[Any], integer: bool):
    if engine == "pandas":
        nodes = pd.DataFrame({"id": ids})
        edges = pd.DataFrame({"src": src, "dst": dst, "w": range(len(src))})
        if integer:
            nodes = nodes.astype({"id": "Int64"})
            edges = edges.astype({"src": "Int64", "dst": "Int64"})
        return nodes, edges
    pl = pytest.importorskip("polars")
    key = pl.Int64 if integer else pl.Utf8
    nodes = pl.DataFrame({"id": ids}, schema={"id": key})
    edges = pl.DataFrame({"src": src, "dst": dst, "w": list(range(len(src)))}, schema={"src": key, "dst": key, "w": pl.Int64})
    if engine == "polars-lazy":
        return nodes.lazy(), edges.lazy()
    return nodes, edges


def _graph(engine: str, integer: bool, src: List[Any], dst: List[Any]):
    nodes, edges = _frames(engine, [1, 2, 3] if integer else ["a", "b", "c"], src, dst, integer)
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


def _endpoints(integer: bool, missing: str):
    a, b, c = (1, 2, 3) if integer else ("a", "b", "c")
    if missing == "source":
        return [a, None, b], [b, c, c]
    return [a, b, b], [b, None, c]


def _write(g, path: str, engine: str):
    if path == "direct":
        return g.compute_networkx("edge_betweenness_centrality", out_col="score")
    return g.gfql(CALL, engine="polars" if engine.startswith("polars") else "pandas")


@pytest.fixture
def scoring_calls(monkeypatch):
    calls: List[Any] = []
    real = nx.edge_betweenness_centrality

    def spy(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(nx, "edge_betweenness_centrality", spy)
    return calls


ENGINES = ["pandas", "polars", "polars-lazy"]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("path", ["direct", "call"])
@pytest.mark.parametrize("integer", [False, True], ids=["string", "nullable-int"])
@pytest.mark.parametrize("missing", ["source", "destination"])
def test_missing_endpoint_id_is_rejected_before_scoring(engine, path, integer, missing, scoring_calls):
    g = _graph(engine, integer, *_endpoints(integer, missing))
    expected = (ValueError, GFQLValidationError)
    with pytest.raises(expected, match=r"cannot score 1 edge\(s\) with a missing source or destination ID"):
        _write(g, path, engine)
    assert scoring_calls == []


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("path", ["direct", "call"])
@pytest.mark.parametrize("integer", [False, True], ids=["string", "int"])
def test_valid_edges_keep_their_rows_and_exact_scores(engine, path, integer, scoring_calls):
    a, b, c = (1, 2, 3) if integer else ("a", "b", "c")
    g = _graph(engine, integer, [a, a, b], [b, c, c])
    edges = _write(g, path, engine)._edges
    edges = edges.to_pandas() if hasattr(edges, "to_pandas") else edges
    assert [(s, d, w) for s, d, w in zip(edges["src"], edges["dst"], edges["w"])] == [(a, b, 0), (a, c, 1), (b, c, 2)]
    # a->b, a->c and b->c each lie on one of the 6 ordered pairs' shortest paths
    assert list(edges["score"]) == pytest.approx([1 / 6, 1 / 6, 1 / 6])
    assert len(scoring_calls) == 1


def test_rows_only_call_is_not_checked():
    # Only write-back is checked. The rows-only CALL keeps its behavior: rows on pandas 3,
    # NetworkX's own "None cannot be a node" on pandas 2.
    g = _graph("pandas", False, *_endpoints(False, "source"))
    try:
        rows = g.gfql("CALL graphistry.nx.edge_betweenness_centrality()", engine="pandas")._nodes
    except Exception as exc:  # noqa: BLE001 -- pandas 2 path, see above
        assert "missing source or destination ID" not in str(exc)
    else:
        assert len(rows) == 3


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("integer", [False, True], ids=["string", "nullable-int"])
def test_supplied_graph_does_not_skip_the_check(engine, integer, scoring_calls):
    a, b, c = (1, 2, 3) if integer else ("a", "b", "c")
    g = _graph(engine, integer, [a, b], [b, None])
    with pytest.raises(ValueError, match=r"cannot score 1 edge\(s\) with a missing source or destination ID"):
        g.compute_networkx("edge_betweenness_centrality", G=nx.DiGraph([(a, b), (b, c)]), out_col="score")
    assert scoring_calls == []


@pytest.mark.parametrize("engine", ENGINES)
def test_supplied_graph_scores_valid_edges(engine, scoring_calls):
    g = _graph(engine, True, [1, 2], [2, 3])
    edges = g.compute_networkx("edge_betweenness_centrality", G=nx.DiGraph([(1, 2), (2, 3)]), out_col="score")._edges
    edges = edges.to_pandas() if hasattr(edges, "to_pandas") else edges
    assert [(s, d, w) for s, d, w in zip(edges["src"], edges["dst"], edges["w"])] == [(1, 2, 0), (2, 3, 1)]
    # each edge lies on 2 of the 6 ordered pairs' shortest paths in 1 -> 2 -> 3
    assert list(edges["score"]) == pytest.approx([1 / 3, 1 / 3])
    assert len(scoring_calls) == 1


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("path", ["direct", "call"])
def test_an_edge_missing_both_endpoints_counts_once(engine, path):
    g = _graph(engine, False, ["a", None, None], ["b", None, "c"])
    with pytest.raises((ValueError, GFQLValidationError), match=r"cannot score 2 edge\(s\)"):
        _write(g, path, engine)


def test_node_algorithms_are_not_checked():
    g = _graph("pandas", False, *_endpoints(False, "source"))
    try:
        g.compute_networkx("pagerank", out_col="pr")
    except Exception as exc:  # noqa: BLE001 -- pandas 2 rejects a None node on its own
        assert "missing source or destination ID" not in str(exc)


@pytest.mark.parametrize(
    "src, dst, dtype, expected",
    [
        ([0, 1, 2], [1, 2, 0], "int64", 0),
        ([0.0, None, None], [1.0, None, 2.0], "float64", 2),
        (["a", None, "c"], ["b", "c", None], "object", 2),
        ([0, None, None], [1, None, 2], "Int64", 2),
    ],
)
@pytest.mark.parametrize("engine", ENGINES)
def test_missing_endpoint_count_counts_rows_not_cells(src, dst, dtype, expected, engine):
    from graphistry.plugins.networkx.compute import missing_endpoint_count

    edges = pd.DataFrame({"src": src, "dst": dst}).astype(dtype)
    if engine != "pandas":
        pl = pytest.importorskip("polars")
        edges = pl.from_pandas(edges, nan_to_null=True)
        edges = edges.lazy() if engine == "polars-lazy" else edges
    assert missing_endpoint_count(edges, ("src", "dst")) == expected

