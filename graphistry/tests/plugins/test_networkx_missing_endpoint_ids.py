"""NetworkX edge write-back rejects edges with a missing source or destination ID before scoring."""
from typing import Any, List

import numpy as np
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


@pytest.fixture
def endpoint_checks(monkeypatch):
    from graphistry.compute.gfql.cypher.procedures import networkx as call_module
    from graphistry.plugins.networkx import compute as direct_module

    calls: List[str] = []
    real = direct_module.missing_endpoint_count

    def spy(edges, edge_columns):
        calls.append(type(edges).__name__)
        return real(edges, edge_columns)

    monkeypatch.setattr(direct_module, "missing_endpoint_count", spy)
    monkeypatch.setattr(call_module, "missing_endpoint_count", spy)
    return calls


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    "run, checks",
    [
        (lambda g, engine: g.compute_networkx("pagerank", out_col="pr"), 0),
        (lambda g, engine: g.gfql("CALL graphistry.nx.pagerank.write({out_col: 'pr'})", engine=_gfql_engine(engine)), 0),
        (lambda g, engine: g.gfql("CALL graphistry.nx.edge_betweenness_centrality()", engine=_gfql_engine(engine)), 0),
        (lambda g, engine: _write(g, "direct", engine), 1),
        (lambda g, engine: _write(g, "call", engine), 1),
    ],
    ids=["node-direct", "node-call-write", "rows-only-call", "edge-direct", "edge-call-write"],
)
def test_only_edge_write_back_checks_endpoints_once(engine, run, checks, endpoint_checks):
    run(_graph(engine, True, [1, 2], [2, 3]), engine)
    assert len(endpoint_checks) == checks
    # the check sees the materialized frame, never a lazy one
    assert "LazyFrame" not in endpoint_checks


def _gfql_engine(engine: str) -> str:
    return "polars" if engine.startswith("polars") else "pandas"


def _nan_edges(kind: str, missing: str):
    src, dst = [1.0, 2.0], [2.0, 3.0]
    (src if missing == "source" else dst)[1] = float("nan")
    if kind == "pandas-float64":
        return pd.DataFrame({"id": [1.0, 2.0, 3.0]}), pd.DataFrame({"src": src, "dst": dst})
    if kind == "pandas-Float64":
        # a nullable Float64 column can hold NaN as a value, apart from <NA>
        def floating(values):
            return pd.arrays.FloatingArray(np.array(values), np.zeros(len(values), dtype=bool))

        frame = pd.DataFrame({"src": floating(src), "dst": floating(dst)})
        assert frame.isna().sum().sum() == 0
        return pd.DataFrame({"id": floating([1.0, 2.0, 3.0])}), frame
    pl = pytest.importorskip("polars")
    nodes, edges = pl.DataFrame({"id": [1.0, 2.0, 3.0]}), pl.DataFrame({"src": src, "dst": dst})
    assert edges.null_count().row(0) == (0, 0)
    return (nodes.lazy(), edges.lazy()) if kind == "polars-lazy-Float64" else (nodes, edges)


@pytest.mark.parametrize("kind", ["pandas-float64", "pandas-Float64", "polars-Float64", "polars-lazy-Float64"])
@pytest.mark.parametrize("missing", ["source", "destination"])
@pytest.mark.parametrize("path", ["direct", "call"])
def test_nan_endpoint_is_rejected_before_scoring(kind, missing, path, scoring_calls):
    nodes, edges = _nan_edges(kind, missing)
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    with pytest.raises((ValueError, GFQLValidationError), match=r"cannot score 1 edge\(s\) with a missing source or destination ID"):
        _write(g, path, "polars" if kind.startswith("polars") else "pandas")
    assert scoring_calls == []


def _counted_lazy_edges(*reads):
    """Lazy edges served by a source that returns reads[i] on read i and counts the reads."""
    pl = pytest.importorskip("polars")
    plugins = pytest.importorskip("polars.io.plugins")
    count = {"reads": 0}

    def source(with_columns, predicate, n_rows, batch_size):
        frame = reads[min(count["reads"], len(reads) - 1)]
        count["reads"] += 1
        frame = frame if with_columns is None else frame.select(with_columns)
        frame = frame if predicate is None else frame.filter(predicate)
        yield frame if n_rows is None else frame.head(n_rows)

    schema = {"src": pl.Int64, "dst": pl.Int64}
    clean = pl.DataFrame({"src": [1, 2], "dst": [2, 3]}, schema=schema)
    null_dst = pl.DataFrame({"src": [1, 2], "dst": [2, None]}, schema=schema)
    frames = [clean if r == "clean" else null_dst for r in reads]
    reads = tuple(frames)
    return pl.DataFrame({"id": [1, 2, 3]}), plugins.register_io_source(source, schema=schema), count


LAZY_WRITES = {
    "direct": lambda g: g.compute_networkx("edge_betweenness_centrality", out_col="score"),
    "direct-supplied-G": lambda g: g.compute_networkx("edge_betweenness_centrality", out_col="score", G=nx.DiGraph([(1, 2), (2, 3)])),
    "call": lambda g: g.gfql(CALL, engine="polars"),
}


@pytest.mark.parametrize("path", list(LAZY_WRITES))
@pytest.mark.parametrize("reads", [("clean",), ("clean", "null-dst")], ids=["clean", "clean-then-null"])
def test_lazy_edges_are_read_once_and_scored_as_read(path, reads, scoring_calls):
    nodes, edges, count = _counted_lazy_edges(*reads)
    out = LAZY_WRITES[path](graphistry.nodes(nodes, "id").edges(edges, "src", "dst"))._edges
    assert count["reads"] == 1
    assert out["dst"].to_list() == [2, 3]
    # each edge lies on 2 of the 6 ordered pairs' shortest paths in 1 -> 2 -> 3
    assert out["score"].to_list() == pytest.approx([1 / 3, 1 / 3])
    assert len(scoring_calls) == 1


@pytest.mark.parametrize("path", list(LAZY_WRITES))
def test_lazy_edges_with_a_null_endpoint_are_rejected_after_one_read(path, scoring_calls):
    nodes, edges, count = _counted_lazy_edges("null-dst", "clean")
    with pytest.raises((ValueError, GFQLValidationError), match=r"cannot score 1 edge\(s\)"):
        LAZY_WRITES[path](graphistry.nodes(nodes, "id").edges(edges, "src", "dst"))
    assert count["reads"] == 1
    assert scoring_calls == []


@pytest.mark.parametrize(
    "src, dst, dtype, expected",
    [
        ([0, 1, 2], [1, 2, 0], "int64", 0),
        ([0.0, None, None], [1.0, None, 2.0], "float64", 2),
        (["a", None, "c"], ["b", "c", None], "object", 2),
        ([0, None, None], [1, None, 2], "Int64", 2),
    ],
)
@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_missing_endpoint_count_counts_rows_not_cells(src, dst, dtype, expected, engine):
    from graphistry.plugins.networkx.compute import missing_endpoint_count

    edges = pd.DataFrame({"src": src, "dst": dst}).astype(dtype)
    if engine == "polars":
        pl = pytest.importorskip("polars")
        edges = pl.from_pandas(edges, nan_to_null=True)
    assert missing_endpoint_count(edges, ("src", "dst")) == expected


def test_missing_endpoint_count_counts_polars_nan_and_null_once_per_row():
    pl = pytest.importorskip("polars")
    from graphistry.plugins.networkx.compute import missing_endpoint_count

    edges = pl.DataFrame({"src": [1.0, float("nan"), None, float("nan")], "dst": [2.0, 3.0, float("nan"), None]})
    assert missing_endpoint_count(edges, ("src", "dst")) == 3



@pytest.mark.parametrize("name", ["^src$", "s.c", "src|dst", "*"])
def test_missing_endpoint_count_reads_polars_column_names_literally(name):
    pl = pytest.importorskip("polars")
    from graphistry.plugins.networkx.compute import missing_endpoint_count

    edges = pl.DataFrame({name: [1, None, 3], "src": [1, 2, 3], "dst": [2, 3, 1]})
    assert missing_endpoint_count(edges, (name, "dst")) == 1
    assert missing_endpoint_count(edges, ("src", "dst")) == 0


@pytest.mark.parametrize(
    "src, dst, expected",
    [([1.0, None], [2.0, 3.0], 1), ([1.0, 2.0], [None, None], 2), ([1.0, float("nan")], [2.0, 3.0], 1), ([1.0, 2.0], [3.0, 4.0], 0)],
)
def test_missing_endpoint_count_counts_a_polars_float_null_beside_a_clean_column(src, dst, expected):
    pl = pytest.importorskip("polars")
    from graphistry.plugins.networkx.compute import missing_endpoint_count

    edges = pl.DataFrame({"src": src, "dst": dst}, schema={"src": pl.Float64, "dst": pl.Float64})
    assert missing_endpoint_count(edges, ("src", "dst")) == expected


def test_missing_endpoint_count_counts_polars_object_none_and_nan():
    pl = pytest.importorskip("polars")
    from graphistry.plugins.networkx.compute import missing_endpoint_count

    edges = pl.DataFrame(
        {
            "src": pl.Series("src", ["a", None, "c", float("nan")], dtype=pl.Object),
            "dst": pl.Series("dst", ["b", "c", None, "d"], dtype=pl.Object),
        }
    )
    assert missing_endpoint_count(edges, ("src", "dst")) == 3


@pytest.mark.parametrize("path", ["direct", "call"])
def test_polars_null_in_a_pattern_like_source_column_is_rejected_before_scoring(path, scoring_calls):
    pl = pytest.importorskip("polars")
    nodes = pl.DataFrame({"id": [0, 1, 2]})
    edges = pl.DataFrame({"^src$": [0, None, 2], "src": [0, 1, 2], "dst": [1, 2, 0]})
    g = graphistry.nodes(nodes, "id").edges(edges, "^src$", "dst")
    with pytest.raises((ValueError, GFQLValidationError), match=r"cannot score 1 edge\(s\)"):
        if path == "direct":
            g.compute_networkx("edge_betweenness_centrality", out_col="score")
        else:
            g.gfql(CALL, engine="polars")
    assert scoring_calls == []


_EDGE_WRITE = "CALL graphistry.nx.edge_betweenness_centrality.write({out_col: 'score'})"
_BOUND_ROUTES = [
    ("GRAPH {{ {call} }}", 1),
    ("GRAPH g1 = GRAPH {{ MATCH (a)-[e]->(b) }} GRAPH {{ USE g1 {call} }}", 0),
    ("GRAPH g1 = GRAPH {{ MATCH (a)-[e]->(b) }} GRAPH g2 = GRAPH {{ USE g1 {call} }} GRAPH {{ USE g2 MATCH (x)-[r]->(y) }}", 0),
    ("GRAPH g1 = GRAPH {{ MATCH (a) }} GRAPH {{ USE g1 {call} }}", 1),
    ("GRAPH g1 = GRAPH {{ CALL graphistry.nx.pagerank.write({{out_col: 'pr'}}) }} GRAPH {{ USE g1 {call} }}", 1),
]


def _float_graph(engine: str, dst):
    nodes = pd.DataFrame({"id": [1.0, 2.0, 3.0]})
    edges = pd.DataFrame({"src": [1.0, 2.0, 1.0], "dst": dst, "eid": [1, 2, 3]})
    if engine == "polars":
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges, nan_to_null=False)
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


def _scores(g):
    edges = g._edges.to_pandas() if hasattr(g._edges, "to_pandas") else g._edges
    return sorted((int(eid), round(float(score), 6)) for eid, score in zip(edges["eid"], edges["score"]))


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("query, checks", _BOUND_ROUTES)
def test_edge_write_back_skips_the_check_only_for_an_edge_matched_binding(engine, query, checks, endpoint_checks):
    g = _float_graph(engine, [2.0, 3.0, 3.0])
    expected = _scores(g.gfql(_EDGE_WRITE, engine=engine))
    del endpoint_checks[:]
    out = g.gfql(query.format(call=_EDGE_WRITE), engine=engine)
    assert len(endpoint_checks) == checks
    if len(out._edges):
        assert _scores(out) == expected


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_edge_matched_binding_drops_a_nan_endpoint_and_unbound_routes_still_reject_it(engine, endpoint_checks):
    g = _float_graph(engine, [2.0, float("nan"), 3.0])
    with pytest.raises(GFQLValidationError, match=r"cannot score 1 edge\(s\)"):
        g.gfql(_EDGE_WRITE, engine=engine)
    with pytest.raises(GFQLValidationError, match=r"cannot score 1 edge\(s\)"):
        g.gfql(_BOUND_ROUTES[4][0].format(call=_EDGE_WRITE), engine=engine)
    del endpoint_checks[:]
    out = g.gfql(_BOUND_ROUTES[1][0].format(call=_EDGE_WRITE), engine=engine)
    assert endpoint_checks == []
    assert [eid for eid, _ in _scores(out)] == [1, 3]


def test_edge_matched_binding_with_a_bound_edge_id_still_checks_endpoints(endpoint_checks):
    pl = pytest.importorskip("polars")
    from graphistry.compute.gfql.index import with_index_policy

    nodes = pl.DataFrame({"id": [1.0, 2.0, 3.0]})
    edges = pl.DataFrame({"src": [1.0, 2.0, 1.0], "dst": [2.0, float("nan"), 3.0], "eid": [7, 7, 8]})
    g = with_index_policy(graphistry.nodes(nodes, "id").edges(edges, "src", "dst", edge="eid"), "force")
    with pytest.raises(GFQLValidationError, match=r"cannot score 1 edge\(s\)"):
        g.gfql(_BOUND_ROUTES[1][0].format(call=_EDGE_WRITE), engine="polars")
    assert len(endpoint_checks) == 1
