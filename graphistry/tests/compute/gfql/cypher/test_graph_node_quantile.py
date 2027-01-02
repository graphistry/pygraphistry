"""Focused tests for the graph-scope WITH percentileCont cutoff GRAPH filter.

Shape: ``GRAPH { MATCH (s) WITH percentileCont(s.<prop>, $q) AS cutoff
MATCH (n)-[e]-(m) WHERE n.<prop> >= cutoff }``.
The threshold is computed once from the resolved target graph's native node series
before the chain runs; the filter then behaves like the scalar ``>=`` filter.
"""
from __future__ import annotations

from importlib import metadata

import numpy as np
import pandas as pd
import pytest

import graphistry
from graphistry.compute.exceptions import ErrorCode, GFQLValidationError
from graphistry.compute.gfql.cypher.lowering import compile_cypher_query
from graphistry.compute.gfql.cypher.parser import parse_cypher


def _require_python_graphblas() -> None:
    try:
        metadata.version("python-graphblas")
    except metadata.PackageNotFoundError:
        pytest.skip("GraphBLAS single-query regression requires python-graphblas")


def _mk_graph(nodes: pd.DataFrame, edges: pd.DataFrame):
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


def _q_query(prop: str = "score", op: str = ">=") -> str:
    return (
        f"GRAPH {{ MATCH (s) WITH percentileCont(s.{prop}, $q) AS cutoff "
        f"MATCH (n)-[e]-(m) WHERE n.{prop} {op} cutoff }}"
    )


def _scalar_query(prop: str = "score") -> str:
    return f"GRAPH {{ MATCH (n)-[e]-(m) WHERE n.{prop} >= $cutoff }}"


def _compile(query: str):
    return compile_cypher_query(parse_cypher(query))


def _result_sets(result):
    return (
        set(result._nodes["id"].tolist()),
        set(zip(result._edges["src"].tolist(), result._edges["dst"].tolist())),
    )


def _selected_ids(result) -> set[str]:
    nodes = result._nodes
    if nodes is None or len(nodes) == 0 or "n" not in nodes.columns:
        return set()
    mask = nodes["n"].fillna(False).astype(bool)
    return set(nodes.loc[mask, "id"].tolist())


def _graph_with_ties():
    nodes = pd.DataFrame({"id": ["a", "b", "c", "d", "e"], "score": [0.1, 0.2, 0.2, 0.4, 0.8]})
    edges = pd.DataFrame({"src": ["a", "b", "c", "d"], "dst": ["b", "c", "d", "e"]})
    return _mk_graph(nodes, edges)


def test_node_quantile_matches_scalar_threshold_and_keeps_neighbors() -> None:
    g = _graph_with_ties()
    cutoff = float(pd.Series([0.1, 0.2, 0.2, 0.4, 0.8]).quantile(0.5))

    got = g.gfql(_q_query(), params={"q": 0.5})
    want = g.gfql(_scalar_query(), params={"cutoff": cutoff})

    assert _result_sets(got) == _result_sets(want)
    # Neighbor nodes outside the threshold stay in the graph (no induced mask).
    assert "a" in set(got._nodes["id"].tolist())
    assert ("a", "b") in set(zip(got._edges["src"], got._edges["dst"]))


def test_node_quantile_boundary_q0_and_q1() -> None:
    g = _graph_with_ties()
    scores = pd.Series([0.1, 0.2, 0.2, 0.4, 0.8])

    assert _result_sets(g.gfql(_q_query(), params={"q": 0.0})) == _result_sets(
        g.gfql(_scalar_query(), params={"cutoff": float(scores.min())})
    )
    assert _result_sets(g.gfql(_q_query(), params={"q": 1.0})) == _result_sets(
        g.gfql(_scalar_query(), params={"cutoff": float(scores.max())})
    )


def test_node_quantile_ties_are_inclusive() -> None:
    nodes = pd.DataFrame({"id": ["a", "b", "c", "d"], "score": [0.5, 0.5, 0.5, 0.1]})
    edges = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "d"]})
    g = _mk_graph(nodes, edges)

    got = g.gfql(_q_query(), params={"q": 0.5})
    want = g.gfql(_scalar_query(), params={"cutoff": 0.5})

    assert _result_sets(got) == _result_sets(want)
    assert set(got._nodes["id"].tolist()) == {"a", "b", "c", "d"}


def test_node_quantile_nonuniform_degree() -> None:
    nodes = pd.DataFrame({"id": [f"n{i}" for i in range(8)], "score": [1, 2, 3, 4, 5, 6, 7, 8]})
    edges = pd.DataFrame({
        "src": ["n0", "n0", "n0", "n1", "n2", "n3", "n4", "n5", "n6"],
        "dst": ["n1", "n2", "n3", "n4", "n5", "n6", "n7", "n7", "n7"],
    })
    g = _mk_graph(nodes, edges)
    cutoff = float(pd.Series([1, 2, 3, 4, 5, 6, 7, 8]).quantile(0.75))

    got = g.gfql(_q_query(), params={"q": 0.75})
    want = g.gfql(_scalar_query(), params={"cutoff": cutoff})
    assert _result_sets(got) == _result_sets(want)


def test_node_quantile_recomputed_on_changed_graph() -> None:
    g = _graph_with_ties()
    first = g.gfql(_q_query(), params={"q": 0.5})
    assert _selected_ids(first) == {"b", "c", "d", "e"}
    assert _result_sets(first) == _result_sets(g.gfql(_scalar_query(), params={"cutoff": 0.2}))

    changed_nodes = pd.DataFrame(
        {"id": ["a", "b", "c", "d", "e"], "score": [0.1, 0.2, 0.4, 0.6, 0.8]})
    g2 = g.nodes(changed_nodes, "id")
    changed_cutoff = 0.4
    second = g2.gfql(_q_query(), params={"q": 0.5})

    assert _selected_ids(second) == {"c", "d", "e"}
    assert _result_sets(second) == _result_sets(
        g2.gfql(_scalar_query(), params={"cutoff": changed_cutoff})
    )
    assert _result_sets(second) != _result_sets(
        g2.gfql(_scalar_query(), params={"cutoff": 0.2})
    )


def test_ordinary_scalar_control_unchanged() -> None:
    g = _graph_with_ties()
    got = g.gfql(_scalar_query(), params={"cutoff": 0.2})
    assert set(got._nodes["id"].tolist()) == {"a", "b", "c", "d", "e"}


@pytest.mark.parametrize("q", [1.5, -0.1])
def test_node_quantile_invalid_q_values(q) -> None:
    g = _graph_with_ties()
    with pytest.raises(GFQLValidationError, match="between 0 and 1"):
        g.gfql(_q_query(), params={"q": q})


def test_node_quantile_out_of_range_integer_literal() -> None:
    g = _graph_with_ties()
    with pytest.raises(GFQLValidationError):
        g.gfql(_q_query(), params={"q": 10 ** 400})


@pytest.mark.parametrize("q", ["abc", True])
def test_node_quantile_non_numeric_q(q) -> None:
    g = _graph_with_ties()
    with pytest.raises(GFQLValidationError, match="must be a number"):
        g.gfql(_q_query(), params={"q": q})


def test_node_quantile_missing_param() -> None:
    g = _graph_with_ties()
    with pytest.raises(GFQLValidationError, match="Missing Cypher parameter"):
        g.gfql(_q_query(), params={})


def test_node_quantile_unsupported_shapes() -> None:
    g = _graph_with_ties()
    # The six Cypher comparisons are supported; '!=' is not broadened into this form.
    with pytest.raises(GFQLValidationError, match="single '<node>.<property> <op> <cutoff>' comparison"):
        g.gfql(
            "GRAPH { MATCH (s) WITH percentileCont(s.score, $q) AS cutoff "
            "MATCH (n)-[e]-(m) WHERE n.score != cutoff }",
            params={"q": 0.5},
        )
    # percentileCont must reference the source MATCH alias.
    with pytest.raises(GFQLValidationError, match="first MATCH's node alias"):
        g.gfql(
            "GRAPH { MATCH (s) WITH percentileCont(m.score, $q) AS cutoff "
            "MATCH (n)-[e]-(m) WHERE n.score >= cutoff }",
            params={"q": 0.5},
        )
    # Combining with another predicate is not supported.
    with pytest.raises(GFQLValidationError, match="single '<node>.<property> <op> <cutoff>' comparison"):
        g.gfql(
            "GRAPH { MATCH (s) WITH percentileCont(s.score, $q) AS cutoff "
            "MATCH (n)-[e]-(m) WHERE n.score >= cutoff AND n.score > 0 }",
            params={"q": 0.5},
        )
    # The retired nodeQuantile(...) surface is never accepted (default unsupported rejection).
    with pytest.raises(GFQLValidationError, match="single-node GRAPH MATCH masks"):
        g.gfql(
            "GRAPH { MATCH (n)-[e]-(m) WHERE n.score >= nodeQuantile(n.score, $q) }",
            params={"q": 0.5},
        )
    with pytest.raises(ValueError, match="unsupported function") as exc_info:
        g.gfql(
            "GRAPH { MATCH (n) WHERE n.score >= nodeQuantile(n.score, $q) }",
            params={"q": 0.5},
        )
    assert "nodequantile" in str(exc_info.value).lower()


def test_graph_with_quantile_rejects_source_match_modifiers() -> None:
    source_forms = [
        ("OPTIONAL MATCH (s)", "plain unfiltered single-node MATCH"),
        ("MATCH (s:Node)", "bind one bare unfiltered node"),
        ("MATCH (s {score: 1.0})", "bind one bare unfiltered node"),
        ("MATCH p=(s)", "cannot bind a path alias"),
    ]
    for source, match in source_forms:
        with pytest.raises(GFQLValidationError, match=match):
            _compile(
                f"GRAPH {{ {source} WITH percentileCont(s.score, 0.5) AS cutoff "
                "MATCH (n) WHERE n.score >= cutoff }"
            )
    # WHERE on the first MATCH is rejected before normalization can hoist it.
    with pytest.raises(GFQLValidationError, match="WHERE is not allowed on the first MATCH"):
        _compile(
            "GRAPH { MATCH (s) WHERE s.score > 0 WITH percentileCont(s.score, 0.5) AS cutoff "
            "MATCH (n) WHERE n.score >= cutoff }"
        )


def test_node_quantile_nonnumeric_and_null_columns() -> None:
    edges = pd.DataFrame({"src": ["a", "b"], "dst": ["b", "c"]})

    nonnumeric = _mk_graph(pd.DataFrame({"id": ["a", "b", "c"], "score": ["x", "y", "z"]}), edges)
    with pytest.raises(GFQLValidationError, match="percentileCont cutoff"):
        nonnumeric.gfql(_q_query(), params={"q": 0.5})

    all_null = _mk_graph(
        pd.DataFrame({"id": ["a", "b", "c"], "score": [float("nan")] * 3}), edges)
    with pytest.raises(GFQLValidationError, match="non-null"):
        all_null.gfql(_q_query(), params={"q": 0.5})

    nullable = _mk_graph(
        pd.DataFrame({"id": ["a", "b", "c"], "score": pd.array([1, None, 3], dtype="Int64")}),
        edges,
    )
    got = nullable.gfql(_q_query(), params={"q": 0.5})
    assert _result_sets(got) == _result_sets(nullable.gfql(_scalar_query(), params={"cutoff": 2}))


def test_node_quantile_rejects_combining_with_same_property_filter() -> None:
    # Inline pattern property creates an existing scalar filter on the same column.
    g = _graph_with_ties()
    with pytest.raises(GFQLValidationError, match="cannot be combined"):
        g.gfql(
            "GRAPH { MATCH (s) WITH percentileCont(s.score, $q) AS cutoff "
            "MATCH (n {score: 0.5})-[e]-(m) WHERE n.score >= cutoff }",
            params={"q": 0.5},
        )


@pytest.mark.parametrize(
    "scores",
    [
        pd.Series([2 ** 53, 2 ** 53, 2 ** 53 + 1, 2 ** 53 + 4], dtype=object),
        pd.Series([True, False, True, False]),
        pd.Series([1 + 2j, 2 + 3j, 3 + 4j]),
    ],
    ids=["object_int", "bool", "complex"],
)
@pytest.mark.parametrize("q", [0, 0.5, 1])
def test_node_quantile_rejects_unsupported_score_dtypes(scores, q) -> None:
    ids = list("abcdef")[:len(scores)]
    nodes = pd.DataFrame({"id": ids, "score": scores.reset_index(drop=True)})
    edges = pd.DataFrame({"src": ids[:-1], "dst": ids[1:]})
    with pytest.raises(GFQLValidationError, match="integer or float") as exc_info:
        _mk_graph(nodes, edges).gfql(_q_query(), params={"q": q})
    assert exc_info.value.code == ErrorCode.E108


def test_node_quantile_rejects_extended_precision_float() -> None:
    longdouble = np.longdouble
    high = longdouble(1) + longdouble(2) ** longdouble(-60)
    values = np.array([longdouble(0), longdouble(1), high], dtype=np.longdouble)
    scores = pd.Series(values)
    if not (values[2] > values[1] and scores.max() > longdouble(1) and float(high) == 1.0):
        pytest.skip("platform has no extended-precision longdouble")

    nodes = pd.DataFrame({"id": list("abc"), "score": scores})
    edges = pd.DataFrame({"src": ["a", "b"], "dst": ["b", "c"]})
    with pytest.raises(GFQLValidationError, match="integer or float") as exc_info:
        _mk_graph(nodes, edges).gfql(_q_query(), params={"q": 1})
    assert exc_info.value.code == ErrorCode.E108


def test_node_quantile_rejects_sparse_extended_precision_float() -> None:
    longdouble = np.longdouble
    high = longdouble(1) + longdouble(2) ** longdouble(-60)
    values = np.array([longdouble(0), longdouble(1), high], dtype=np.longdouble)
    scores = pd.Series(values)
    if not (values[2] > values[1] and scores.max() > longdouble(1) and float(high) == 1.0):
        pytest.skip("platform has no extended-precision longdouble")
    sparse_scores = pd.Series(pd.arrays.SparseArray(values, dtype=pd.SparseDtype(longdouble)))
    edges = pd.DataFrame({"src": ["a", "b"], "dst": ["b", "c"]})
    nodes = pd.DataFrame({"id": list("abc"), "score": sparse_scores})
    with pytest.raises(GFQLValidationError, match="integer or float") as exc_info:
        _mk_graph(nodes, edges).gfql(_q_query(), params={"q": 1})
    assert exc_info.value.code == ErrorCode.E108

    dense = _mk_graph(pd.DataFrame({"id": list("abc"), "score": [0.0, 1.0, 1.5]}), edges)
    got = dense.gfql(_q_query(), params={"q": 1})
    assert _selected_ids(got) == {"c"}

    sparse64 = pd.Series(pd.arrays.SparseArray([0.0, 1.0, 1.5], dtype=pd.SparseDtype("float64")))
    got64 = _mk_graph(pd.DataFrame({"id": list("abc"), "score": sparse64}), edges).gfql(
        _q_query(), params={"q": 1}
    )
    assert _selected_ids(got64) == {"c"}


def test_node_quantile_accepts_nullable_float64_and_float32() -> None:
    edges = pd.DataFrame({"src": ["a", "b"], "dst": ["b", "c"]})
    for dtype in ("Float64", "Float32"):
        nodes = pd.DataFrame({"id": list("abc"), "score": pd.array([1.0, None, 3.0], dtype=dtype)})
        got = _mk_graph(nodes, edges).gfql(_q_query(), params={"q": 0.5})
        want = _mk_graph(nodes, edges).gfql(_scalar_query(), params={"cutoff": 2.0})
        assert _selected_ids(got) == {"c"}
        assert _result_sets(got) == _result_sets(want)


def test_node_quantile_rejects_nonfinite_interpolated_threshold() -> None:
    edges = pd.DataFrame({"src": ["a"], "dst": ["b"]})
    extremes = _mk_graph(pd.DataFrame({"id": ["a", "b"], "score": [-1e308, 1e308]}), edges)
    with pytest.raises(GFQLValidationError, match="not finite") as exc_info:
        extremes.gfql(_q_query(), params={"q": 0.5})
    assert exc_info.value.code == ErrorCode.E108

    finite = _mk_graph(pd.DataFrame({"id": ["a", "b"], "score": [-1e300, 1e300]}), edges)
    got = finite.gfql(_q_query(), params={"q": 0.5})
    assert _selected_ids(got) == {"b"}


def test_node_quantile_polars_decline_is_structured_for_auto_fallback() -> None:
    pytest.importorskip("polars")
    g = _graph_with_ties()
    with pytest.raises(GFQLValidationError, match="polars") as exc_info:
        g.gfql(_q_query(), params={"q": 0.5}, engine="polars")
    assert exc_info.value.code == ErrorCode.E108
    assert isinstance(exc_info.value, NotImplementedError)


def test_node_quantile_auto_default_pandas_matches_pinned_pandas() -> None:
    g = _graph_with_ties()
    got = g.gfql(_q_query(), params={"q": 0.5})
    want = g.gfql(_q_query(), params={"q": 0.5}, engine="pandas")
    assert _result_sets(got) == _result_sets(want)


def test_node_quantile_declines_on_polars() -> None:
    pytest.importorskip("polars")
    g = _graph_with_ties()
    with pytest.raises(GFQLValidationError, match="polars"):
        g.gfql(_q_query(), params={"q": 0.5}, engine="polars")


def test_node_quantile_edge_residual_fails_at_compile_time() -> None:
    with pytest.raises(GFQLValidationError) as exc_info:
        _compile(
            "GRAPH { MATCH (s) WITH percentileCont(s.score, 0.5) AS cutoff "
            "MATCH (a)-[e]->(b) WHERE e.score >= cutoff }"
        )
    assert exc_info.value.code == ErrorCode.E108
    assert "node alias from the second MATCH" in str(exc_info.value)


def test_node_quantile_with_search_any_prefilter_fails_at_compile_time() -> None:
    with pytest.raises(GFQLValidationError) as exc_info:
        _compile(
            "GRAPH { MATCH (s) WITH percentileCont(s.score, 0.5) AS cutoff "
            "MATCH (a) WHERE searchAny(a, 'l') AND a.score >= cutoff }"
        )
    assert exc_info.value.code == ErrorCode.E108
    assert "single '<node>.<property> <op> <cutoff>' comparison" in str(exc_info.value)


def test_node_quantile_string_literals_still_compile_as_scalar_residuals() -> None:
    node_compiled = _compile(
        "GRAPH { MATCH (a) "
        "WHERE a.name = 'nodeQuantile(a.score, 0.5)' OR a.score IS NULL }"
    )
    assert len(node_compiled.graph_residual_filters) == 1
    assert node_compiled.graph_residual_filters[0].deferred_node_threshold is None

    edge_compiled = _compile(
        "GRAPH { MATCH (a)-[e]->(b) "
        "WHERE e.label = 'nodeQuantile(e.score, 0.5)' OR e.score IS NULL }"
    )
    assert len(edge_compiled.graph_residual_filters) == 1
    assert edge_compiled.graph_residual_filters[0].deferred_node_threshold is None


def test_scalar_graph_residuals_still_compile() -> None:
    node_compiled = _compile(
        "GRAPH { MATCH (a) WHERE a.score > 1 OR a.score IS NULL }"
    )
    assert len(node_compiled.graph_residual_filters) == 1
    edge_compiled = _compile(
        "GRAPH { MATCH (a)-[e]->(b) WHERE e.score > 1 OR e.score IS NULL }"
    )
    assert len(edge_compiled.graph_residual_filters) == 1


def test_integer_quantile_high_median_winner_ids() -> None:
    boundary = 2 ** 53
    nodes = pd.DataFrame({
        "id": ["a", "b", "c"],
        "score": [boundary, boundary + 1, boundary + 4],
    })
    edges = pd.DataFrame({"src": ["a", "b"], "dst": ["b", "c"]})
    result = _mk_graph(nodes, edges).gfql(_q_query(), params={"q": 0.5})
    assert _selected_ids(result) == {"b", "c"}
    assert set(result._nodes["id"].tolist()) == {"a", "b", "c"}


def test_nullable_integer_high_quantile_winner_ids() -> None:
    boundary = 2 ** 53
    nodes = pd.DataFrame({
        "id": list("abcdef"),
        "score": pd.array(
            [boundary + 1, None, boundary + 2, boundary + 3, None, boundary + 4],
            dtype="Int64",
        ),
    })
    edges = pd.DataFrame({"src": list("abcde"), "dst": list("bcdef")})
    graph = _mk_graph(nodes, edges)

    q0 = graph.gfql(_q_query(), params={"q": 0})
    q50 = graph.gfql(_q_query(), params={"q": 0.5})
    q100 = graph.gfql(_q_query(), params={"q": 1})

    assert _selected_ids(q0) == {"a", "c", "d", "f"}
    assert set(q0._nodes["id"].tolist()) == {"a", "b", "c", "d", "e", "f"}
    assert _selected_ids(q50) == {"d", "f"}
    assert set(q50._nodes["id"].tolist()) == {"c", "d", "e", "f"}
    assert _selected_ids(q100) == {"f"}
    assert set(q100._nodes["id"].tolist()) == {"e", "f"}


@pytest.mark.parametrize(
    ("scores", "expected", "expanded"),
    [
        ([1, 3, 5], {"b", "c"}, {"a", "b", "c"}),
        ([1, 2, 4, 5], {"c", "d"}, {"b", "c", "d"}),
        (pd.array([1, None, 2, 2, None, 4], dtype="Int64"), {"c", "d", "f"}, {"b", "c", "d", "e", "f"}),
    ],
)
def test_integer_quantile_odd_even_ties_nulls_winner_ids(scores, expected, expanded) -> None:
    ids = list("abcdef")[:len(scores)]
    nodes = pd.DataFrame({"id": ids, "score": scores})
    edges = pd.DataFrame({"src": ids[:-1], "dst": ids[1:]})
    result = _mk_graph(nodes, edges).gfql(_q_query(), params={"q": 0.5})
    assert _selected_ids(result) == expected
    assert set(result._nodes["id"].tolist()) == expanded


def test_integer_quantile_endpoints_and_float_path_winner_ids() -> None:
    boundary = 2 ** 53
    int_nodes = pd.DataFrame({
        "id": list("abcd"),
        "score": [boundary + 1, boundary + 2, boundary + 3, boundary + 4],
    })
    int_edges = pd.DataFrame({"src": list("abc"), "dst": list("bcd")})
    int_graph = _mk_graph(int_nodes, int_edges)

    q0 = int_graph.gfql(_q_query(), params={"q": 0})
    q100 = int_graph.gfql(_q_query(), params={"q": 1})
    assert _selected_ids(q0) == {"a", "b", "c", "d"}
    assert set(q0._nodes["id"].tolist()) == {"a", "b", "c", "d"}
    assert _selected_ids(q100) == {"d"}
    assert set(q100._nodes["id"].tolist()) == {"c", "d"}

    float_graph = _graph_with_ties()
    float_result = float_graph.gfql(_q_query(), params={"q": 0.5})
    assert _selected_ids(float_result) == {"b", "c", "d", "e"}
    assert set(float_result._nodes["id"].tolist()) == {"a", "b", "c", "d", "e"}


@pytest.mark.parametrize(
    "unsafe_value",
    [np.float64(2.0 ** 53), np.float64(2.0 ** 53 + 2), np.float64(2.5)],
    ids=["rounded_2_53", "above_exact_range", "non_integer"],
)
def test_integer_quantile_rejects_unsafe_higher_float(monkeypatch, unsafe_value) -> None:
    boundary = 2 ** 53
    graph = _mk_graph(
        pd.DataFrame({"id": ["a", "b"], "score": [boundary + 1, boundary + 2]}),
        pd.DataFrame({"src": ["a"], "dst": ["b"]}),
    )
    original_quantile = pd.Series.quantile

    def fake_quantile(self, q=0.5, *args, **kwargs):
        if kwargs.get("interpolation") == "higher":
            return unsafe_value
        return original_quantile(self, q, *args, **kwargs)

    monkeypatch.setattr(pd.Series, "quantile", fake_quantile)
    with pytest.raises(GFQLValidationError, match="preserve an exact integer threshold") as exc_info:
        graph.gfql(_q_query(), params={"q": 0.5})
    assert exc_info.value.code == ErrorCode.E108


def test_percentile_cont_cutoff_use_bound_graph_threshold() -> None:
    g = _graph_with_ties()
    query = (
        "GRAPH g2 = GRAPH { MATCH (n)-[e]-(m) WHERE n.score >= $floor } "
        "GRAPH { USE g2 MATCH (s) WITH percentileCont(s.score, $q) AS cutoff "
        "MATCH (n)-[e]-(m) WHERE n.score >= cutoff }"
    )
    got = g.gfql(query, params={"floor": 0.2, "q": 0.5})
    enriched = g.gfql(
        "GRAPH { MATCH (n)-[e]-(m) WHERE n.score >= $floor }", params={"floor": 0.2}
    )
    cutoff = float(enriched._nodes["score"].quantile(0.5))
    ref = enriched.gfql(_scalar_query(), params={"cutoff": cutoff})
    assert _result_sets(got) == _result_sets(ref)


@pytest.mark.parametrize(
    "query",
    [
        "GRAPH { WITH percentileCont(s.score, $q) AS cutoff MATCH (s) MATCH (n) WHERE n.score >= cutoff }",
        "GRAPH { MATCH (s) WITH percentileCont(s.score, $q) AS cutoff }",
        "GRAPH { MATCH (s) WHERE s.score > 0 WITH percentileCont(s.score, $q) AS cutoff MATCH (n) WHERE n.score >= cutoff }",
        "GRAPH { MATCH (s) WITH percentileCont(s.score, $q) AS cutoff MATCH (n) WHERE n.score >= cutoff USE g1 }",
        "GRAPH { CALL graphistry.degree.write() WITH percentileCont(s.score, $q) AS cutoff MATCH (n) WHERE n.score >= cutoff }",
        "GRAPH { MATCH (s) WITH DISTINCT percentileCont(s.score, $q) AS cutoff MATCH (n) WHERE n.score >= cutoff }",
        "GRAPH { MATCH (s) WITH percentileCont(s.score, $q) AS cutoff WHERE cutoff > 0 MATCH (n) WHERE n.score >= cutoff }",
        "GRAPH { MATCH (s) WITH percentileCont(s.score, $q) AS cutoff LIMIT 1 MATCH (n) WHERE n.score >= cutoff }",
        "GRAPH { MATCH (s) WITH percentileCont(s.score, $q) AS cutoff, s.score AS other MATCH (n) WHERE n.score >= cutoff }",
        "GRAPH { MATCH (s) WITH percentileCont(s.score, $q) AS cutoff MATCH (n)-[cutoff]-(m) WHERE n.score >= cutoff }",
        "GRAPH { MATCH (s) WITH percentileCont(s.score, $q) AS cutoff MATCH (n)-[e]-(cutoff) WHERE n.score >= cutoff }",
    ],
)
def test_percentile_cont_cutoff_order_and_modifier_guards(query) -> None:
    g = _graph_with_ties()
    with pytest.raises(GFQLValidationError) as exc_info:
        g.gfql(query, params={"q": 0.5})
    assert exc_info.value.code in (ErrorCode.E107, ErrorCode.E108)


@pytest.mark.parametrize(
    "query",
    [
        "GRAPH { MATCH (s:Person) WITH percentileCont(s.score, $q) AS cutoff MATCH (n)-[e]-(m) WHERE n.score >= cutoff }",
        "GRAPH { MATCH (s {score: 1}) WITH percentileCont(s.score, $q) AS cutoff MATCH (n)-[e]-(m) WHERE n.score >= cutoff }",
        "GRAPH { MATCH (s)-[r]->(t) WITH percentileCont(s.score, $q) AS cutoff MATCH (n)-[e]-(m) WHERE n.score >= cutoff }",
        "GRAPH { MATCH () WITH percentileCont(s.score, $q) AS cutoff MATCH (n)-[e]-(m) WHERE n.score >= cutoff }",
        "GRAPH { MATCH p = (s) WITH percentileCont(s.score, $q) AS cutoff MATCH (n)-[e]-(m) WHERE n.score >= cutoff }",
    ],
)
def test_percentile_cont_cutoff_first_match_must_be_bare_single_node(query) -> None:
    g = _graph_with_ties()
    with pytest.raises(GFQLValidationError) as exc_info:
        g.gfql(query, params={"q": 0.5})
    assert exc_info.value.code == ErrorCode.E108


def test_percentile_cont_cutoff_same_physical_path_single_quantile(monkeypatch) -> None:
    g = _graph_with_ties()
    compiled = compile_cypher_query(parse_cypher(_q_query()), params={"q": 0.5})
    assert len(compiled.graph_residual_filters) == 1
    spec = compiled.graph_residual_filters[0].deferred_node_threshold
    assert spec is not None
    assert (spec.alias, spec.source_property, spec.target_property, spec.aggregate, spec.op, spec.quantile) == (
        "n", "score", "score", "percentileCont", ">=", 0.5)
    assert [type(op).__name__ for op in compiled.chain.chain] == ["ASTNode", "ASTEdgeUndirected", "ASTNode"]

    calls = []
    real_quantile = pd.Series.quantile

    def counting_quantile(self, *args, **kwargs):
        calls.append(1)
        return real_quantile(self, *args, **kwargs)

    monkeypatch.setattr(pd.Series, "quantile", counting_quantile)
    got = g.gfql(_q_query(), params={"q": 0.5})
    assert len(calls) == 1
    monkeypatch.undo()
    want = g.gfql(_scalar_query(), params={"cutoff": 0.2})
    assert _result_sets(got) == _result_sets(want)
    assert _selected_ids(got) == {"b", "c", "d", "e"}


def test_graphblas_single_full_query_matches_two_step_scalar_reference() -> None:
    _require_python_graphblas()
    nodes = pd.DataFrame({
        "id": ["a", "b", "c", "d", "e", "f"],
        "degree": [1, 2, 2, 2, 1, 1],
    })
    edges = pd.DataFrame({"src": ["a", "b", "d", "e"], "dst": ["b", "c", "e", "f"]})
    g = _mk_graph(nodes, edges)

    single = (
        "GRAPH g1 = GRAPH { MATCH (n)-[e]-(m) WHERE n.degree >= $degree_cutoff } "
        "GRAPH g2 = GRAPH { USE g1 CALL graphistry.graphblas.pagerank.write("
        "{directed: false, params: {damping: 0.85}}) } "
        "GRAPH { USE g2 MATCH (s) "
        "WITH percentileCont(s.pagerank, $pagerank_quantile) AS cutoff "
        "MATCH (n)-[e]-(m) WHERE n.pagerank >= cutoff }"
    )
    got = g.gfql(single, params={"degree_cutoff": 2.0, "pagerank_quantile": 0.5})

    # Two-step scalar reference: enrich once, take the pandas quantile, then filter.
    enriched = g.gfql(
        "GRAPH g1 = GRAPH { MATCH (n)-[e]-(m) WHERE n.degree >= $degree_cutoff } "
        "GRAPH { USE g1 CALL graphistry.graphblas.pagerank.write("
        "{directed: false, params: {damping: 0.85}}) }",
        params={"degree_cutoff": 2.0},
    )
    cutoff = float(enriched._nodes["pagerank"].quantile(0.5))
    ref = enriched.gfql(
        "GRAPH { MATCH (n)-[e]-(m) WHERE n.pagerank >= $pagerank_cutoff }",
        params={"pagerank_cutoff": cutoff},
    )

    assert _result_sets(got) == _result_sets(ref)
    assert set(got._nodes["id"].tolist()) == {"a", "b", "c", "d", "e"}
    assert len(got._edges) == 3
