"""Focused tests for the provisional graph-local nodeQuantile(...) GRAPH filter.

Shape: ``GRAPH { MATCH (n)-[e]-(m) WHERE n.<prop> >= nodeQuantile(n.<prop>, $q) }``.
The threshold is computed once from the resolved target graph's native node series
before the chain runs; the filter then behaves like the scalar ``>=`` filter.
"""
from __future__ import annotations

from importlib import metadata

import pandas as pd
import pytest

import graphistry
from graphistry.compute.exceptions import GFQLValidationError


def _require_python_graphblas() -> None:
    try:
        metadata.version("python-graphblas")
    except metadata.PackageNotFoundError:
        pytest.skip("GraphBLAS single-query regression requires python-graphblas")


def _mk_graph(nodes: pd.DataFrame, edges: pd.DataFrame):
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


def _q_query(prop: str = "score", op: str = ">=") -> str:
    return (
        f"GRAPH {{ MATCH (n)-[e]-(m) WHERE n.{prop} {op} nodeQuantile(n.{prop}, $q) }}"
    )


def _scalar_query(prop: str = "score") -> str:
    return f"GRAPH {{ MATCH (n)-[e]-(m) WHERE n.{prop} >= $cutoff }}"


def _result_sets(result):
    return (
        set(result._nodes["id"].tolist()),
        set(zip(result._edges["src"].tolist(), result._edges["dst"].tolist())),
    )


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
    first = _result_sets(g.gfql(_q_query(), params={"q": 0.5}))
    assert first == _result_sets(g.gfql(_scalar_query(), params={"cutoff": 0.2}))

    changed_nodes = pd.DataFrame(
        {"id": ["a", "b", "c", "d", "e"], "score": [0.1, 0.1, 0.2, 0.4, 0.8]})
    g2 = g.nodes(changed_nodes, "id")
    changed_cutoff = float(pd.Series([0.1, 0.1, 0.2, 0.4, 0.8]).quantile(0.5))
    second = _result_sets(g2.gfql(_q_query(), params={"q": 0.5}))

    assert second == _result_sets(g2.gfql(_scalar_query(), params={"cutoff": changed_cutoff}))
    assert second != first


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
    # Strict '>' is not the supported inclusive shape.
    with pytest.raises(GFQLValidationError, match="nodeQuantile"):
        g.gfql(_q_query(op=">"), params={"q": 0.5})
    # Different property in the call.
    with pytest.raises(GFQLValidationError, match="same node alias and property"):
        g.gfql(
            "GRAPH { MATCH (n)-[e]-(m) WHERE n.score >= nodeQuantile(n.other, $q) }",
            params={"q": 0.5},
        )
    # Different alias in the call is rejected as a multi-alias residual predicate.
    with pytest.raises(GFQLValidationError, match="exactly one node or edge alias"):
        g.gfql(
            "GRAPH { MATCH (n)-[e]-(m) WHERE n.score >= nodeQuantile(m.score, $q) }",
            params={"q": 0.5},
        )
    # Combining with another predicate is not supported.
    with pytest.raises(GFQLValidationError, match="nodeQuantile"):
        g.gfql(
            "GRAPH { MATCH (n)-[e]-(m) WHERE n.score >= nodeQuantile(n.score, $q) "
            "AND n.score > 0 }",
            params={"q": 0.5},
        )


def test_node_quantile_nonnumeric_and_null_columns() -> None:
    edges = pd.DataFrame({"src": ["a", "b"], "dst": ["b", "c"]})

    nonnumeric = _mk_graph(pd.DataFrame({"id": ["a", "b", "c"], "score": ["x", "y", "z"]}), edges)
    with pytest.raises(GFQLValidationError, match="nodeQuantile"):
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
            "GRAPH { MATCH (n {score: 0.5})-[e]-(m) "
            "WHERE n.score >= nodeQuantile(n.score, $q) }",
            params={"q": 0.5},
        )


def test_node_quantile_declines_on_polars() -> None:
    pytest.importorskip("polars")
    g = _graph_with_ties()
    with pytest.raises(GFQLValidationError, match="polars"):
        g.gfql(_q_query(), params={"q": 0.5}, engine="polars")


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
        "GRAPH { USE g2 MATCH (n)-[e]-(m) "
        "WHERE n.pagerank >= nodeQuantile(n.pagerank, $pagerank_quantile) }"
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
