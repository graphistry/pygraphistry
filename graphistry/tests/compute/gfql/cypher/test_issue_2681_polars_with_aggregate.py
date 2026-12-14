"""Native Polars Cypher WITH aggregation coverage for issue 2681."""
import pandas as pd
import pytest

from graphistry.tests.gpu_lanes import CUDF_LANE, POLARS_GPU_LANE

try:
    import polars as pl
except ImportError:
    pl = None

ENGINES = [
    pytest.param("polars", marks=pytest.mark.skipif(pl is None, reason="polars is not installed")),
    pytest.param(
        "polars-gpu",
        marks=pytest.mark.skipif(not POLARS_GPU_LANE, reason="requires the Polars-GPU test lane"),
    ),
]


def _graph(engine):
    nodes = pd.DataFrame({
        "id": [1, 2, 3, 4],
        "cohort": ["A", "A", "B", None],
    })
    edges = pd.DataFrame({
        "s": [1, 1, 2, 3],
        "d": [2, 3, 3, 4],
        "edge_type": ["FOLLOWS"] * 4,
        "src": [1, 1, 2, None],
    })
    if engine in {"polars", "polars-gpu"}:
        nodes = pl.from_pandas(nodes)
        edges = pl.from_pandas(edges)
    elif engine == "cudf":
        import cudf
        nodes = cudf.from_pandas(nodes)
        edges = cudf.from_pandas(edges)
    import graphistry
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _records(engine, query):
    result = _graph(engine).gfql(query, engine=engine, language="cypher")._nodes
    if engine in {"polars", "polars-gpu", "cudf"}:
        result = result.to_pandas()
    return result.to_dict("records")


def _normalized(rows, columns):
    return sorted(
        [
            tuple(None if pd.isna(row[column]) else row[column] for column in columns)
            for row in rows
        ],
        key=repr,
    )


def _assert_parity(engine, query, columns, expected):
    got = _normalized(_records(engine, query), columns)
    assert got == sorted(expected, key=repr)
    assert got == _normalized(_records("pandas", query), columns)
    if CUDF_LANE:
        assert got == _normalized(_records("cudf", query), columns)


@pytest.mark.parametrize("engine", ENGINES)
def test_issue_2681_exact_edge_count_top_k_runs_natively(engine):
    query = (
        "MATCH (a)-[e {edge_type: 'FOLLOWS'}]->(b) "
        "RETURN e.src AS actor_id, count(e) AS c ORDER BY c DESC LIMIT 10"
    )
    expected = [(1, 2), (2, 1), (None, 1)]
    _assert_parity(engine, query, ["actor_id", "c"], expected)


@pytest.mark.parametrize("engine", ENGINES)
def test_issue_2681_multikey_cross_cohort_group_by(engine):
    query = (
        "MATCH (a)-[e {edge_type: 'FOLLOWS'}]->(b) "
        "RETURN e.src AS actor_id, b.cohort AS cohort, count(e) AS c "
        "ORDER BY actor_id, cohort"
    )
    expected = [(1, "A", 1), (1, "B", 1), (2, "B", 1), (None, None, 1)]
    _assert_parity(engine, query, ["actor_id", "cohort", "c"], expected)


@pytest.mark.parametrize("engine", ENGINES)
def test_issue_2681_with_chaining_after_edge_count(engine):
    query = (
        "MATCH (a)-[e {edge_type: 'FOLLOWS'}]->(b) "
        "WITH e.src AS actor_id, count(e) AS c "
        "WITH actor_id, c "
        "RETURN actor_id, c ORDER BY actor_id"
    )
    expected = [(1, 2), (2, 1), (None, 1)]
    _assert_parity(engine, query, ["actor_id", "c"], expected)


@pytest.mark.parametrize("engine", ENGINES)
def test_issue_2681_empty_match_returns_no_groups(engine):
    query = (
        "MATCH (a)-[e {edge_type: 'MISSING'}]->(b) "
        "RETURN e.src AS actor_id, count(e) AS c"
    )
    assert _records(engine, query) == []
    assert _records("pandas", query) == []
    if CUDF_LANE:
        assert _records("cudf", query) == []


@pytest.mark.parametrize("engine", ENGINES)
def test_issue_2681_unsupported_post_match_row_op_fails_before_traversal(engine, monkeypatch):
    from graphistry.compute.ast import e, join_apply, n
    from graphistry.compute.gfql.lazy.engine.polars import chain as polars_chain

    traversal_calls = []

    def record_traversal(*args, **kwargs):
        traversal_calls.append((args, kwargs))
        raise AssertionError("MATCH traversal must not run for an unsupported row op")

    monkeypatch.setattr(polars_chain, "_chain_traversal_polars", record_traversal)
    graph = _graph(engine)
    operations = [
        n(name="a"),
        e(name="r"),
        n(name="b"),
        join_apply(
            binding_ops=[{"type": "Node", "filter_dict": {}, "name": "a"}],
            join_aliases=["a"],
        ),
    ]
    with pytest.raises(NotImplementedError, match="join_apply"):
        graph.gfql(operations, engine=engine)
    assert traversal_calls == []
