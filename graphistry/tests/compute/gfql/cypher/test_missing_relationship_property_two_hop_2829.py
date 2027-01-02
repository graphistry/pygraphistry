from __future__ import annotations

import warnings
from typing import Any, List

import pandas as pd
import pytest

import graphistry
from graphistry.compute.exceptions import GFQLSchemaError
from graphistry.compute.gfql.lazy.engine.polars.row_pipeline import lower_expr_str

QUERY = "MATCH (a)-[r]->(b)-[s]->(c) WHERE r.x <= s.y RETURN a.id AS src"
ARITHMETIC_QUERY = "MATCH (a)-[r]->(b)-[s]->(c) WHERE r.x + 100 <= s.y RETURN a.id AS src"

ENGINES = ["pandas", "polars"]


def _graph(engine: str, **extra_edge_columns: Any) -> Any:
    edges = pd.DataFrame({"src": [1, 2], "dst": [2, 3], "eid": [1, 2], "y": [1, 101], **extra_edge_columns})
    nodes = pd.DataFrame({"id": [1, 2, 3]})
    if engine == "polars":
        pl = pytest.importorskip("polars")
        edges, nodes = pl.from_pandas(edges), pl.from_pandas(nodes)
    return graphistry.edges(edges, "src", "dst", edge="eid").nodes(nodes, "id")


def _ids(result: Any) -> List[Any]:
    frame = result._nodes
    if hasattr(frame, "to_pandas") and not isinstance(frame, pd.DataFrame):
        frame = frame.to_pandas()
    return sorted(frame["src"].tolist())


def _run(g: Any, query: str, engine: str, strict: str) -> tuple[Any, List[str]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = g.gfql(query, engine=engine, strict=strict)
    messages = [str(w.message) for w in caught if issubclass(w.category, UserWarning) and "GFQL" in str(w.message)]
    return result, messages


@pytest.mark.parametrize("engine", ENGINES)
def test_absent_edge_property_two_hop_where_strict_raises(engine: str) -> None:
    with pytest.raises(GFQLSchemaError):
        _graph(engine).gfql(QUERY, engine=engine, strict="strict")


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("query", [QUERY, ARITHMETIC_QUERY])
def test_absent_edge_property_two_hop_where_warn_is_empty_with_one_warning(engine: str, query: str) -> None:
    result, messages = _run(_graph(engine), query, engine, "warn")
    assert _ids(result) == []
    assert len(messages) == 1


@pytest.mark.parametrize("engine", ENGINES)
def test_absent_edge_property_two_hop_where_quiet_is_empty_without_warning(engine: str) -> None:
    result, messages = _run(_graph(engine), QUERY, engine, "quiet")
    assert _ids(result) == []
    assert messages == []


@pytest.mark.parametrize("engine", ENGINES)
def test_present_edge_property_two_hop_where_still_matches(engine: str) -> None:
    result, messages = _run(_graph(engine, x=[1, 2]), QUERY, engine, "warn")
    assert _ids(result) == [1]
    assert messages == []


@pytest.mark.parametrize("engine", ENGINES)
def test_all_null_edge_property_two_hop_where_is_empty_without_warning(engine: str) -> None:
    result, messages = _run(
        _graph(engine, x=pd.array([None, None], dtype="Int64")), QUERY, engine, "warn"
    )
    assert _ids(result) == []
    assert messages == []


def _nullable_records(result: Any) -> List[dict[str, Any]]:
    frame = result._nodes
    if not isinstance(frame, pd.DataFrame):
        frame = frame.to_pandas()
    return [
        {key: None if value is None or (isinstance(value, float) and value != value) else value for key, value in row.items()}
        for row in frame.to_dict(orient="records")
    ]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    "query",
    [
        "MATCH (a)-[r]->(b)-[s]->(c) RETURN a.id AS src, r.x AS xv",
        "MATCH (a)-[r]->(b)-[s]->(c) WITH r.x AS xv, count(*) AS cnt RETURN xv, cnt",
    ],
    ids=["return", "with-count"],
)
def test_absent_edge_property_two_hop_return_and_with_follow_strictness(engine: str, query: str) -> None:
    with pytest.raises(GFQLSchemaError):
        _graph(engine).gfql(query, engine=engine, strict="strict")

    result, messages = _run(_graph(engine), query, engine, "warn")
    expected = [{"src": 1, "xv": None}] if "RETURN a.id" in query else [{"xv": None, "cnt": 1}]
    assert _nullable_records(result) == expected
    assert len(messages) == 1

    quiet, messages = _run(_graph(engine), query, engine, "quiet")
    assert _nullable_records(quiet) == expected
    assert messages == []


@pytest.mark.parametrize("engine", ENGINES)
def test_absent_edge_property_two_hop_count_is_zero_with_one_warning(engine: str) -> None:
    result, messages = _run(_graph(engine), "MATCH (a)-[r]->(b)-[s]->(c) RETURN count(r.x) AS n", engine, "warn")
    assert _nullable_records(result) == [{"n": 0}]
    assert len(messages) == 1


@pytest.mark.parametrize("engine", ENGINES)
def test_present_edge_property_two_hop_return_and_with_do_not_warn(engine: str) -> None:
    graph = _graph(engine, x=[1, 2])
    returned, messages = _run(
        graph, "MATCH (a)-[r]->(b)-[s]->(c) RETURN a.id AS src, r.x AS xv", engine, "warn"
    )
    assert _nullable_records(returned) == [{"src": 1, "xv": 1}]
    assert messages == []

    counted, messages = _run(
        graph, "MATCH (a)-[r]->(b)-[s]->(c) WITH r.x AS xv, count(*) AS cnt RETURN xv, cnt", engine, "warn"
    )
    assert _nullable_records(counted) == [{"xv": 1, "cnt": 1}]
    assert messages == []


# The row table can hold no ``r.`` column at all (no edge properties, or none the query reads),
# so the binding has to be recognised from the declared edge aliases (#2863, related #2829).
def _unprefixed_graph(engine: str, **edge_columns: Any) -> Any:
    edges = pd.DataFrame({"src": [1, 2], "dst": [2, 3], **edge_columns})
    nodes = pd.DataFrame({"id": [1, 2, 3]})
    if engine == "polars":
        pl = pytest.importorskip("polars")
        edges, nodes = pl.from_pandas(edges), pl.from_pandas(nodes)
    return graphistry.edges(edges, "src", "dst").nodes(nodes, "id")


def _sorted_records(result: Any) -> List[dict[str, Any]]:
    return sorted(_nullable_records(result), key=repr)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("edge_columns", [{}, {"y": [1, 101]}], ids=["endpoints-only", "unread-column"])
@pytest.mark.parametrize(
    "query,expected",
    [
        ("MATCH (a)-[r]->(b) RETURN r.x AS xv", [{"xv": None}, {"xv": None}]),
        ("MATCH (a)-[r]->(b) RETURN a.id AS src, r.x AS xv", [{"src": 1, "xv": None}, {"src": 2, "xv": None}]),
        ("MATCH (a)-[r]->(b) WITH r.x AS xv, count(*) AS cnt RETURN xv, cnt", [{"xv": None, "cnt": 2}]),
        ("MATCH (a)-[r]->(b) RETURN count(r.x) AS n", [{"n": 0}]),
    ],
    ids=["return-only", "return", "group", "count"],
)
def test_absent_edge_property_without_alias_columns_follows_strictness(
    engine: str, edge_columns: dict[str, Any], query: str, expected: List[dict[str, Any]]
) -> None:
    graph = _unprefixed_graph(engine, **edge_columns)
    with pytest.raises(GFQLSchemaError):
        graph.gfql(query, engine=engine, strict="strict")

    result, messages = _run(graph, query, engine, "warn")
    assert _sorted_records(result) == expected
    assert len(messages) == 1

    quiet, messages = _run(graph, query, engine, "quiet")
    assert _sorted_records(quiet) == expected
    assert messages == []


def _three_edge_graph(engine: str) -> Any:
    edges = pd.DataFrame({"src": [1, 2, 3], "dst": [2, 3, 1], "y": [20, 1, 101]})
    nodes = pd.DataFrame({"id": [1, 2, 3]})
    if engine == "polars":
        pl = pytest.importorskip("polars")
        edges, nodes = pl.from_pandas(edges), pl.from_pandas(nodes)
    return graphistry.edges(edges, "src", "dst").nodes(nodes, "id")


def _carried_y(graph: Any, order_by: str, engine: str) -> tuple[List[int], List[str]]:
    clause = f" ORDER BY {order_by}" if order_by else ""
    result, messages = _run(graph, f"MATCH (a)-[r]->(b) WITH r{clause} RETURN r.y AS yv", engine, "warn")
    return [row["yv"] for row in _nullable_records(result)], messages


# An absent key ties every row, so only the present key may fix the order (#2863).
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    "order_by,expected",
    [
        ("r.x, r.y", [1, 20, 101]),
        ("r.x DESC, r.y DESC", [101, 20, 1]),
        ("r.x DESC, r.y", [1, 20, 101]),
        ("r.x, r.y DESC", [101, 20, 1]),
    ],
)
def test_order_by_absent_edge_property_then_a_present_one(engine: str, order_by: str, expected: List[int]) -> None:
    rows, messages = _carried_y(_three_edge_graph(engine), order_by, engine)
    assert rows == expected
    assert len(messages) == 1


# Without a total ORDER BY the sequence is not a promise: compare only with the same engine's own order.
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("order_by", ["r.x", "r.x DESC", "1", "'a' DESC", "null", "1, r.x"])
def test_order_by_a_constant_key_leaves_the_same_engine_order(engine: str, order_by: str) -> None:
    graph = _three_edge_graph(engine)
    unordered, _ = _carried_y(graph, "", engine)
    ordered, messages = _carried_y(graph, order_by, engine)

    assert sorted(ordered) == [1, 20, 101]
    assert ordered == unordered
    assert _carried_y(graph, order_by, engine)[0] == ordered
    assert len(messages) == (1 if "r.x" in order_by else 0)


@pytest.mark.parametrize(
    "key",
    ["1", "'a'", "true", "null", "1 + 1", "toUpper('a')", "abs(-1)", "coalesce(null, 2)",
     "CASE WHEN true THEN 1 ELSE 2 END"],
)
def test_a_sort_key_that_reads_no_column_is_one_value(key: str) -> None:
    pl = pytest.importorskip("polars")
    lowered = lower_expr_str(key, ["y"])

    assert lowered is not None and not lowered.meta.root_names()
    assert pl.DataFrame({"y": [1, 2, 3]}).select(lowered).height == 1


@pytest.mark.parametrize("key", ["rand()", "timestamp()", "randomUUID()"])
def test_generator_calls_are_never_lowered_as_sort_keys(key: str) -> None:
    pytest.importorskip("polars")
    assert lower_expr_str(key, ["y"]) is None


@pytest.mark.parametrize("engine", ENGINES)
def test_present_edge_property_behind_carried_alias_does_not_read_as_absent(engine: str) -> None:
    graph = _unprefixed_graph(engine, y=[1, 101])
    result, messages = _run(graph, "MATCH (a)-[r]->(b) WITH r RETURN r.y AS yv", engine, "warn")
    assert sorted(row["yv"] for row in _nullable_records(result)) == [1, 101]
    assert messages == []


@pytest.mark.parametrize("read", ["r['missing']", "r.__gfql_edge_index_0__"], ids=["subscript", "reserved-name"])
def test_reads_pandas_does_not_report_as_absent_still_decline_on_polars(read: str) -> None:
    """pandas answers these without a strictness report, so a declared edge alias alone must not raise one."""
    graph = _unprefixed_graph("polars")
    with pytest.raises(NotImplementedError):
        graph.gfql(f"MATCH (a)-[r]->(b) RETURN {read} AS v ORDER BY v", engine="polars", strict="strict")


# The same reads over every pattern shape, with and without edge columns: counts must hold on Polars 1.x (#2865).
def _shape_graph(engine: str, edges: str) -> Any:
    ends: tuple[List[int], List[int]] = ([], []) if edges == "none" else ([1, 2], [2, 3])
    frame = pd.DataFrame({"src": pd.Series(ends[0], dtype="int64"), "dst": pd.Series(ends[1], dtype="int64")})
    if edges == "with-columns":
        frame = frame.assign(eid=[1, 2], y=[1, 101])
    nodes = pd.DataFrame({"id": [1, 2, 3]})
    if engine == "polars":
        pl = pytest.importorskip("polars")
        frame, nodes = pl.from_pandas(frame), pl.from_pandas(nodes)
    return graphistry.edges(frame, "src", "dst").nodes(nodes, "id")


SHAPE_TAILS = {
    "WITH r.x AS xv, count(*) AS cnt RETURN xv, cnt": lambda n: [{"xv": None, "cnt": n}] if n else [],
    "RETURN count(r.x) AS cnt": lambda n: [{"cnt": 0}],
    "RETURN r.x AS xv": lambda n: [{"xv": None}] * n,
    "RETURN DISTINCT r.x AS xv": lambda n: [{"xv": None}] if n else [],
    "WITH r WHERE r.x IS NULL RETURN count(*) AS cnt": lambda n: [{"cnt": n}],
}


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("tail", list(SHAPE_TAILS))
@pytest.mark.parametrize("edges,matches", [("endpoints", 2), ("with-columns", 2), ("none", 0)])
@pytest.mark.parametrize("head", ["MATCH ()-[r]->()", "MATCH (a)-[r]->(b)"], ids=["anonymous", "named"])
def test_absent_property_reads_keep_one_row_per_match(
    engine: str, head: str, edges: str, matches: int, tail: str
) -> None:
    result, _ = _run(_shape_graph(engine, edges), f"{head} {tail}", engine, "warn")

    assert _nullable_records(result) == SHAPE_TAILS[tail](matches)
