from __future__ import annotations

import warnings
from typing import Any, List

import pandas as pd
import pytest

import graphistry
from graphistry.compute.exceptions import GFQLSchemaError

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
