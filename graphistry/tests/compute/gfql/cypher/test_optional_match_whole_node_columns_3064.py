"""A whole node in the RETURN after a connected OPTIONAL MATCH keeps every other column it names, and only those."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
import pytest

import graphistry
from graphistry.Plottable import Plottable
from graphistry.compute.exceptions import GFQLValidationError
from graphistry.compute.gfql.cypher.result_postprocess import render_entity_text

ENGINES = ["pandas", "polars", "cudf", "polars-gpu"]

NODES = pd.DataFrame({"id": [1, 2, 3], "city": ["NY", "SF", "LA"], "age": [10, 20, 30]})
EDGES = pd.DataFrame({"s": [1, 1, 2], "d": [2, 3, 3], "w": [5, 6, 7]})

# Rows of the match, by r.w: 5 is 1->2->3, 6 is 1->3 and 7 is 2->3, both without a next edge.
A = {"a.id": [1, 1, 2], "a.city": ["NY", "NY", "SF"], "a.age": [10, 10, 20]}
C = {"c.id": [3, None, None], "c.city": ["LA", None, None], "c.age": [30, None, None]}
W = {"w": [5, 6, 7]}

QUERIES = [
    ("RETURN a, b.city AS bcity, r.w AS w ORDER BY w", {**A, "bcity": ["SF", "LA", "LA"], **W}),
    ("RETURN r.w AS w, b.city AS bcity, a ORDER BY w", {**W, "bcity": ["SF", "LA", "LA"], **A}),
    ("RETURN a, b.age + 1 AS older, r.w AS w ORDER BY w", {**A, "older": [21, 31, 31], **W}),
    ("RETURN a, c.city AS ccity, r.w AS w ORDER BY w", {**A, "ccity": ["LA", None, None], **W}),
    ("RETURN c, r.w AS w, a ORDER BY w", {**C, **W, **A}),
    ("RETURN a AS x, r.w AS w ORDER BY w DESC LIMIT 2", {"x.id": [2, 1], "x.city": ["SF", "NY"], "x.age": [20, 10], "w": [7, 6]}),
    ("RETURN a, b.city AS id, b.age AS b, r.w AS w ORDER BY w", {**A, "id": ["SF", "LA", "LA"], "b": [20, 30, 30], **W}),
    ("RETURN a, a.city, r.w AS w ORDER BY w", {**A, **W}),
    ("RETURN a.city, r.w AS w, a ORDER BY w", {**W, **A}),
    ("RETURN a, a.nope, r.w AS w ORDER BY w", {**A, "a.nope": [None, None, None], **W}),
    ("RETURN a, b.city AS `a.next`, r.w AS w ORDER BY w", {**A, "a.next": ["SF", "LA", "LA"], **W}),
    ("RETURN DISTINCT a ORDER BY a.id", {"a.id": [1, 2], "a.city": ["NY", "SF"], "a.age": [10, 20]}),
    ("RETURN DISTINCT b, b.age * 2 AS twice ORDER BY twice", {
        "b.id": [2, 3], "b.city": ["SF", "LA"], "b.age": [20, 30], "twice": [40, 60]}),
    ("RETURN a ORDER BY a.id", {key: values for key, values in A.items()}),
]


def _frame(df: pd.DataFrame, engine: str) -> Any:
    if engine in ("polars", "polars-gpu"):
        return pytest.importorskip("polars").from_pandas(df)
    return pytest.importorskip("cudf").from_pandas(df) if engine == "cudf" else df


def _query(returned: str, engine: str, start: str = "(a)") -> Plottable:
    if engine == "polars-gpu":
        pytest.importorskip("cudf_polars")
    graph = graphistry.nodes(_frame(NODES, engine), "id").edges(_frame(EDGES, engine), "s", "d")
    return graph.gfql(f"MATCH {start}-[r]->(b) OPTIONAL MATCH (b)-[t]->(c) {returned}", engine=engine)


def _run(returned: str, engine: str, start: str = "(a)") -> pd.DataFrame:
    result: Any = _query(returned, engine, start)._nodes
    return result if isinstance(result, pd.DataFrame) else result.to_pandas()


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("returned,expected", QUERIES, ids=[returned for returned, _ in QUERIES])
def test_whole_node_keeps_exactly_the_named_columns(returned: str, expected: Dict[str, List[Any]], engine: str) -> None:
    frame = _run(returned, engine)
    assert list(frame.columns) == list(expected)
    assert frame.astype(object).where(frame.notna(), None).to_dict("list") == expected


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("returned", ["a, b.city AS `a.id`", "b.city AS `a.id`, a", "a AS x, a.city AS `x.id`"])
def test_other_column_with_the_name_of_a_field_of_the_node_is_rejected(returned: str, engine: str) -> None:
    with pytest.raises(GFQLValidationError, match="which the returned node already has"):
        _run(f"RETURN {returned}", engine)


@pytest.mark.parametrize("engine", ENGINES)
def test_a_match_without_rows_returns_no_rows(engine: str) -> None:
    assert len(_run("RETURN a, b.city AS bcity", engine, start="(a {city: 'none'})")) == 0


@pytest.mark.parametrize("engine", ENGINES)
def test_text_of_an_unmatched_node_is_null(engine: str) -> None:
    text: Any = render_entity_text(_query("RETURN a, c, r.w AS w ORDER BY w", engine), "c")
    assert (text.to_pandas() if engine == "cudf" else text).to_list() == ["({id: 3, city: 'LA', age: 30})", None, None]
