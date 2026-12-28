"""``na`` of the string predicates fills missing values the same way on every engine."""

from __future__ import annotations

from typing import Any, Callable, List, Optional

import pandas as pd
import pytest

import graphistry
from graphistry import n
from graphistry.compute import contains, endswith, fullmatch, match, startswith
from graphistry.compute.predicates.logical import all_of

ENGINES = ["pandas", "polars", "cudf", "polars-gpu"]
NODES = pd.DataFrame({"id": [1, 2, 3, 4], "name": ["Ann", None, "Bob", "aNN"]})
EDGES = pd.DataFrame({"s": [1], "d": [2]})


def _frame(df: pd.DataFrame, engine: str) -> Any:
    if engine in ("polars", "polars-gpu"):
        return pytest.importorskip("polars").from_pandas(df)
    return pytest.importorskip("cudf").from_pandas(df) if engine == "cudf" else df


def _ids(predicate: Any, engine: str, nodes: pd.DataFrame = NODES) -> List[int]:
    if engine == "polars-gpu":
        pytest.importorskip("cudf_polars")
    graph = graphistry.nodes(_frame(nodes, engine), "id").edges(_frame(EDGES, engine), "s", "d")
    ids = graph.gfql([n({"name": predicate})], engine=engine)._nodes["id"]
    # cuDF refuses to_list(); go through Arrow there.
    return sorted(ids.to_arrow().to_pylist() if engine == "cudf" else ids.to_list())


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("na,missing", [(True, [2]), (False, []), (None, [])])
@pytest.mark.parametrize("predicate,matched", [
    (lambda na: contains("nn", na=na), [1]),
    (lambda na: contains("nn", case=False, na=na), [1, 4]),
    (lambda na: contains("n", regex=False, na=na), [1]),
    (lambda na: startswith("A", na=na), [1]),
    (lambda na: startswith("a", case=False, na=na), [1, 4]),
    (lambda na: startswith(("A", "B"), na=na), [1, 3]),
    (lambda na: endswith("b", na=na), [3]),
    (lambda na: endswith(("n", "N"), na=na), [1, 4]),
    (lambda na: match("[AB]", na=na), [1, 3]),
    (lambda na: fullmatch("a..", case=False, na=na), [1, 4]),
], ids=["contains", "contains-nocase", "contains-literal", "startswith", "startswith-nocase", "startswith-tuple",
        "endswith", "endswith-tuple", "match", "fullmatch"])
def test_na_fills_missing_values(
    predicate: Callable[[Optional[bool]], Any], matched: List[int], na: Optional[bool], missing: List[int], engine: str,
    request: pytest.FixtureRequest,
) -> None:
    name = request.node.name
    if engine == "polars-gpu" and ("nocase" in name or "fullmatch" in name):
        # cudf-polars has no case-insensitive regex; the engine refuses instead of answering on CPU.
        with pytest.raises(NotImplementedError):
            _ids(predicate(na), engine)
        return
    assert _ids(predicate(na), engine) == sorted(matched + missing)


@pytest.mark.parametrize("engine", ENGINES)
def test_na_inside_all_of(engine: str) -> None:
    assert _ids(all_of(contains("n", na=True), startswith("A", na=True)), engine) == [1, 2]
    assert _ids(all_of(contains("n", na=True), startswith("A")), engine) == [1]


@pytest.mark.parametrize("engine", ENGINES)
def test_na_on_a_column_with_only_missing_values(engine: str) -> None:
    nodes = NODES.assign(name=pd.Series([None] * 4, dtype="str"))
    assert _ids(contains("n", na=True), engine, nodes) == [1, 2, 3, 4]


@pytest.mark.parametrize("engine", ENGINES)
def test_na_on_numbers_that_count_as_missing(engine: str) -> None:
    nodes = NODES.assign(name=[1, 2, 3, 4])
    assert _ids(contains("1", na=True, nonstring="null"), engine, nodes) == [1, 2, 3, 4]
    assert _ids(contains("1", nonstring="null"), engine, nodes) == []
