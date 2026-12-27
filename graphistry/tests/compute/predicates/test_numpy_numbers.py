"""Predicates take numpy numbers, such as ``df['age'].min()``, like the Python numbers they stand for."""

from __future__ import annotations

import json
from typing import Any, Callable, List

import numpy as np
import pandas as pd
import pytest

import graphistry
from graphistry import n
from graphistry.compute import between, eq, ge, gt, is_in, le, lt, ne
from graphistry.compute.chain import Chain
from graphistry.compute.exceptions import GFQLTypeError

ENGINES = ["pandas", "polars", "cudf", "polars-gpu"]
NODES = pd.DataFrame({"id": [0, 1, 2], "i": [1, 2, 3], "f": [0.5, 2.0, 2.5]})
EDGES = pd.DataFrame({"s": [0], "d": [1]})

PREDICATES = [
    (lambda two: gt(two), [2]), (lambda two: lt(two), [0]), (lambda two: ge(two), [1, 2]), (lambda two: le(two), [0, 1]),
    (lambda two: eq(two), [1]), (lambda two: ne(two), [0, 2]), (lambda two: between(two, two), [1]),
    (lambda two: is_in([two]), [1]),
]
NAMES = ["gt", "lt", "ge", "le", "eq", "ne", "between", "is_in"]
NUMBERS = [np.int64(2), np.int32(2), np.uint8(2), np.uint64(2), np.float32(2), np.float64(2)]


def _frame(df: pd.DataFrame, engine: str) -> Any:
    if engine in ("polars", "polars-gpu"):
        return pytest.importorskip("polars").from_pandas(df)
    return pytest.importorskip("cudf").from_pandas(df) if engine == "cudf" else df


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("column", ["i", "f"])
@pytest.mark.parametrize("two", NUMBERS, ids=lambda two: type(two).__name__)
@pytest.mark.parametrize("predicate,expected", PREDICATES, ids=NAMES)
def test_numpy_number_in_a_predicate(
    predicate: Callable[[Any], Any], expected: List[int], two: Any, column: str, engine: str,
) -> None:
    if engine == "polars-gpu":
        pytest.importorskip("cudf_polars")
    graph = graphistry.nodes(_frame(NODES, engine), "id").edges(_frame(EDGES, engine), "s", "d")
    query = Chain([n({column: predicate(two)})])
    loaded = Chain.from_json(json.loads(json.dumps(query.to_json())))
    def ids(frame: Any) -> List[int]:
        return frame["id"].to_arrow().to_pylist() if engine == "cudf" else frame["id"].to_list()

    for chain in (query, loaded):
        assert ids(graph.gfql(chain, engine=engine)._nodes) == expected
    assert ids(graph.filter_nodes_by_dict({column: predicate(two)}, engine=engine)._nodes) == expected


@pytest.mark.parametrize("predicate", [predicate for predicate, _ in PREDICATES], ids=NAMES)
def test_json_is_the_same_as_for_a_python_number(predicate: Callable[[Any], Any]) -> None:
    assert json.dumps(predicate(np.int64(2)).to_json()) == json.dumps(predicate(2).to_json())
    assert json.dumps(predicate(np.float32(0.5)).to_json()) == json.dumps(predicate(0.5).to_json())


def test_large_numpy_integer_stays_exact() -> None:
    big = 2**53 + 1
    nodes = pd.DataFrame({"id": [big - 1, big]})
    graph = graphistry.nodes(nodes, "id").edges(pd.DataFrame({"s": [big], "d": [big]}), "s", "d")
    for predicate in (eq(np.int64(big)), is_in([np.int64(big)]), between(np.int64(big), np.int64(big))):
        assert graph.gfql([n({"id": predicate})])._nodes["id"].tolist() == [big]


@pytest.mark.parametrize("unit", ["ns", "ps", "fs", "as", "D", "M", "Y"])
@pytest.mark.parametrize("predicate", [eq, lambda x: is_in([x]), lambda x: between(x, x)])
def test_duration_is_not_a_numeric_threshold(unit: str, predicate: Callable[[Any], Any]) -> None:
    with pytest.raises(GFQLTypeError):
        predicate(np.timedelta64(1, unit)).validate()
