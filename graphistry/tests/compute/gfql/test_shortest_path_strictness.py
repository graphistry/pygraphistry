"""An unreachable-path placeholder row must not be judged by the caller's strictness."""

import warnings

import pandas as pd
import pytest

import graphistry
from graphistry.compute import gfql_unified
from graphistry.compute.exceptions import GFQLSchemaError

PREFIX = (
    "MATCH (a {kind: 'A'}), (b {kind: 'B'}) "
    "OPTIONAL MATCH p = shortestPath((a)-[*]->(b)) "
)


def _graph(dst_kind: str = "B"):
    nodes = pd.DataFrame({"id": ["a", "b"], "kind": ["A", dst_kind], "score": [1, 2]})
    edges = pd.DataFrame({"s": ["a"], "d": ["b"]})
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


@pytest.fixture(autouse=True)
def _fresh_compile_cache():
    # Compilation is where the placeholder row is evaluated, so a cached plan would hide it.
    gfql_unified._COMPILED_STRING_QUERY_CACHE.clear()


@pytest.mark.parametrize("tail,expected", [
    ("RETURN a.id AS v", "a"),
    ("RETURN a.score + 1 AS v", 2),
    ("WITH a.id AS v RETURN v", "a"),
])
def test_strict_accepts_existing_property(tail: str, expected: object) -> None:
    result = _graph().gfql(PREFIX + tail, strict=True)
    assert result._nodes["v"].tolist() == [expected]


def test_default_strictness_does_not_warn_about_existing_property() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _graph().gfql(PREFIX + "RETURN a.id AS v")
    assert [str(w.message) for w in caught if "is absent" in str(w.message)] == []


@pytest.mark.parametrize("dst_kind", ["B", "C"])
def test_strict_still_rejects_missing_property(dst_kind: str) -> None:
    with pytest.raises(GFQLSchemaError):
        _graph(dst_kind).gfql(PREFIX + "RETURN a.nope AS v", strict=True)
