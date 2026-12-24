"""``shortestPath()`` accepts a lower bound of 0 or 1; anything above is rejected when the query compiles."""
from __future__ import annotations

import pandas as pd
import pytest

import graphistry
from graphistry.compute.exceptions import ErrorCode, GFQLValidationError
from graphistry.compute.gfql.same_path import native_shortest_path

ALL_ENGINES = ["pandas", "polars", "cudf", "polars-gpu"]
ARROWS = {"forward": ("-", "->"), "reverse": ("<-", "-"), "undirected": ("-", "-")}


def _require_engine(engine: str) -> None:
    if engine in ("polars", "polars-gpu"):
        pytest.importorskip("polars")
    if engine in ("cudf", "polars-gpu"):
        pytest.importorskip("cudf", reason=f"{engine} needs a GPU box")


def _frame(pdf: pd.DataFrame, engine: str):
    if engine in ("polars", "polars-gpu"):
        return pytest.importorskip("polars").from_pandas(pdf)
    if engine == "cudf":
        return pytest.importorskip("cudf").from_pandas(pdf)
    return pdf


def _graph(engine: str = "pandas"):
    nodes = pd.DataFrame({"id": [0, 1, 2]})
    edges = pd.DataFrame({"s": [0, 0, 2], "d": [1, 2, 1]})  # 0>1 directly and 0>2>1
    return graphistry.nodes(_frame(nodes, engine), "id").edges(_frame(edges, engine), "s", "d")


def _query(bounds: str, direction: str = "forward", clause: str = "OPTIONAL MATCH") -> str:
    left, right = ARROWS[direction]
    start, end = (1, 0) if direction == "reverse" else (0, 1)
    return (
        f"MATCH (a {{id: {start}}}), (b {{id: {end}}}) "
        f"{clause} p = shortestPath((a){left}[{bounds}]{right}(b)) RETURN length(p) AS hops"
    )


# the polars engines decline shortestPath at run time, so only the rejection is asserted on them
@pytest.mark.parametrize("engine", ["pandas", "cudf"])
@pytest.mark.parametrize("direction", list(ARROWS))
@pytest.mark.parametrize("bounds", ["*", "*0..", "*1..", "*..3", "*0..3", "*1..3", "*1"])
def test_lower_bound_of_zero_or_one_is_accepted(bounds: str, direction: str, engine: str) -> None:
    _require_engine(engine)

    result = _graph(engine).gfql(_query(bounds, direction), engine=engine)

    hops = result._nodes["hops"]
    assert (hops.to_arrow().to_pylist() if engine == "cudf" else hops.tolist()) == [1]


@pytest.mark.parametrize("engine", ALL_ENGINES)
@pytest.mark.parametrize("clause", ["MATCH", "OPTIONAL MATCH"])
@pytest.mark.parametrize("direction", list(ARROWS))
@pytest.mark.parametrize(("bounds", "lower"), [("*2..", 2), ("*2..4", 2), ("*2", 2), ("*3..", 3)])
def test_lower_bound_above_one_is_rejected(bounds: str, lower: int, direction: str, clause: str, engine: str) -> None:
    _require_engine(engine)

    with pytest.raises(GFQLValidationError) as raised:
        _graph(engine).gfql(_query(bounds, direction, clause), engine=engine)

    error = raised.value
    assert (error.code, error.context["field"], error.context["value"]) == (ErrorCode.E108, "match", "p")
    assert f"lower bound of {lower}" in str(error) and "0 or 1" in str(error) and "#2900" in str(error)


@pytest.mark.parametrize("backend", ["auto", "bfs", "igraph", "cugraph"])
def test_rejection_happens_before_any_search_whatever_the_backend(backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args, **kwargs):
        raise AssertionError("searched a query that should not compile")

    monkeypatch.setattr(native_shortest_path, "try_native_shortest_path", fail)

    with pytest.raises(GFQLValidationError, match="lower bound of 2"):
        _graph().gfql(_query("*2.."), shortest_path_backend=backend)


@pytest.mark.parametrize(
    "query",
    [
        "GRAPH { MATCH p = shortestPath((a {id: 0})-[*2..]->(b {id: 1})) }",
        _query("*2..") + " UNION ALL " + _query("*1.."),
    ],
    ids=["graph-constructor", "union-branch"],
)
def test_other_query_forms_reject_it_too(query: str) -> None:
    with pytest.raises(GFQLValidationError, match="lower bound of 2"):
        _graph().gfql(query)


def test_plain_match_keeps_its_exact_length_semantics() -> None:
    """The restriction is on ``shortestPath()`` only."""
    result = _graph().gfql("MATCH (a {id: 0})-[*2]->(b {id: 1}) RETURN count(*) AS n")

    assert result._nodes["n"].tolist() == [1]
