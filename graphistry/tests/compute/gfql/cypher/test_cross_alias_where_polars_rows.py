"""Cypher WHERE comparisons between two aliases run natively on Polars."""
from __future__ import annotations

import operator
from collections import Counter
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import pandas as pd
import pytest

import graphistry
from graphistry.Plottable import Plottable

pl = pytest.importorskip("polars")

OPS: Dict[str, Callable[[float, float], bool]] = {
    "=": operator.eq, "<>": operator.ne, "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge,
}
SCORES: List[Optional[int]] = [2, 1, 3, 2, None]
AGES: List[Optional[int]] = [30, 20, 40, 50, None]
# 0->1 is a parallel pair, 0<->1 and 0->1->2->0 are cycles, 3->3 is a self-loop, and node 4 has no score.
EDGES: List[Tuple[int, int]] = [(0, 1), (0, 1), (1, 0), (1, 2), (2, 0), (2, 3), (3, 3), (3, 4), (4, 1)]
ALIASES = "abcd"
SAME_PATH_REFUSAL = "cross-entity \\(same-path\\) WHERE"
POKEC_EXP3 = """
MATCH (a {id: 1})-[]->(b)-[]->(c)-[]->(d)
WHERE d.age >= 25 AND d.id <> a.id
RETURN count(DISTINCT d.id) AS reached
"""


def _graph(engine: str) -> Plottable:
    """Return the test graph with frames native to ``engine``."""
    nodes = pl.DataFrame({
        "id": list(range(5)), "score": SCORES, "cap": [2, 2, 2, 2, 2], "age": AGES, "name": ["x", "y", "x", "z", "y"],
    })
    edges = pl.DataFrame({"s": [s for s, _ in EDGES], "d": [d for _, d in EDGES], "w": list(range(len(EDGES)))})
    if engine == "pandas":
        return graphistry.nodes(nodes.to_pandas(), "id").edges(edges.to_pandas(), "s", "d")
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _paths(hops: int) -> Iterator[Tuple[int, ...]]:
    """Yield the node ids of every directed path of ``hops`` distinct edges, once per edge choice."""
    def extend(nodes: Tuple[int, ...], used: Tuple[int, ...]) -> Iterator[Tuple[int, ...]]:
        if len(used) == hops:
            yield nodes
            return
        for index, (src, dst) in enumerate(EDGES):
            if index not in used and src == nodes[-1]:
                yield from extend(nodes + (dst,), used + (index,))

    for start in range(len(SCORES)):
        yield from extend((start,), ())


def _matches(hops: int, left: int, op: str, right: int) -> List[Tuple[int, ...]]:
    """Return the paths whose scores satisfy ``left op right``; a null score never does."""
    out = []
    for path in _paths(hops):
        lhs, rhs = SCORES[path[left]], SCORES[path[right]]
        if lhs is not None and rhs is not None and OPS[op](lhs, rhs):
            out.append(path)
    return out


def _rows(g: Plottable, query: str, engine: str) -> Counter:
    """Return the result rows of ``query`` as a multiset, checking the frame type."""
    frame = g.gfql(query, engine=engine)._nodes
    if engine == "polars":
        assert isinstance(frame, pl.DataFrame)
        return Counter(frame.rows())
    assert isinstance(frame, pd.DataFrame)
    return Counter(frame.itertuples(index=False, name=None))


@pytest.mark.parametrize("engine", [
    pytest.param("pandas", marks=pytest.mark.xfail(strict=True, reason="pandas counts 1->0->1->0, which uses one edge twice")),
    "polars",
])
def test_pokec_exp3(engine: str) -> None:
    expected = {p[3] for p in _paths(3) if p[0] == 1 and p[3] != 1 and (AGES[p[3]] or 0) >= 25}
    assert expected
    assert _rows(_graph(engine), POKEC_EXP3, engine) == Counter([(len(expected),)])


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_pokec_exp3_without_repeatable_edges(engine: str) -> None:
    nodes = pd.DataFrame({"id": [1, 2, 3, 4, 5, 6], "age": [40, 20, 30, 25, 24, None]})
    edges = pd.DataFrame({"s": [1, 1, 2, 3, 4, 4, 4, 4, 4], "d": [2, 3, 4, 4, 1, 3, 5, 6, 3]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    if engine == "polars":
        g = graphistry.nodes(pl.from_pandas(nodes), "id").edges(pl.from_pandas(edges), "s", "d")
    assert _rows(g, POKEC_EXP3, engine) == Counter([(1,)])


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("flipped", [False, True])
@pytest.mark.parametrize("op", list(OPS))
@pytest.mark.parametrize("hops", [1, 2, 3])
def test_every_operator_keeps_one_row_per_path(
    request: pytest.FixtureRequest, engine: str, hops: int, op: str, flipped: bool
) -> None:
    if engine == "pandas" and hops > 1 and flipped and op in {"<", "<=", ">", ">="}:
        request.applymarker(pytest.mark.xfail(strict=False, reason="pandas loses rows here, see #2969"))
    left, right = (hops, 0) if flipped else (0, hops)
    pattern = "(a)" + "".join(f"-[]->({ALIASES[i + 1]})" for i in range(hops))
    query = (
        f"MATCH {pattern} WHERE {ALIASES[left]}.score {op} {ALIASES[right]}.score "
        f"RETURN {ALIASES[hops]}.id AS id"
    )
    expected = Counter((path[hops],) for path in _matches(hops, left, op, right))
    assert expected
    assert _rows(_graph(engine), query, engine) == expected


@pytest.mark.parametrize("projection,expected", [
    ("RETURN a.id AS x, c.id AS y", lambda ps: Counter((p[0], p[2]) for p in ps)),
    ("RETURN DISTINCT c.id AS x", lambda ps: Counter({(p[2],) for p in ps})),
    ("RETURN count(*) AS x", lambda ps: Counter([(len(ps),)])),
    ("RETURN count(DISTINCT c.id) AS x", lambda ps: Counter([(len({p[2] for p in ps}),)])),
    ("RETURN c.id AS x, count(*) AS y", lambda ps: Counter(Counter(p[2] for p in ps).items())),
    ("WITH a, c RETURN a.id AS x, c.id AS y", lambda ps: Counter((p[0], p[2]) for p in ps)),
])
def test_projections_on_polars(
    projection: str, expected: Callable[[List[Tuple[int, ...]]], Counter]
) -> None:
    query = f"MATCH (a)-[]->(b)-[]->(c) WHERE a.score < c.score {projection}"
    assert _rows(_graph("polars"), query, "polars") == expected(_matches(2, 0, "<", 2))


def test_union_branches_on_polars() -> None:
    query = (
        "MATCH (a)-[]->(b) WHERE a.score < b.score RETURN b.id AS id "
        "UNION ALL MATCH (a)-[]->(b) WHERE a.score > b.score RETURN b.id AS id"
    )
    expected = Counter((p[1],) for op in "<>" for p in _matches(1, 0, op, 1))
    assert _rows(_graph("polars"), query, "polars") == expected


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_no_match_returns_no_rows(engine: str) -> None:
    query = "MATCH (a {id: 1})-[]->(b) WHERE a.score = b.score RETURN b.id AS id"
    assert _rows(_graph(engine), query, engine) == Counter()


def test_absent_property_is_null_on_polars() -> None:
    query = "MATCH (a)-[]->(b) WHERE a.missing <> b.score RETURN b.id AS id"
    assert _rows(_graph("polars"), query, "polars") == Counter()


def test_engines_do_not_share_a_compiled_plan() -> None:
    query = "MATCH (a)-[]->(b) WHERE a.score < b.score RETURN b.id AS id"
    expected = Counter((p[1],) for p in _matches(1, 0, "<", 1))
    for engine in ("pandas", "polars", "pandas"):
        assert _rows(_graph(engine), query, engine) == expected


@pytest.mark.parametrize("query", [
    "OPTIONAL MATCH (a)-[]->(b) WHERE a.score < b.score RETURN b.id AS id",
    "MATCH (a) OPTIONAL MATCH (a)-[]->(b) WHERE a.score < b.score RETURN a.id AS x, b.id AS y",
    "MATCH (a)-[*1..2]->(b) WHERE a.score < b.score RETURN b.id AS id",
    "MATCH (a)-[]->(b) WHERE a.score < a.cap RETURN b.id AS id",
    "MATCH (a)-[]->(b) WHERE a.score < b.score AND a.score < a.cap RETURN b.id AS id",
    "MATCH (a)-[]->(b)-[]->(a) WHERE a.score < b.score RETURN b.id AS id",
    "MATCH (a)-[]->(b) WHERE a.score < b.score WITH a MATCH (a)-[]->(c) RETURN c.id AS id",
    "GRAPH { MATCH (a)-[]->(b) WHERE a.score < b.score }",
])
def test_uncovered_shapes_still_decline_on_polars(query: str) -> None:
    with pytest.raises(NotImplementedError, match=SAME_PATH_REFUSAL):
        _graph("polars").gfql(query, engine="polars")


def test_text_against_number_declines_on_polars() -> None:
    with pytest.raises(NotImplementedError):
        _graph("polars").gfql("MATCH (a)-[]->(b) WHERE a.name = b.score RETURN b.id AS id", engine="polars")


def test_polars_gpu_still_declines() -> None:
    with pytest.raises(NotImplementedError, match=SAME_PATH_REFUSAL):
        _graph("polars").gfql(POKEC_EXP3, engine="polars-gpu")
