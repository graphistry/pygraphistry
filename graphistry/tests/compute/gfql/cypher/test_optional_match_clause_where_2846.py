"""Each clause's WHERE filters only its own clause when OPTIONAL MATCH is among several MATCH clauses (#2846).

Expected rows come from ``_answer``, which evaluates the clauses one after another as openCypher defines them.
"""
from itertools import product

import pandas as pd
import pytest

import graphistry
from graphistry.compute.exceptions import GFQLValidationError
from graphistry.tests.gpu_lanes import CUDF_LANE, POLARS_GPU_LANE


_ENGINES = ["pandas", "cudf", "polars", "polars-gpu"]
_X = {1: 0, 2: 1, 3: 2, 4: 1, 5: 0}
# 1 -> 2 is a parallel edge, 5 has no outgoing edge.
_EDGES = [(1, 2), (1, 2), (1, 3), (2, 3), (3, 4), (4, 5), (4, 1)]

# Each filter is written once as Cypher over {v} and once as Python over the node id.
_FILTERS = {
    "one": ("{v}.id = 1", lambda i: i == 1),
    "sink": ("{v}.id = 5", lambda i: i == 5),
    "absent": ("{v}.id = 99", lambda i: False),
    "either": ("{v}.x = 1 OR {v}.id = 5", lambda i: _X[i] == 1 or i == 5),
    "not_zero": ("NOT {v}.x = 0", lambda i: _X[i] != 0),
    "has_out": ("({v})-->()", lambda i: i != 5),
    "small": ("{v}.id < 4 AND {v}.x < 2", lambda i: i < 4 and _X[i] < 2),
}


def _graph(engine):
    """The test graph on ``engine``; skips when this lane cannot run it."""
    if engine in {"polars", "polars-gpu"}:
        pytest.importorskip("polars", reason=f"{engine} engine lane requires Polars")
    if engine == "cudf" and not CUDF_LANE:
        pytest.skip("cudf tests need TEST_CUDF=1")
    if engine == "polars-gpu" and not POLARS_GPU_LANE:
        pytest.skip("requires actual polars-gpu")
    nodes = pd.DataFrame({"id": list(_X), "x": list(_X.values())})
    edges = pd.DataFrame(_EDGES, columns=["s", "d"])
    if engine == "cudf":
        import cudf
        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)
    elif engine in {"polars", "polars-gpu"}:
        import polars as pl
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _rows(query, engine, graph=None, **kwargs):
    """Result rows as dicts of plain values, with every null as None."""
    frame = (graph or _graph(engine)).gfql(query, engine=engine, **kwargs)._nodes
    if hasattr(frame, "to_pandas"):
        frame = frame.to_pandas()
    return [{k: None if pd.isna(v) else v for k, v in row.items()} for row in frame.to_dict("records")]


def _sorted(rows):
    """Order-free form of ``rows``; None sorts first."""
    return sorted(tuple((k, v is not None, v or 0) for k, v in sorted(row.items())) for row in rows)


def _clause(kind, pattern, var, name):
    """One clause as (Cypher text, optional?, pattern, filtered variable, Python filter)."""
    text, keep = _FILTERS[name]
    return f"{kind} {pattern} WHERE {text.format(v=var)}", kind.startswith("OPTIONAL"), pattern, var, keep


def _answer(clauses):
    """Variable bindings of the clauses, evaluated in order over every node and edge."""
    rows = [{}]
    for _, optional, pattern, var, keep in clauses:
        names = [part.strip("()") for part in pattern.split("-->")]
        found = [(i,) for i in _X] if len(names) == 1 else _EDGES
        next_rows = []
        for row in rows:
            matches = [
                {**row, **dict(zip(names, ids))} for ids in found
                if all(row.get(n, i) == i for n, i in zip(names, ids)) and keep(dict(zip(names, ids))[var])
            ]
            if optional and not matches:
                matches = [{**dict.fromkeys(names), **row}]
            next_rows.extend(matches)
        rows = next_rows
    return rows


def _match(clauses):
    return " ".join(clause[0] for clause in clauses)


def _count(rows, var):
    return sum(row[var] is not None for row in rows)


@pytest.mark.parametrize("engine", _ENGINES)
@pytest.mark.parametrize("query,expected", [
    ("MATCH (a) WHERE a.id = 5 OPTIONAL MATCH (a)-->(b) WHERE b.id > 0 RETURN count(b) > 0 AS p", [{"p": False}]),
    ("MATCH (a {id: 1}) OPTIONAL MATCH (a) WHERE a.x = 5 MATCH (a)-->(b) RETURN count(b) AS c", [{"c": 3}]),
])
def test_issue_queries(engine, query, expected):
    assert _rows(query, engine) == expected


@pytest.mark.parametrize("engine", _ENGINES)
@pytest.mark.parametrize("where_a", list(_FILTERS))
def test_expressions_over_aggregates(engine, where_a):
    graph = _graph(engine)
    for where_b in ("either", "not_zero", "has_out", "absent"):
        clauses = [_clause("MATCH", "(a)", "a", where_a), _clause("OPTIONAL MATCH", "(a)-->(b)", "b", where_b)]
        match, rows = _match(clauses), _answer(clauses)
        a, b = _count(rows, "a"), _count(rows, "b")

        ungrouped = "count(b) > 0 AS p, count(b) + 1 AS q, count(a) - count(b) AS r, count(*) * 2 AS s, count(b) AS c"
        expected = {"p": b > 0, "q": b + 1, "r": a - b, "s": a * 2, "c": b}
        assert _rows(f"{match} RETURN {ungrouped}", engine, graph) == [expected], match

        per_a = {row["a"]: _count([r for r in rows if r["a"] == row["a"]], "b") for row in rows}
        grouped = _rows(f"{match} RETURN a.id AS k, count(b) > 1 AS p, count(b) AS c ORDER BY k", engine, graph)
        assert grouped == [{"k": k, "p": c > 1, "c": c} for k, c in sorted(per_a.items())], match


@pytest.mark.parametrize("engine", _ENGINES)
@pytest.mark.parametrize("optional,required", [
    ("(a)", "(a)-->(b)"),
    ("(a)-->(b)", "(a)-->(c)"),
    ("(a)-->(b)", "(b)-->(c)"),
])
def test_required_match_after_an_optional_one(engine, optional, required):
    graph, last = _graph(engine), required[-2]
    for where_a, where_optional in product(("sink", "absent", "either", "has_out"), ("one", "absent", "either", "small")):
        clauses = [
            _clause("MATCH", "(a)", "a", where_a),
            _clause("OPTIONAL MATCH", optional, optional[-2], where_optional),
            _clause("MATCH", required, last, "not_zero"),
        ]
        match, rows = _match(clauses), _answer(clauses)
        returned = ", ".join(f"{name}.id AS {name}" for name in sorted({"a", optional[-2], last}))
        assert _sorted(_rows(f"{match} RETURN {returned}", engine, graph)) == _sorted(rows), match
        counts = _rows(f"{match} RETURN count({last}) AS c, count(a) > 1 AS p", engine, graph)
        assert counts == [{"c": len(rows), "p": len(rows) > 1}], match


@pytest.mark.parametrize("engine", _ENGINES)
def test_optional_match_after_two_required_ones(engine):
    clauses = [
        _clause("MATCH", "(a)", "a", "has_out"),
        _clause("MATCH", "(a)-->(b)", "b", "small"),
        _clause("OPTIONAL MATCH", "(b)-->(c)", "c", "not_zero"),
    ]
    rows = _answer(clauses)
    assert _sorted(_rows(f"{_match(clauses)} RETURN a.id AS a, b.id AS b, c.id AS c", engine)) == _sorted(rows)
    assert _rows(f"{_match(clauses)} RETURN count(c) AS c, count(b) AS b", engine) == [
        {"c": _count(rows, "c"), "b": _count(rows, "b")}
    ]


@pytest.mark.parametrize("engine", _ENGINES)
@pytest.mark.parametrize("last,kept", [("OPTIONAL MATCH (a)-->(b)", True), ("MATCH (a)-->(b) WHERE b.id > 0", False)])
def test_join_on_an_alias_that_is_null_in_every_row(engine, last, kept):
    rows = _rows(f"MATCH (a) WHERE a.id < 3 OPTIONAL MATCH (a)-->(b) WHERE b.id = 99 {last} RETURN a.id AS a, b.id AS b", engine)
    assert _sorted(rows) == (_sorted([{"a": 1, "b": None}, {"a": 2, "b": None}]) if kept else [])


@pytest.mark.parametrize("engine", _ENGINES)
@pytest.mark.parametrize("tail,expected", [
    ("a.id, count(b) > 1 AS p ORDER BY a.id DESC LIMIT 2", [{"a.id": 5, "p": False}, {"a.id": 4, "p": False}]),
    ("a.id AS k, count(b) + 0 AS c ORDER BY count(b) DESC, k SKIP 1 LIMIT 1", [{"k": 4, "c": 1}]),
    ("a.id AS k, count(b) + 0 AS c ORDER BY c DESC, a.id LIMIT 1", [{"k": 1, "c": 2}]),
    ("DISTINCT count(b) > 0 AS p, count(b) >= 0 AS q ORDER BY p", [{"p": True, "q": True}]),
    ("count(b) > 0 AS p LIMIT 0", []),
    ("count(b) > $n AS p", [{"p": True}]),
    ("CASE WHEN count(b) = 3 THEN max(b.id) ELSE 0 END AS m", [{"m": 5}]),
    ("size(collect(b.id)) AS n", [{"n": 3}]),
])
def test_result_clauses_apply_to_the_final_columns(engine, tail, expected):
    query = f"MATCH (a) WHERE a.id <> 3 OPTIONAL MATCH (a)-->(b) WHERE b.id = 2 OR b.id = 5 RETURN {tail}"
    assert _rows(query, engine, params={"n": 2}) == expected


@pytest.mark.parametrize("engine", _ENGINES)
def test_carrying_with_keeps_both_wheres(engine):
    query = "MATCH (a) WHERE a.id = 5 WITH a OPTIONAL MATCH (a)-->(b) WHERE b.id > 0 RETURN count(b) > 0 AS p"
    assert _rows(query, engine) == [{"p": False}]


@pytest.mark.parametrize("engine", _ENGINES)
@pytest.mark.parametrize("query", [
    # The join is on nodes, so it cannot keep r the same relationship in both clauses.
    "MATCH (a)-[r]->(b) WHERE a.id = 1 OPTIONAL MATCH (a)-[r]->(c) WHERE c.id > 0 RETURN count(c) > 0 AS p",
    "MATCH (a) WHERE a.id = 1 OPTIONAL MATCH (a) WHERE a.x = 5 MATCH (a)-->(b) RETURN b",
    "MATCH (a) WHERE a.id = 1 OPTIONAL MATCH (b) WHERE b.id = 2 MATCH (a)-->(b) RETURN count(b) AS c",
    "OPTIONAL MATCH (a) WHERE a.id = 1 OPTIONAL MATCH (a)-->(b) WHERE b.id > 5 RETURN count(b) AS c",
    "MATCH (a)-->(c) WHERE a.id = 1 OPTIONAL MATCH (a)-->(b) WHERE b.id > c.id RETURN count(b) > 0 AS p",
])
def test_unsupported_shapes_raise_instead_of_answering(engine, query):
    with pytest.raises(GFQLValidationError, match="unsupported-cypher-query"):
        _rows(query, engine)


def test_logical_plan_joins_only_optional_clauses_as_left():
    from graphistry.compute.gfql.cypher.api import compile_cypher
    from graphistry.compute.gfql.ir.logical_plan import Join

    query = "MATCH (a {id: 1}) OPTIONAL MATCH (a) WHERE a.x = 5 MATCH (a)-->(b) RETURN count(b) AS c"
    outer = compile_cypher(query).logical_plan.input
    assert isinstance(outer, Join) and isinstance(outer.left, Join)
    assert (outer.left.join_type, outer.join_type) == ("left", "inner")
