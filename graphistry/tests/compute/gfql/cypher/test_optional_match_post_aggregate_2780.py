"""Post-aggregate expressions after MATCH ... OPTIONAL MATCH (#2780).

The general lowering has no null extension, so an aggregate over a required-MATCH alias inside an expression
(``count(a) > 0``) used to drop the unmatched base row and answer from an empty table. These shapes are now
rejected explicitly, like the equivalent ``WITH count(a) AS c RETURN c > 0``. Direct aggregates and expressions
over optional-only aliases keep their exact results.
"""
from graphistry.tests.gpu_lanes import POLARS_GPU_LANE
from graphistry.tests.gpu_lanes import CUDF_LANE

import pandas as pd
import pytest

import graphistry
from graphistry.compute.exceptions import GFQLValidationError


_ENGINES = ["pandas", "cudf", "polars", "polars-gpu"]
_REJECTED = r"unsupported-cypher-query.*for this optional-arm shape"

# seed id -> (edge pairs); node 3 is isolated in every graph
_GRAPHS = {
    "dangling": (2, [(1, 2)]),
    "matched": (1, [(1, 2)]),
    "parallel": (1, [(1, 2), (1, 2)]),
    "isolated": (3, [(1, 2)]),
    "absent": (9, [(1, 2)]),
}


def _graph(edge_pairs, engine, node_x=None):
    if engine in {"polars", "polars-gpu"}:
        pytest.importorskip("polars", reason=f"{engine} engine lane requires Polars")
    if engine == "cudf" and not CUDF_LANE:
        pytest.skip("cudf tests need TEST_CUDF=1")
    if engine == "polars-gpu" and not POLARS_GPU_LANE:
        pytest.skip("requires actual polars-gpu")
    nodes = pd.DataFrame({"id": [1, 2, 3]} if node_x is None else {"id": [1, 2, 3], "x": node_x})
    edges = pd.DataFrame({"s": [s for s, _ in edge_pairs], "d": [d for _, d in edge_pairs]})
    if engine == "cudf":
        import cudf
        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)
    elif engine in {"polars", "polars-gpu"}:
        import polars as pl
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _rows(g, query, engine):
    frame = g.gfql(query, engine=engine)._nodes
    if hasattr(frame, "to_pandas"):
        frame = frame.to_pandas()
    return frame.to_dict("records")


def _query(seed, ret):
    return f"MATCH (a {{id: {seed}}}) OPTIONAL MATCH (a)-->(b) RETURN {ret}"


@pytest.mark.parametrize("engine", _ENGINES)
@pytest.mark.parametrize(
    "shape, expected_count_a, expected_count_b",
    # An absent seed returns no row here instead of one zero row; that empty-base case is #2765.
    [("dangling", 1, 0), ("matched", 1, 1), ("parallel", 2, 2), ("isolated", 1, 0)],
)
def test_direct_aggregates_keep_exact_counts(engine, shape, expected_count_a, expected_count_b):
    seed, pairs = _GRAPHS[shape]
    g = _graph(pairs, engine)
    assert _rows(g, _query(seed, "count(a) AS ca, count(b) AS cb"), engine) == [
        {"ca": expected_count_a, "cb": expected_count_b}
    ]


@pytest.mark.parametrize("engine", _ENGINES)
@pytest.mark.parametrize(
    "shape, expected_present, expected_plus_one",
    [("dangling", False, 1), ("matched", True, 2), ("parallel", True, 3), ("isolated", False, 1), ("absent", False, 1)],
)
def test_post_aggregate_over_optional_only_alias_stays_exact(engine, shape, expected_present, expected_plus_one):
    seed, pairs = _GRAPHS[shape]
    g = _graph(pairs, engine)
    rows = _rows(g, _query(seed, "count(b) > 0 AS present, count(b) + 1 AS plus_one"), engine)
    assert len(rows) == 1
    assert bool(rows[0]["present"]) is expected_present
    assert int(rows[0]["plus_one"]) == expected_plus_one


@pytest.mark.parametrize("engine", _ENGINES)
@pytest.mark.parametrize("shape", sorted(_GRAPHS))
@pytest.mark.parametrize(
    "ret",
    ["count(a) > 0 AS present", "count(a) + 1 AS c1", "count(a.id) > 0 AS present", "sum(a.id) > 0 AS present",
     "count(b) > 0 AS pb, count(a) > 0 AS pa", "count(a) AS ca, count(a) > 0 AS present",
     "count(coalesce(b.id, a.id)) > 0 AS present", "a.id AS k, count(b) > 0 AS present",
     # Not null on the null row of an unmatched seed, so dropping that row changes the answer.
     "count(coalesce(b.id, 0)) > 0 AS present", "count(coalesce(b.id, 0)) AS c, count(coalesce(b.id, 0)) > 1 AS gt1",
     "sum(coalesce(b.id, 5)) + 0 AS s", "count(b.id IS NULL) > 0 AS present",
     "count(true) > 0 AS present", "count(FALSE) > 0 AS present", "count(DISTINCT true) > 0 AS present",
     "count(1) > 0 AS present", "count([b.id]) > 0 AS present",
     # One mutant per rule branch: a required operand, a null-replacing operator, a non-null else.
     "count(a.id + 1) > 0 AS present", "count(-a.id) > 0 AS present", "count(NOT false) > 0 AS present",
     "count(toString(a.id)) > 0 AS present", "count(b.id > 0 OR true) > 0 AS present",
     "count(b.id IS NULL OR true) > 0 AS present", "count(b.id IN []) > 0 AS present",
     "count(a.id IN [b.id]) > 0 AS present", "count(CASE WHEN b.id > 0 THEN 1 ELSE 0 END) > 0 AS present",
     "count(substring('abc', b.id)) > 0 AS present", "count(CASE WHEN a.id > 0 THEN 1 END) > 0 AS present",
     "count(CASE WHEN b.id > 0 THEN 1 WHEN a.id > 0 THEN 2 END) > 0 AS present"],
)
def test_post_aggregate_the_lowering_cannot_answer_is_rejected(engine, shape, ret):
    # On "dangling" and "isolated" this used to answer from an empty table: count(a) > 0 gave False.
    seed, pairs = _GRAPHS[shape]
    g = _graph(pairs, engine)
    with pytest.raises(GFQLValidationError, match=_REJECTED):
        g.gfql(_query(seed, ret), engine=engine)


# count(b) per shape; an absent seed has no rows to count.
_COUNT_B = {"dangling": 0, "matched": 1, "parallel": 2, "isolated": 0, "absent": 0}


@pytest.mark.parametrize("engine", _ENGINES)
@pytest.mark.parametrize("shape", sorted(_GRAPHS))
def test_comparisons_agree_with_the_projected_count(engine, shape):
    seed, pairs = _GRAPHS[shape]
    g = _graph(pairs, engine)
    ret = (
        "count(b) AS cb, count(b) > 0 AS gt0, count(b) = 0 AS eq0, 0 < count(b) AS lt, "
        "count(b) > 1 AS gt1, coalesce(count(b), 0) > 0 AS co"
    )
    cb = _COUNT_B[shape]
    assert _rows(g, _query(seed, ret), engine) == [
        {"cb": cb, "gt0": cb > 0, "eq0": cb == 0, "lt": cb > 0, "gt1": cb > 1, "co": cb > 0}
    ]


@pytest.mark.parametrize("engine", _ENGINES)
@pytest.mark.parametrize("shape", sorted(_GRAPHS))
def test_grouped_by_the_required_alias_counts_per_seed(engine, shape):
    seed, pairs = _GRAPHS[shape]
    g = _graph(pairs, engine)
    expected = [] if shape == "absent" else [{"k": seed, "cb": _COUNT_B[shape]}]
    assert _rows(g, _query(seed, "a.id AS k, count(b) AS cb"), engine) == expected


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_with_alias_form_is_rejected_the_same_way(engine):
    seed, pairs = _GRAPHS["dangling"]
    g = _graph(pairs, engine)
    query = f"MATCH (a {{id: {seed}}}) OPTIONAL MATCH (a)-->(b) WITH count(a) AS c RETURN c > 0 AS present"
    with pytest.raises(GFQLValidationError, match=r"unsupported-cypher-query.*OPTIONAL MATCH"):
        g.gfql(query, engine=engine)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_required_match_without_optional_arm_still_answers(engine):
    seed, pairs = _GRAPHS["dangling"]
    g = _graph(pairs, engine)
    assert _rows(g, f"MATCH (a {{id: {seed}}}) RETURN count(a) > 0 AS present, count(a) + 1 AS c1", engine) == [
        {"present": True, "c1": 2}
    ]


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("ret", ["count(*) > 0 AS present", "b.id AS k, count(b) > 0 AS present"])
def test_count_star_and_grouped_post_aggregates_are_rejected(engine, ret):
    seed, pairs = _GRAPHS["dangling"]
    g = _graph(pairs, engine)
    with pytest.raises(GFQLValidationError, match=_REJECTED):
        g.gfql(_query(seed, ret), engine=engine)


@pytest.mark.parametrize("engine", _ENGINES)
@pytest.mark.parametrize("shape", sorted(_GRAPHS))
@pytest.mark.parametrize(
    "ret",
    ["count(b.id) > 0 AS present", "count(b.id + 1) > 0 AS present", "sum(b.id * 2) > 0 AS present",
     "count(-b.id) > 0 AS present", "count(b.id = 2) > 0 AS present",
     "count(toString(b.id)) > 0 AS present", "count(DISTINCT b.id + 1) > 0 AS present",
     "count(toUpper(toString(b.id))) > 0 AS present", "count(size(toString(b.id))) > 0 AS present",
     "count(toString(b.id) STARTS WITH '2') > 0 AS present", "count(b.id IN [2, 5]) > 0 AS present",
     "count(CASE WHEN b.id > 0 THEN 1 END) > 0 AS present",
     "count(NOT (b.id > 0)) > 0 AS present", "count(b.id + $one) > 0 AS present",
     "count(size(labels(b))) > 0 AS present"],
)
def test_post_aggregate_over_an_input_that_is_null_on_the_null_row_stays_exact(engine, shape, ret):
    seed, pairs = _GRAPHS[shape]
    g = _graph(pairs, engine)
    frame = g.gfql(_query(seed, ret), engine=engine, params={"one": 1})._nodes
    rows = (frame.to_pandas() if hasattr(frame, "to_pandas") else frame).to_dict("records")
    assert len(rows) == 1
    assert bool(rows[0]["present"]) is (_COUNT_B[shape] > 0)


@pytest.mark.parametrize("engine", _ENGINES)
@pytest.mark.parametrize("shape", sorted(_GRAPHS))
def test_post_aggregate_values_are_exact_not_only_nonzero(engine, shape):
    seed, pairs = _GRAPHS[shape]
    g = _graph(pairs, engine)
    ret = "count(b.id + 1) + 0 AS c, count(DISTINCT b.id + 1) + 0 AS cd, sum(b.id * 2) + 0 AS s, count(null) + 0 AS cn"
    cb = _COUNT_B[shape]
    rows = _rows(g, _query(seed, ret), engine)
    assert [{key: int(value) for key, value in row.items()} for row in rows] == [
        {"c": cb, "cd": min(cb, 1), "s": 4 * cb, "cn": 0}
    ]


# Polars declines an ungrouped relationship count on its own, before this guard.
@pytest.mark.parametrize("engine", ["pandas", "cudf"])
@pytest.mark.parametrize("shape", sorted(_GRAPHS))
def test_post_aggregate_over_the_optional_relationship_alias_stays_exact(engine, shape):
    seed, pairs = _GRAPHS[shape]
    g = _graph(pairs, engine)
    query = f"MATCH (a {{id: {seed}}}) OPTIONAL MATCH (a)-[e]->(b) RETURN count(e) > 0 AS present"
    rows = _rows(g, query, engine)
    assert len(rows) == 1
    assert bool(rows[0]["present"]) is (_COUNT_B[shape] > 0)


@pytest.mark.parametrize("engine", _ENGINES)
@pytest.mark.parametrize("ret", ["count(a) > 0 AS present", "count(a) AS c"])
def test_alias_bound_by_an_earlier_optional_match_is_rejected(engine, ret):
    seed, pairs = _GRAPHS["dangling"]
    g = _graph(pairs, engine)
    query = f"OPTIONAL MATCH (a {{id: {seed}}}) OPTIONAL MATCH (a)-->(b) RETURN {ret}"
    with pytest.raises(GFQLValidationError, match=_REJECTED):
        g.gfql(query, engine=engine)


@pytest.mark.parametrize("engine", _ENGINES)
def test_boolean_parameter_input_is_rejected(engine):
    seed, pairs = _GRAPHS["dangling"]
    g = _graph(pairs, engine)
    with pytest.raises(GFQLValidationError, match=_REJECTED):
        g.gfql(_query(seed, "count($flag) > 0 AS present"), engine=engine, params={"flag": True})


@pytest.mark.parametrize("engine", _ENGINES)
def test_earlier_optional_filter_before_a_variable_length_arm_is_rejected(engine):
    # The clauses cannot be joined here, and merging that optional filter into the pattern would lose the seed.
    g = _graph(_GRAPHS["matched"][1], engine, node_x=[0, 0, 0])
    query = "MATCH (a {id: 1}) OPTIONAL MATCH (a {x: 5}) OPTIONAL MATCH (a)-[*1..2]->(b) RETURN count(b) AS c"
    with pytest.raises(GFQLValidationError, match=_REJECTED):
        g.gfql(query, engine=engine)


@pytest.mark.parametrize("engine", _ENGINES)
@pytest.mark.parametrize(
    "query, expected",
    [
        ("MATCH (a {id: 1}) OPTIONAL MATCH (a {x: 5}) OPTIONAL MATCH (a)-->(b) RETURN count(b) > 0 AS c", True),
        ("MATCH (a {id: 1}) OPTIONAL MATCH (a {x: 5}) MATCH (a)-->(b) RETURN count(b) AS c", 1),
        ("MATCH (a {id: 1}) OPTIONAL MATCH (a) WHERE a.x = 5 OPTIONAL MATCH (a)-->(b) RETURN count(b) > 0 AS c", True),
        ("MATCH (a {id: 1}) OPTIONAL MATCH (a) WHERE a.x = 5 MATCH (a)-->(b) RETURN count(b) AS c", 1),
        ("MATCH (a) WHERE a.id = 3 OPTIONAL MATCH (a)-->(b) WHERE b.id > 0 RETURN count(b) > 0 AS c", False),
    ],
)
def test_earlier_optional_filter_does_not_lose_the_seed(engine, query, expected):
    g = _graph(_GRAPHS["matched"][1], engine, node_x=[0, 0, 0])
    assert _rows(g, query, engine) == [{"c": expected}]


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize(
    "query, column, expected",
    [
        ("MATCH (a {id: 1}) OPTIONAL MATCH (a) OPTIONAL MATCH (a)-->(b) RETURN count(b) > 0 AS present", "present", 1),
        ("MATCH (a) MATCH (a {id: 1}) OPTIONAL MATCH (a)-->(b) RETURN count(b) > 0 AS present", "present", 1),
        ("MATCH (a {id: 1}) OPTIONAL MATCH (a {x: 0}), (c {id: 2}) MATCH (a)-->(c) RETURN count(c) AS n", "n", 1),
        ("MATCH (a {id: 1}) OPTIONAL MATCH (a {x: 5}), (c {id: 2}) MATCH (a)-->(c) RETURN count(c) AS n", "n", 0),
        ("OPTIONAL MATCH (a) WHERE a.id = 1 OPTIONAL MATCH (a)-->(b) RETURN count(b) AS c", "c", 1),
        ("MATCH (a {id: 1}) OPTIONAL MATCH (b) WHERE b.id = 2 MATCH (a)-->(b) RETURN count(b) > 0 AS present", "present", 1),
        ("OPTIONAL MATCH (a) WHERE a.id = 3 OPTIONAL MATCH (a)-->(b) RETURN count(b) AS c", "c", 0),
        ("OPTIONAL MATCH (a) WHERE a.id = 99 OPTIONAL MATCH (a)-->(b) RETURN count(b) AS c", "c", 0),
        ("MATCH (a {id: 1}) OPTIONAL MATCH (b) WHERE b.id = 3 MATCH (a)-->(b) RETURN count(b) > 0 AS present", "present", 0),
        ("MATCH (a {id: 1}) OPTIONAL MATCH (c) WHERE a.x = 5 MATCH (a)-->(c) RETURN count(c) AS n", "n", 0),
        ("MATCH (a {id: 1}) OPTIONAL MATCH (c) WHERE a.x = 0 MATCH (a)-->(c) RETURN count(c) AS n", "n", 1),
        ("MATCH (a {id: 1}) OPTIONAL MATCH (c) WHERE c.id > a.id MATCH (a)-->(c) RETURN count(c) AS n", "n", 1),
    ],
)
def test_earlier_clauses_that_cannot_lose_a_seed_still_answer(engine, query, column, expected):
    g = _graph(_GRAPHS["matched"][1], engine, node_x=[0, 0, 0])
    assert [int(row[column]) for row in _rows(g, query, engine)] == [expected]


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("shape, expected", [("matched", 1), ("parallel", 2), ("dangling", 0), ("absent", 0)])
def test_leading_optional_match_counts_the_final_optional_alias(engine, shape, expected):
    seed, pairs = _GRAPHS[shape]
    g = _graph(pairs, engine)
    query = f"OPTIONAL MATCH (a {{id: {seed}}}) OPTIONAL MATCH (a)-->(b) RETURN count(b) AS c"
    assert [int(row["c"]) for row in _rows(g, query, engine)] == [expected]


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("shape, expected", [("matched", 4), ("parallel", 8)])
def test_variable_length_optional_arm_direct_aggregates(engine, shape, expected):
    g = _graph(_GRAPHS[shape][1], engine)
    query = "MATCH (a {id: 1}) OPTIONAL MATCH (a)-[*1..2]->(b) RETURN sum(b.id * $k) AS s"
    frame = g.gfql(query, engine=engine, params={"k": 2})._nodes
    rows = (frame.to_pandas() if hasattr(frame, "to_pandas") else frame).to_dict("records")
    assert [int(row["s"]) for row in rows] == [expected]
    with pytest.raises(GFQLValidationError, match=_REJECTED):
        g.gfql("MATCH (a {id: 2}) OPTIONAL MATCH (a)-[*1..2]->(b) RETURN count(a) AS c", engine=engine)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_required_final_match_after_an_optional_binding_still_answers(engine):
    g = _graph(_GRAPHS["matched"][1], engine)
    query = "MATCH (a {id: 1}) OPTIONAL MATCH (b {id: 2}) MATCH (a)-->(b) RETURN count(b) > 0 AS present"
    rows = _rows(g, query, engine)
    assert len(rows) == 1
    assert bool(rows[0]["present"]) is True


def test_null_literal_and_unparseable_aggregate_inputs():
    from graphistry.compute.gfql.cypher.optional_aggregate_guards import (
        _aggregate_input_survives_dropping_the_null_row as survives,
    )

    def unchanged(text: str) -> str:
        return text

    assert survives("null", set(), unchanged) is True
    assert survives("b.(", {"b"}, unchanged) is False
    assert survives("b.id", {"b"}, unchanged) is True
    assert survives("b.id", set(), unchanged) is False
    assert survives("b.xs[0]", {"b"}, unchanged) is True
    assert survives("b.xs[0..1]", {"b"}, unchanged) is True
    assert survives("1 IN b.xs", {"b"}, unchanged) is True
    assert survives("b.id IN a.xs", {"b"}, unchanged) is False
    assert survives("a.xs[b.id]", {"b"}, unchanged) is False
    assert survives("b.name CONTAINS 'x'", {"b"}, unchanged) is True
    assert survives("b.name ENDS WITH 'x'", {"b"}, unchanged) is True
    assert survives("b.id > 0 XOR true", {"b"}, unchanged) is True
    assert survives("b.id > 0 AND true", {"b"}, unchanged) is False
