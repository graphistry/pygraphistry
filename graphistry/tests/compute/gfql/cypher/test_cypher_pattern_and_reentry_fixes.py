"""NOT before a pattern predicate, aggregating WITH after OPTIONAL MATCH, pattern property values."""

import pandas as pd
import pytest

import graphistry
from graphistry.compute.exceptions import GFQLValidationError

ENGINES = ["pandas", "polars"]


def _require(engine):
    if engine == "polars":
        pytest.importorskip("polars")


def _records(g, query, engine, params=None):
    _require(engine)
    out = g.gfql(query, params=params, engine=engine)._nodes
    frame = out.to_pandas() if engine == "polars" else out
    return [{k: (None if pd.isna(v) else v) for k, v in row.items()} for row in frame.to_dict("records")]


def _answer_or_decline(g, query, engine):
    try:
        return _records(g, query, engine)
    except NotImplementedError:
        assert engine == "polars"
        pytest.skip("polars declines this shape")


def _ids(g, where, engine, params=None):
    rows = _records(g, f"MATCH (a) WHERE {where} RETURN a.id AS i", engine, params)
    return sorted(row["i"] for row in rows)


# ---- NOT before a pattern predicate. R: 1->4. S: 1->4, 2->4. So R={1}, S={1,2}.

def _typed():
    nodes = pd.DataFrame({"id": [1, 2, 3, 4]})
    edges = pd.DataFrame({"s": [1, 1, 2], "d": [4, 4, 4], "type": ["R", "S", "S"]})
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


# fail without the fix: NOT also covered the patterns after AND
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("where", [
    "NOT (a)-[:R]->() AND (a)-[:S]->()",
    "NOT (a)-[:R]->() AND (a)-[:S]->() AND (a)-->()",
])
def test_not_binds_to_one_pattern(where, engine):
    assert _ids(_typed(), where, engine) == [2]


# controls: answered correctly before the fix and must stay so
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("where,expected", [
    ("(a)-[:S]->() AND NOT (a)-[:R]->()", [2]),
    ("(a)-[:R]->() AND (a)-[:S]->()", [1]),
    ("NOT (a)-[:R]->() AND NOT (a)-[:S]->()", [3, 4]),
    ("NOT (a)-[:R]->() OR (a)-[:S]->()", [1, 2, 3, 4]),
])
def test_and_chains_unaffected(where, expected, engine):
    assert _ids(_typed(), where, engine) == expected


# chain 1->2->3: two-hop patterns in first and later position
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("where,expected", [
    ("(a)-->()-->()", [1]),
    ("(a)-->() AND (a)-->()-->()", [1]),
    ("NOT (a)-->()-->() AND (a)-->()", [2]),
])
def test_multi_hop_patterns(where, expected, engine):
    g = graphistry.nodes(pd.DataFrame({"id": [1, 2, 3]}), "id").edges(
        pd.DataFrame({"s": [1, 2], "d": [2, 3]}), "s", "d")
    _require(engine)
    if engine == "polars":
        with pytest.raises(NotImplementedError, match="semi_apply"):
            _ids(g, where, engine)
        return
    assert _ids(g, where, engine) == expected


# ---- aggregating WITH after OPTIONAL MATCH. 1->2, 1->3; 2 and 3 have no out-edges

BASE = "MATCH (a) OPTIONAL MATCH (a)-->(b) "


def _named():
    nodes = pd.DataFrame({"id": [1, 2, 3], "name": ["x", "y", "z"]})
    return graphistry.nodes(nodes, "id").edges(pd.DataFrame({"s": [1, 1], "d": [2, 3]}), "s", "d")


# fail without the fix: the unread grouping item was folded away and the answer changed
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("tail", [
    "WITH a.name AS n, count(b) AS c RETURN c",
    "WITH a.name AS n, count(b) AS c RETURN n",
    "WITH a, count(b) AS c RETURN c",
])
def test_unread_with_item_is_rejected(tail, engine):
    _require(engine)
    with pytest.raises(GFQLValidationError):
        _named().gfql(BASE + tail, engine=engine)


# controls: every WITH item is read, so these keep answering
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("tail,expected", [
    ("WITH a.name AS n, count(b) AS c RETURN n, c",
     [("x", 2), ("y", 0), ("z", 0)]),
    ("WITH a, count(b) AS c RETURN a.id AS i, c", [(1, 2), (2, 0), (3, 0)]),
])
def test_read_with_items_keep_answering(tail, expected, engine):
    rows = _answer_or_decline(_named(), BASE + tail, engine)
    assert sorted(tuple(row.values()) for row in rows) == expected


# ---- property values in pattern predicates. 1->2, 1->3, 2->1; num 5, 9, 5

def _numbered():
    nodes = pd.DataFrame({"id": [1, 2, 3], "num": [5, 9, 5]})
    edges = pd.DataFrame({"s": [1, 1, 2], "d": [2, 3, 1]})
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


# fail without the fix: the constraint was ignored
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("where", [
    "(a)-[]->({num: a.num})",
    "NOT (a)-[]->({num: a.num})",
    "(a)-[]->({num: 4 + 5})",
    "(a)-[]->({num: 9}) OR (a)-[]->({num: a.num})",
    "EXISTS { (a)-[]->({num: a.num}) }",
])
def test_expression_property_is_rejected(where, engine):
    _require(engine)
    with pytest.raises(GFQLValidationError):
        _ids(_numbered(), where, engine)


# controls: the only edge into a num=9 node starts at 1
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("where,params", [
    ("(a)-[]->({num: 9})", None),
    ("(a)-[]->({num: $k})", {"k": 9}),
])
def test_literal_and_parameter_properties_filter(where, params, engine):
    assert _ids(_numbered(), where, engine, params) == [1]


@pytest.mark.parametrize("tail,expected", [
    ("WITH a, count(b) AS c, count(*) AS t RETURN a.id AS i, c", [(1, 2), (2, 0), (3, 0)]),
    ("WITH a.name AS n, count(b) AS c, collect(b.name) AS l RETURN n, c", [("x", 2), ("y", 0), ("z", 0)]),
])
def test_unread_aggregate_still_folds(tail, expected):
    g = graphistry.nodes(pd.DataFrame({"id": [1, 2, 3], "name": ["x", "y", "z"]}), "id").edges(
        pd.DataFrame({"s": [1, 1], "d": [2, 3]}), "s", "d")
    assert [tuple(row.values()) for row in _records(g, BASE + tail, "pandas")] == expected


@pytest.mark.parametrize("tail", [
    "WITH a, count(b) AS c RETURN a.id AS i",
    "WITH a.name AS n, count(b) AS c RETURN c",
    "WITH a.name AS n, count(b) AS c RETURN n",
])
def test_unread_key_or_every_aggregate_is_still_rejected(tail):
    g = graphistry.nodes(pd.DataFrame({"id": [1, 2, 3], "name": ["x", "y", "z"]}), "id").edges(
        pd.DataFrame({"s": [1, 1], "d": [2, 3]}), "s", "d")
    with pytest.raises(GFQLValidationError):
        _records(g, BASE + tail, "pandas")


def _two_nodes():
    nodes = pd.DataFrame({"id": [1, 2], "name": ["x", "y"]})
    return graphistry.nodes(nodes, "id").edges(pd.DataFrame({"s": [1], "d": [2]}), "s", "d")


# Cypher groups by k and answers 1 and 0; folding k away would answer the single total 1
def test_unread_key_holding_aggregate_text_is_rejected():
    with pytest.raises(GFQLValidationError):
        _two_nodes().gfql(BASE + "WITH 'count(' + a.name AS k, count(b) AS c RETURN c", engine="pandas")


# no aggregate at all: the unread item may be dropped
def test_aggregate_text_alone_does_not_make_a_stage_aggregating():
    out = _two_nodes().gfql(BASE + "WITH 'count(' + a.name AS k, b.name AS m RETURN m", engine="pandas")._nodes
    assert [v for v in out["m"].tolist() if isinstance(v, str)] == ["y"]
    assert len(out) == 2 and out["m"].isna().sum() == 1


# control: a real aggregate with every item read
def test_control_read_key():
    out = _two_nodes().gfql(BASE + "WITH 'count(' + a.name AS k, count(b) AS c RETURN k, c", engine="pandas")._nodes
    assert sorted(zip(out["k"], out["c"])) == [("count(x", 1), ("count(y", 0)]
