"""A WHERE between two nodes reads the same whichever end of the pattern its left side is on."""

import pandas as pd
import pytest

import graphistry
from graphistry.compute.ast import e_forward, e_reverse, n
from graphistry.compute.gfql.same_path_types import col, compare

ENGINES = ["pandas", "cudf"]
# 1 -> 2, 1 -> 3 with scores 1, 2, 1
STAR = (pd.DataFrame({"id": [1, 2, 3], "score": [1, 2, 1]}), pd.DataFrame({"s": [1, 1], "d": [2, 3]}))
# 1 -> 2 -> 3 with scores 1, 0, 2
LINE = (pd.DataFrame({"id": [1, 2, 3], "score": [1, 0, 2]}), pd.DataFrame({"s": [1, 2], "d": [2, 3]}))


def _graph(frames, engine):
    nodes, edges = frames
    if engine == "cudf":
        cudf = pytest.importorskip("cudf")
        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _rows(frames, query, engine):
    table = _graph(frames, engine).gfql(query, engine=engine)._nodes
    table = table.to_pandas() if engine == "cudf" else table
    return sorted(table[["x", "y"]].itertuples(index=False, name=None))


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("pattern", [
    "(a)-->(b), (a)-->(c)",
    "(c)<--(a)-->(b)",
    "(b)<--(a)-->(c)",
], ids=["comma", "left-side-last", "left-side-first"])
@pytest.mark.parametrize("op, expected", [
    (">", [(2, 3)]), (">=", [(2, 3)]), ("<", [(3, 2)]), ("<=", [(3, 2)]),
])
def test_two_branches(pattern, op, expected, engine):
    query = "MATCH %s WHERE b.score %s c.score RETURN b.id AS x, c.id AS y" % (pattern, op)
    assert _rows(STAR, query, engine) == expected


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("where, expected", [("c.score > a.score", [(1, 3)]), ("c.score < a.score", [])])
def test_two_ends_of_a_path(where, expected, engine):
    query = "MATCH (a)-->(m)-->(c) WHERE %s RETURN a.id AS x, c.id AS y" % where
    assert _rows(LINE, query, engine) == expected


# 1 -> 2 -> 3 and 1 -> 2 -> 4; x and y differ on every node, 1.y equals 3.x
TWO_PROPERTIES = (
    pd.DataFrame({"id": [1, 2, 3, 4], "x": [0, 9, 5, 7], "y": [5, 9, 1, 2]}),
    pd.DataFrame({"s": [1, 2, 2], "d": [2, 3, 4]}),
)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("where, expected", [
    ("c.x = a.y", [(1, 3)]),
    ("c.x <> a.y", [(1, 4)]),
    ("c.x > a.y", [(1, 4)]),
    ("c.x >= a.y", [(1, 3), (1, 4)]),
    ("c.x < a.y", []),
    ("c.x <= a.y", [(1, 3)]),
    ("a.y < c.x", [(1, 4)]),
    ("c.x >= a.y AND a.x < c.y", [(1, 3), (1, 4)]),
])
def test_two_properties_and_ties(where, expected, engine):
    query = "MATCH (a)-->(m)-->(c) WHERE %s RETURN a.id AS x, c.id AS y" % where
    assert _rows(TWO_PROPERTIES, query, engine) == expected


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("name, value", [
    ("GRAPHISTRY_NON_ADJ_WHERE_DOMAIN_SEMIJOIN", "1"),
    ("GRAPHISTRY_NON_ADJ_WHERE_MODE", "prefilter"),
])
@pytest.mark.parametrize("where, expected", [
    ("c.x = a.y", [(1, 3)]),
    ("c.x <> a.y", [(1, 4)]),
    ("c.x > a.y", [(1, 4)]),
    ("c.x < a.y", []),
    ("c.x <= a.y", [(1, 3)]),
])
def test_each_pruning_route(where, expected, name, value, engine, monkeypatch):
    monkeypatch.setenv(name, value)
    query = "MATCH (a)-->(m)-->(c) WHERE %s RETURN a.id AS x, c.id AS y" % where
    assert _rows(TWO_PROPERTIES, query, engine) == expected


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("where, expected", [("c.x < a.y", [(1, 3)]), ("c.x > a.y", [])])
def test_prefilter_with_one_start_and_one_end(where, expected, engine, monkeypatch):
    monkeypatch.setenv("GRAPHISTRY_NON_ADJ_WHERE_MODE", "prefilter")
    path = (
        pd.DataFrame({"id": [1, 2, 3], "x": [0, 9, 1], "y": [5, 9, 1]}),
        pd.DataFrame({"s": [1, 2], "d": [2, 3]}),
    )
    query = "MATCH (a)-->(m)-->(c) WHERE %s RETURN a.id AS x, c.id AS y" % where
    assert _rows(path, query, engine) == expected


@pytest.mark.parametrize("engine", ENGINES)
def test_property_map_reading_an_earlier_node(engine):
    query = "MATCH (a)-->(m)-->(c {x: a.y}) RETURN a.id AS x, c.id AS y"
    assert _rows(TWO_PROPERTIES, query, engine) == [(1, 3)]


# the native chain reaches the same pruning with no Cypher lowering in between
@pytest.mark.parametrize("engine", ENGINES)
def test_native_chain_with_the_left_side_last(engine):
    ops = [n(name="c"), e_reverse(), n(name="a"), e_forward(), n(name="b")]
    out = _graph(STAR, engine).gfql(ops, where=[compare(col("b", "score"), ">", col("c", "score"))], engine=engine)
    nodes, edges = (f.to_pandas() if engine == "cudf" else f for f in (out._nodes, out._edges))
    assert sorted(nodes["id"]) == [1, 2, 3]
    assert sorted(zip(edges["s"], edges["d"])) == [(1, 2), (1, 3)]


def test_polars_still_declines_this_where():
    pl = pytest.importorskip("polars")
    g = graphistry.nodes(pl.from_pandas(STAR[0]), "id").edges(pl.from_pandas(STAR[1]), "s", "d")
    with pytest.raises(NotImplementedError):
        g.gfql("MATCH (a)-->(b), (a)-->(c) WHERE b.score > c.score RETURN b.id AS x, c.id AS y", engine="polars")
