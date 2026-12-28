"""Parameters named with any keyword of the grammar answer like a plain name (#3213)."""
import re

import pandas as pd
import pytest

import graphistry
from graphistry.compute.gfql.cypher import parser

# every case-insensitive literal of the grammar, plus the words the name terminal excludes
_EXCLUDED = re.search(r"\nNAME: /\(\?:\(\?!\(\?i:([A-Z|]+)\)", parser._GRAMMAR)
assert _EXCLUDED is not None, "the NAME terminal changed shape; update this test's word list"
KEYWORDS = sorted({word.lower() for word in re.findall(r'"([A-Za-z_]+)"i', parser._GRAMMAR)}
                  | {word.lower() for word in _EXCLUDED.group(1).split("|")})

POSITIONS = {  # name: (query with {p} for the parameter, rows with the value 2)
    "where": ("MATCH (n) WHERE n.score = ${p} RETURN n.id AS v ORDER BY v", [2, 3]),
    "skip": ("MATCH (n) RETURN n.id AS v ORDER BY v SKIP ${p}", [2, 3, 4]),
    "limit": ("MATCH (n) RETURN n.id AS v ORDER BY v LIMIT ${p}", [0, 1]),
    "in_list": ("MATCH (n) WHERE n.id IN [${p}, 3] RETURN n.id AS v ORDER BY v", [2, 3]),
    "property_map": ("MATCH (n {{score: ${p}}}) RETURN n.id AS v ORDER BY v", [2, 3]),
}


def graph(engine):
    nodes = pd.DataFrame({"id": [0, 1, 2, 3, 4], "score": [0, 1, 2, 2, 3]})
    edges = pd.DataFrame({"src": [0], "dst": [1]})
    if engine == "polars":
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


def rows(engine, position, name):
    query = POSITIONS[position][0].format(p=name)
    return graph(engine).gfql(query, params={name: 2}, engine=engine)._nodes["v"].to_list()


def test_the_word_list_holds_the_known_failures():
    assert {"limit", "skip", "match", "where", "return", "order", "by", "with", "in", "and", "end", "desc", "as",
            "null", "true"} <= set(KEYWORDS)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("position", sorted(POSITIONS))
def test_plain_name(engine, position):
    assert rows(engine, position, "p") == POSITIONS[position][1]


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("position", sorted(POSITIONS))
@pytest.mark.parametrize("name", KEYWORDS)
def test_keyword_name(engine, position, name):
    assert rows(engine, position, name) == POSITIONS[position][1]


@pytest.mark.parametrize("name", ["LIMIT", "Match", "NULL"])
def test_keyword_name_in_other_cases(name):
    assert rows("pandas", "limit", name) == [0, 1]


EXISTS = {  # a keyword-named parameter beside EXISTS { } must not be read as the clause keyword
    "inside": ("MATCH (n) WHERE exists {{ (n)-->({{score: ${p}}}) }} RETURN n.id AS v ORDER BY v", 1),
    "before": ("MATCH (n) WHERE n.score = ${p} AND exists {{ (n)-->() }} RETURN n.id AS v ORDER BY v", 0),
}


@pytest.mark.parametrize("position", sorted(EXISTS))
@pytest.mark.parametrize("name", ["match", "return", "where", "with", "unwind", "union", "call"])
def test_keyword_name_beside_exists(position, name):
    text, value = EXISTS[position]
    g = graph("pandas")
    want = g.gfql(text.format(p="p"), params={"p": value}, engine="pandas")._nodes["v"].to_list()
    assert want == [0]
    assert g.gfql(text.format(p=name), params={name: value}, engine="pandas")._nodes["v"].to_list() == want


def test_two_keyword_names_bind_by_name():
    g = graph("pandas")
    query = "MATCH (n) RETURN n.id AS v ORDER BY v SKIP $skip LIMIT $limit"
    assert g.gfql(query, params={"skip": 1, "limit": 2}, engine="pandas")._nodes["v"].to_list() == [1, 2]
    assert g.gfql(query, params={"limit": 1, "skip": 2}, engine="pandas")._nodes["v"].to_list() == [2]
