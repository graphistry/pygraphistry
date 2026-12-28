"""``MATCH DIFFERENT RELATIONSHIPS`` is Cypher 25's explicit default match mode (#3262)."""

import pandas as pd
import pytest

import graphistry
from graphistry.compute.exceptions import GFQLSyntaxError, GFQLValidationError


ENGINES = ["pandas", "polars", "polars-lazy"]


def _graph(engine: str, src, dst):
    nodes = pd.DataFrame({"id": [1, 2, 3]})
    edges = pd.DataFrame({"src": src, "dst": dst})
    if engine != "pandas":
        pl = pytest.importorskip("polars")
        nodes_pl, edges_pl = pl.from_pandas(nodes), pl.from_pandas(edges)
        if engine == "polars-lazy":
            nodes_pl, edges_pl = nodes_pl.lazy(), edges_pl.lazy()
        return graphistry.nodes(nodes_pl, "id").edges(edges_pl, "src", "dst")
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


def _rows(g, query, engine):
    out = g.gfql(query, engine="pandas" if engine == "pandas" else "polars")._nodes
    if hasattr(out, "collect"):
        out = out.collect()
    if hasattr(out, "to_pandas"):
        out = out.to_pandas()
    return sorted(out["id"].tolist())


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("src,dst,expected", [
    ([1], [2], []),  # one edge cannot be used twice
    ([1, 1], [2, 2], [1, 1]),  # two parallel edges: one row per ordering
])
def test_explicit_mode_matches_the_issue_example(engine, src, dst, expected):
    g = _graph(engine, src, dst)
    query = "MATCH DIFFERENT RELATIONSHIPS (a)-[r]->(b)<-[s]-(c) RETURN c.id AS id"
    assert _rows(g, query, engine) == expected


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("pattern", [
    "MATCH {mode}(a)-[r]->(b)<-[s]-(c) RETURN c.id AS id",
    "MATCH {mode}(a)-[*1..2]->(b) RETURN b.id AS id",
    "MATCH (a) MATCH {mode}(a)-[r]->(b) RETURN b.id AS id",
    "MATCH (a) WITH a MATCH {mode}(a)-[r]->(b) RETURN b.id AS id",
    "MATCH {mode}p = (a)-[r]->(b) RETURN b.id AS id",
    "OPTIONAL MATCH {mode}(a)-[r]->(b) RETURN b.id AS id",
    "match {lower}(a)-[r]->(b) return b.id as id",
])
@pytest.mark.parametrize("src,dst", [([1], [2]), ([1, 1, 2], [2, 2, 3])])
def test_explicit_mode_equals_implicit_mode(engine, pattern, src, dst):
    g = _graph(engine, src, dst)
    explicit = pattern.format(mode="DIFFERENT RELATIONSHIPS ", lower="different relationships ")
    implicit = pattern.format(mode="", lower="")
    assert _rows(g, explicit, engine) == _rows(g, implicit, engine)


@pytest.mark.parametrize("query", [
    "MATCH different = (a)-[r]->(b) RETURN b.id AS id",
    "MATCH DIFFERENT RELATIONSHIPS different = (a)-[r]->(b) RETURN b.id AS id",
    "MATCH differential = (a)-[r]->(b) RETURN b.id AS id",
    "MATCH (different)-[r]->(b) RETURN b.id AS id",
])
def test_different_stays_a_valid_identifier(query):
    assert _rows(_graph("pandas", [1], [2]), query, "pandas") == [2]


@pytest.mark.parametrize("query", [
    "MATCH DIFFERENT (a) RETURN a.id AS id",
    "MATCH RELATIONSHIPS (a) RETURN a.id AS id",
    "MATCH DIFFERENT RELATIONSHIPS RETURN 1",
    "MATCH DIFFERENT RELATIONSHIPS DIFFERENT RELATIONSHIPS (a) RETURN a.id AS id",
    "MATCH (a), DIFFERENT RELATIONSHIPS (b) RETURN a.id AS id",
    "MATCH RELATIONSHIPS DIFFERENT (a) RETURN a.id AS id",
    "MATCH DIFFERENT EDGES (a) RETURN a.id AS id",
])
def test_malformed_match_mode_is_a_syntax_error(query):
    with pytest.raises(GFQLSyntaxError):
        _graph("pandas", [1], [2]).gfql(query)


def test_repeatable_elements_is_reported_as_unsupported():
    with pytest.raises(GFQLValidationError, match="REPEATABLE ELEMENTS is not yet supported"):
        _graph("pandas", [1], [2]).gfql("MATCH REPEATABLE ELEMENTS (a)-[r]->(b) RETURN b.id AS id")
