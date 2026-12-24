"""Prebuilt grammar tables: never stale, parse as a fresh build does, and never needed for a parser to work."""
from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import pytest

lark = pytest.importorskip("lark")

from graphistry.compute.gfql import expr_parser, grammar_tables  # noqa: E402
from graphistry.compute.gfql.cypher import parser as cypher_parser  # noqa: E402
from graphistry.compute.gfql.grammar_tables.__main__ import generate  # noqa: E402

PARSERS = {
    "query": (cypher_parser._GRAMMAR, cypher_parser.PARSER_OPTIONS["query"], cypher_parser._parser_lalr),
    "pattern": (cypher_parser._GRAMMAR, cypher_parser.PARSER_OPTIONS["pattern"], cypher_parser._pattern_parser),
    "where_chain": (cypher_parser._GRAMMAR, cypher_parser.PARSER_OPTIONS["where_chain"],
                    cypher_parser._where_predicate_chain_parser),
    "expr": (expr_parser._GRAMMAR, expr_parser.PARSER_OPTIONS["expr"], expr_parser._parser),
}
CORPUS = {
    "query": ["MATCH (n) RETURN n", "MATCH (a:Person {id: 1})-[r:KNOWS*1..3]->(b) WHERE b.age > 30 AND (a)-->(b) "
              "RETURN b.name AS name ORDER BY name DESC SKIP 1 LIMIT 5",
              "CALL graphistry.degree.write()", "MATCH p = shortestPath((a)-[*]->(b)) RETURN length(p)",
              "OPTIONAL MATCH (n)-[e]->(m) WITH n, count(m) AS c RETURN n, c UNION MATCH (n) RETURN n, 0 AS c"],
    "pattern": ["(a)-[:R]->(b)", "(n:Label {k: 'v'})<-[*2..]-()"],
    "where_chain": ["a.x > 1", "a.x > 1 AND b.name STARTS WITH 'z' AND c.y IS NOT NULL"],
    "expr": ["1 + 2 * x", "a.name STARTS WITH 'x' AND NOT b IN [1, 2]", "CASE WHEN n > 0 THEN 'p' ELSE 'm' END"],
}
STALE = "run `python -m graphistry.compute.gfql.grammar_tables` and commit the result"


def table(name):
    return importlib.import_module(f"graphistry.compute.gfql.grammar_tables.{name}")


def positions(node):
    """A parse tree with every position, which tree equality alone does not compare."""
    if isinstance(node, lark.Tree):
        meta = node.meta
        span = None if meta.empty else (meta.start_pos, meta.end_pos)
        return (str(node.data), span, [positions(child) for child in node.children])
    if isinstance(node, lark.Token):
        return (node.type, str(node), node.start_pos, node.end_pos)
    return node


@pytest.fixture
def loads(monkeypatch):
    calls = []
    original = lark.Lark.load
    monkeypatch.setattr(lark.Lark, "load", lambda stream: calls.append(1) or original(stream))
    return calls


@pytest.mark.parametrize("name", list(PARSERS))
def test_the_shipped_table_was_built_from_the_current_grammar(name):
    grammar, options, _ = PARSERS[name]
    assert table(name).GRAMMAR_SHA256 == grammar_tables.grammar_digest(grammar, options), f"{name}: {STALE}"


@pytest.mark.parametrize("name", list(PARSERS))
def test_the_loaded_parser_parses_as_a_fresh_build_does(name, loads):
    if lark.__version__ != table(name).LARK_VERSION:
        pytest.skip(f"the table was built by lark {table(name).LARK_VERSION}; another version builds the grammar itself")
    grammar, options, cached = PARSERS[name]

    loaded = cached.__wrapped__()
    built = lark.Lark(grammar, parser="lalr", **options)

    assert loads == [1], "the parser did not come from its table"
    for text in CORPUS[name]:
        assert positions(loaded.parse(text)) == positions(built.parse(text)), text
    for text in ("MATCH (", "1 +", ")("):
        for one in (loaded, built):
            with pytest.raises(lark.exceptions.LarkError):
                one.parse(text)


@pytest.mark.parametrize("name", list(PARSERS))
def test_another_lark_version_builds_from_the_grammar(name, loads, monkeypatch):
    monkeypatch.setattr(lark, "__version__", "0.0.0")
    grammar, options, _ = PARSERS[name]

    parser = grammar_tables.load_or_build(name, grammar, options)

    assert loads == [] and parser.parse(CORPUS[name][0]) is not None


def test_a_changed_grammar_is_built_not_loaded(loads):
    grammar, options, _ = PARSERS["expr"]
    changed = grammar + "\n// a change\n"

    parser = grammar_tables.load_or_build("expr", changed, options)

    assert loads == [] and parser.parse("1 + 2") is not None


def test_a_broken_table_is_built_not_loaded(monkeypatch):
    grammar, options, _ = PARSERS["expr"]
    broken = types.ModuleType("broken")
    broken.LARK_VERSION, broken.TABLE = lark.__version__, {"data": {}, "memo": {}}
    broken.GRAMMAR_SHA256 = grammar_tables.grammar_digest(grammar, options)
    monkeypatch.setitem(sys.modules, "graphistry.compute.gfql.grammar_tables.expr", broken)

    assert grammar_tables.load_or_build("expr", grammar, options).parse("1 + 2") is not None


def test_the_generator_writes_each_table_once_and_leaves_a_current_one_alone(tmp_path: Path):
    assert sorted(generate(tmp_path)) == sorted(PARSERS)
    written = {name: (tmp_path / f"{name}.py").read_bytes() for name in PARSERS}

    assert generate(tmp_path) == []

    for name, (grammar, options, _) in PARSERS.items():
        assert (tmp_path / f"{name}.py").read_bytes() == written[name]
        namespace: dict = {}
        exec(compile(written[name], name, "exec"), namespace)
        assert namespace["GRAMMAR_SHA256"] == grammar_tables.grammar_digest(grammar, options)
    (tmp_path / "expr.py").write_text("LARK_VERSION = 'old'\n")
    assert generate(tmp_path) == ["expr"]
