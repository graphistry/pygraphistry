"""Prebuilt grammar tables: never stale, parse as a fresh build does, and never needed for a parser to work."""
from __future__ import annotations

import importlib
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

lark = pytest.importorskip("lark")
from lark.parsers.lalr_analysis import Shift  # noqa: E402

from graphistry.compute.gfql import expr_parser, grammar_tables  # noqa: E402
from graphistry.compute.gfql.cypher import parser as cypher_parser  # noqa: E402
from graphistry.compute.gfql.grammar_tables import TABLE_LARK_VERSION  # noqa: E402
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
INVALID = ["MATCH (", "1 +", ")(", "MATCH (n) RETURN", "a.x > ", "(a)-[", "@", "MATCH (n)\nRETURN n n", "1 +\n*"]


def table(name):
    return importlib.import_module(f"graphistry.compute.gfql.grammar_tables.{name}")


def require_table_lark():
    """A lane that cannot use the tables says so: CI lanes resolve current releases, so there a new lark fails."""
    if lark.__version__ == TABLE_LARK_VERSION:
        return
    message = (f"lark {lark.__version__} is installed and the grammar tables are built with {TABLE_LARK_VERSION}, so "
               f"no table is used: set TABLE_LARK_VERSION to this version and regenerate, or pin lark=={TABLE_LARK_VERSION}")
    if os.environ.get("CI") == "true":
        pytest.fail(message)
    pytest.skip(message)


def automaton(parser):
    """All that decides how a parser reads text, free of lark's arbitrary state numbering: the terminals with their
    priorities, and every state's actions, with states numbered by a walk from the start."""
    states_by_id = parser.parser.parser._parse_table
    (start, first), = states_by_id.start_states.items()
    number, walk, states = {first: 0}, [first], []
    for state in walk:  # grows as it is walked
        row = {}
        for token, (action, argument) in sorted(states_by_id.states[state].items()):
            if action is Shift:
                if argument not in number:
                    number[argument] = len(number)
                    walk.append(argument)
                row[token] = ("shift", number[argument])
            else:
                row[token] = ("reduce", argument.serialize())
        states.append(row)
    terminals = sorted((terminal.serialize() for terminal in parser.terminals), key=lambda item: item["name"])
    for terminal in terminals:  # Python's own bound for an unbounded pattern, smaller on older versions
        terminal["pattern"].pop("_width", None)
    return terminals, sorted(parser.lexer_conf.ignore), states, number[states_by_id.end_states[start]]


def positions(node):
    """A parse tree with every position, which tree equality alone does not compare."""
    if isinstance(node, lark.Tree):
        meta = node.meta
        span = None if meta.empty else (meta.line, meta.column, meta.end_line, meta.end_column, meta.start_pos, meta.end_pos)
        return (str(node.data), span, [positions(child) for child in node.children])
    if isinstance(node, lark.Token):
        return (node.type, str(node), node.line, node.column, node.end_line, node.end_column, node.start_pos, node.end_pos)
    return node


def failure(parser, text):
    with pytest.raises(lark.exceptions.UnexpectedInput) as caught:
        parser.parse(text)
    error = caught.value
    expected = error.allowed if isinstance(error, lark.exceptions.UnexpectedCharacters) else error.expected
    return type(error), error.line, error.column, sorted(expected or [])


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
    assert table(name).LARK_VERSION == TABLE_LARK_VERSION, f"{name}: {STALE}"


@pytest.mark.parametrize("name", list(PARSERS))
def test_the_loaded_parser_is_the_parser_a_fresh_build_gives(name, loads):
    require_table_lark()
    grammar, options, cached = PARSERS[name]

    loaded = cached.__wrapped__()
    built = lark.Lark(grammar, parser="lalr", **options)

    assert loads == [1], "the parser did not come from its table"
    assert f"graphistry.compute.gfql.grammar_tables.{name}" not in sys.modules, "the table literal is still held"
    assert automaton(loaded) == automaton(built)
    for text in CORPUS[name]:
        assert positions(loaded.parse(text)) == positions(built.parse(text)), text
    for text in INVALID:
        assert failure(loaded, text) == failure(built, text), text


@pytest.mark.parametrize("ci, outcome", [("true", pytest.fail.Exception), ("", pytest.skip.Exception)])
def test_an_unexpected_lark_fails_in_ci_and_skips_elsewhere(ci, outcome, monkeypatch):
    monkeypatch.setattr(lark, "__version__", "0.0.0")
    monkeypatch.setenv("CI", ci)

    with pytest.raises(outcome, match="set TABLE_LARK_VERSION"):
        require_table_lark()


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


def test_the_generator_leaves_a_current_table_alone_and_rewrites_any_other(tmp_path: Path):
    require_table_lark()
    assert sorted(generate(tmp_path)) == sorted(PARSERS)
    written = {name: (tmp_path / f"{name}.py").read_bytes() for name in PARSERS}

    assert generate(tmp_path) == []
    if sys.version_info >= (3, 12, 1):  # older versions write another pattern width
        for name in PARSERS:
            shipped = Path(grammar_tables.__file__).with_name(f"{name}.py").read_text(encoding="utf-8")
            current = written[name].decode("utf-8") == shipped  # a bool: pytest would diff both files
            assert current, f"{name}: {STALE}"

    for name, (grammar, options, _) in PARSERS.items():
        namespace: dict = {}
        exec(compile(written[name], name, "exec"), namespace)
        assert namespace["GRAMMAR_SHA256"] == grammar_tables.grammar_digest(grammar, options)
    # a current header over a damaged body, as a bad merge or a hand edit leaves it
    (tmp_path / "expr.py").write_bytes(written["expr"].replace(b"TABLE: dict = ", b"TABLE: dict = {} or "))
    assert generate(tmp_path) == ["expr"]
    assert (tmp_path / "expr.py").read_bytes() == written["expr"]


def test_two_runs_of_the_generator_give_the_same_bytes(tmp_path: Path):
    require_table_lark()
    root = Path(grammar_tables.__file__).resolve().parents[4]
    for seed in ("1", "2"):  # lark numbers by set iteration order, which the hash seed decides
        (tmp_path / seed).mkdir()
        subprocess.run([sys.executable, "-m", "graphistry.compute.gfql.grammar_tables", str(tmp_path / seed)],
                       check=True, cwd=root, env={**os.environ, "PYTHONHASHSEED": seed})

    for name in PARSERS:
        assert (tmp_path / "1" / f"{name}.py").read_bytes() == (tmp_path / "2" / f"{name}.py").read_bytes(), name


def test_the_generator_refuses_another_lark(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(lark, "__version__", "0.0.0")

    with pytest.raises(SystemExit, match=f"pip install lark=={TABLE_LARK_VERSION}"):
        generate(tmp_path)

    assert list(tmp_path.iterdir()) == []
