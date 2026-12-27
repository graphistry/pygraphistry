import os
import stat
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from graphistry.compute.gfql import expr_parser, parser_cache
from graphistry.compute.gfql.cypher import parser as cypher_parser

lark = pytest.importorskip("lark")

NOT_WIN = pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission semantics")
NOT_ROOT = pytest.mark.skipif(sys.platform != "win32" and os.getuid() == 0, reason="root ignores modes")

GRAMMAR = 'start: "a"+'
OPTIONS = {"maybe_placeholders": False}


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    path = tmp_path / "cache"
    monkeypatch.setenv("GRAPHISTRY_GFQL_PARSER_CACHE_DIR", str(path))
    monkeypatch.delenv("GRAPHISTRY_GFQL_PARSER_CACHE", raising=False)
    return path


def _build(grammar=GRAMMAR, version=None):
    return parser_cache.build_lalr(
        lark.Lark,
        version if version is not None else lark.__version__,
        grammar,
        "start",
        OPTIONS,
    )


def _files(path):
    return sorted(p.name for p in path.iterdir()) if path.is_dir() else []


@NOT_WIN
def test_first_build_writes_one_private_entry(cache_dir):
    _build().parse("aa")
    files = _files(cache_dir)
    assert len(files) == 1
    assert stat.S_IMODE(os.lstat(cache_dir).st_mode) & 0o077 == 0
    assert stat.S_IMODE(os.lstat(cache_dir / files[0]).st_mode) & 0o077 == 0


def test_second_build_reuses_the_entry_without_rebuilding(cache_dir, monkeypatch):
    _build()
    before = _files(cache_dir)
    orig_init = lark.Lark.__init__

    def _forbid_rebuild(*args, **kwargs):
        raise AssertionError("cache hit should load via Lark.load, not rebuild")

    monkeypatch.setattr(lark.Lark, "__init__", _forbid_rebuild)
    try:
        _build().parse("a")
    finally:
        monkeypatch.setattr(lark.Lark, "__init__", orig_init)
    assert _files(cache_dir) == before


@pytest.mark.parametrize("damage", [b"", b"not a cache", None])
def test_damaged_entry_still_parses(cache_dir, damage):
    _build()
    entry = cache_dir / _files(cache_dir)[0]
    entry.write_bytes(entry.read_bytes()[:20] if damage is None else damage)
    _build().parse("aa")


@NOT_WIN
@NOT_ROOT
def test_read_only_directory_falls_back(cache_dir):
    cache_dir.mkdir(mode=0o700)
    cache_dir.chmod(0o500)
    try:
        _build().parse("a")
        assert _files(cache_dir) == []
    finally:
        cache_dir.chmod(0o700)


@NOT_WIN
@pytest.mark.parametrize("mode", [0o777, 0o770, 0o755])
def test_open_directory_is_refused_and_not_repaired(cache_dir, mode):
    cache_dir.mkdir()
    cache_dir.chmod(mode)
    _build().parse("a")
    assert _files(cache_dir) == []
    assert stat.S_IMODE(os.lstat(cache_dir).st_mode) == mode


@NOT_WIN
def test_symlinked_directory_is_refused(cache_dir, tmp_path):
    target = tmp_path / "elsewhere"
    target.mkdir(mode=0o700)
    cache_dir.symlink_to(target)
    _build().parse("a")
    assert _files(target) == []


@NOT_WIN
def test_writable_parent_is_refused(cache_dir, tmp_path):
    tmp_path.chmod(0o777)  # no sticky bit: anyone could swap the cache directory
    try:
        _build().parse("a")
        assert not cache_dir.exists()
        assert _files(cache_dir) == []
    finally:
        tmp_path.chmod(0o700)


@NOT_WIN
def test_symlinked_entry_is_never_loaded(cache_dir, tmp_path):
    _build()
    entry = cache_dir / _files(cache_dir)[0]
    planted = tmp_path / "planted"
    planted.write_bytes(b"attacker controlled")
    entry.unlink()
    entry.symlink_to(planted)
    _build().parse("a")
    assert planted.read_bytes() == b"attacker controlled"


def test_grammar_change_uses_a_new_entry(cache_dir):
    _build()
    _build('start: "a"+ "b"?').parse("ab")
    assert len(_files(cache_dir)) == 2


def test_lark_version_change_uses_a_new_entry(cache_dir):
    _build(version="0.0.0")
    _build(version="0.0.1")
    assert len(_files(cache_dir)) == 2


@pytest.mark.parametrize("value", ["0", "false", "off", " OFF "])
def test_switch_disables_all_disk_access(cache_dir, monkeypatch, value):
    monkeypatch.setenv("GRAPHISTRY_GFQL_PARSER_CACHE", value)
    _build().parse("a")
    assert not cache_dir.exists()


def test_relative_override_dir_disables_disk_access(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GRAPHISTRY_GFQL_PARSER_CACHE_DIR", "relative-cache")
    monkeypatch.delenv("GRAPHISTRY_GFQL_PARSER_CACHE", raising=False)
    _build().parse("a")
    assert not (tmp_path / "relative-cache").exists()


def test_concurrent_first_use_leaves_one_entry_and_no_temporaries(cache_dir):
    with ThreadPoolExecutor(8) as pool:
        parsers = list(pool.map(lambda _: _build(), range(32)))
    for parser in parsers:
        parser.parse("aa")
    assert [n.endswith(".lark") for n in _files(cache_dir)] == [True]


def test_grammar_errors_are_not_swallowed(cache_dir):
    with pytest.raises(lark.exceptions.GrammarError):
        _build("start: undefined_rule")


def test_cypher_and_expr_parsers_populate_and_reuse_cache(cache_dir):
    cypher_parser._parser_lalr.cache_clear()
    cypher_parser._pattern_parser.cache_clear()
    cypher_parser._where_predicate_chain_parser.cache_clear()
    expr_parser._parser.cache_clear()

    q = "MATCH (a:Person)-[r:KNOWS]->(b) WHERE a.age > 21 AND exists((a)-[:LIKES]->(b)) RETURN a.id, b.id"
    ast_cold = cypher_parser.parse_cypher(q)
    expr_cold = expr_parser.parse_expr("a + b * 2")
    files_after_cold = _files(cache_dir)
    assert len(files_after_cold) >= 3

    cypher_parser._parser_lalr.cache_clear()
    cypher_parser._pattern_parser.cache_clear()
    cypher_parser._where_predicate_chain_parser.cache_clear()
    expr_parser._parser.cache_clear()

    ast_warm = cypher_parser.parse_cypher(q)
    expr_warm = expr_parser.parse_expr("a + b * 2")
    assert ast_warm == ast_cold
    assert expr_warm == expr_cold
    assert _files(cache_dir) == files_after_cold


@pytest.mark.parametrize("component", ["package", "implementation", "python", "format", "options"])
def test_cache_identity(cache_dir, monkeypatch, component):
    import graphistry

    _build().parse("aa")
    if component == "package":
        monkeypatch.setattr(graphistry, "__version__", "999.1")
    elif component == "implementation":
        monkeypatch.setattr(sys, "implementation", type("Runtime", (), {"name": "another"})())
    elif component == "python":
        monkeypatch.setattr(sys, "version_info", (3, 12, 999, "final", 0))
    elif component == "format":
        monkeypatch.setattr(parser_cache, "_CACHE_FORMAT", 999, raising=False)
    else:
        monkeypatch.setitem(OPTIONS, "maybe_placeholders", True)
    _build().parse("aa")
    assert len(_files(cache_dir)) == 2


@NOT_WIN
def test_new_parent_is_private_under_group_umask(cache_dir, monkeypatch):
    path = cache_dir / "gfql"
    monkeypatch.setenv("GRAPHISTRY_GFQL_PARSER_CACHE_DIR", str(path))
    previous = os.umask(0o002)
    try:
        _build().parse("aa")
    finally:
        os.umask(previous)
    assert len(_files(path)) == 1
    assert stat.S_IMODE(cache_dir.stat().st_mode) == 0o700
