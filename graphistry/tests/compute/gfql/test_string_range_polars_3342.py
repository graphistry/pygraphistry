"""String ranges ``s[start..stop]`` (#3342): a GFQL extension, native on Polars for literal bounds.

Neo4j only ranges over lists. GFQL also ranges over strings with Python ``s[start:stop]``
semantics: half-open, negative bounds count from the end, and both bounds clip to the string.
"""
import pandas as pd
import pytest

import graphistry

pl = pytest.importorskip("polars")

IDS = [1, 2, 3, 4, 5, 6]
TEXT = ["hello", "λ", "aßδ", "", None, "a𝄞b"]
BOUNDS = [-6, -2, -1, 0, 1, 2, 6, None]
POLARS_ROUTES = ["polars", "polars-lazy"]


def _rows(query, route, monkeypatch):
    nodes = pd.DataFrame({"id": IDS, "s": TEXT, "xs": [[1, 2, 3]] * 6})
    edges = pd.DataFrame({"src": [1], "dst": [2]})
    if route == "pandas":
        out = graphistry.nodes(nodes, "id").edges(edges, "src", "dst").gfql(query, engine="pandas")._nodes
        return list(out.astype(object).where(out.notna(), None).itertuples(index=False, name=None))
    frames = [pl.from_pandas(df) for df in (nodes, edges)]
    if route == "polars-lazy":
        frames = [df.lazy() for df in frames]
    g = graphistry.nodes(frames[0], "id").edges(frames[1], "src", "dst")

    def no_pandas(*args, **kwargs):
        raise AssertionError(f"{route} converted a frame to pandas")

    with monkeypatch.context() as patch:
        patch.setattr(pl.DataFrame, "to_pandas", no_pandas)
        out = g.gfql(query, engine="polars")._nodes
    assert isinstance(out, (pl.DataFrame, pl.LazyFrame))
    return out.lazy().collect().rows()


def _returned(expr, route, monkeypatch):
    rows = _rows(f"MATCH (n) RETURN n.id AS id, {expr} AS v ORDER BY id", route, monkeypatch)
    assert [row[0] for row in rows] == IDS
    return [row[1] for row in rows]


def _range(start, stop):
    return f"n.s[{'' if start is None else start}..{'' if stop is None else stop}]"


@pytest.mark.parametrize("expr,expected", [
    ("n.s[-2..]", ["lo", "λ", "ßδ", "", None, "𝄞b"]),
    ("n.s[..-1]", ["hell", "", "aß", "", None, "a𝄞"]),
    ("n.s[-2..-1]", ["l", "", "ß", "", None, "𝄞"]),
    ("n.s[1..9]", ["ello", "", "ßδ", "", None, "𝄞b"]),
    ("n.s[3..1]", ["", "", "", "", None, ""]),
])
@pytest.mark.parametrize("route", ["pandas"] + POLARS_ROUTES)
def test_string_range(expr, expected, route, monkeypatch):
    assert _returned(expr, route, monkeypatch) == expected


@pytest.mark.parametrize("route", POLARS_ROUTES)
@pytest.mark.parametrize("stop", BOUNDS)
@pytest.mark.parametrize("start", BOUNDS)
def test_polars_matches_python_slices(start, stop, route, monkeypatch):
    expected = [None if s is None else s[start:stop] for s in TEXT]
    assert _returned(_range(start, stop), route, monkeypatch) == expected


@pytest.mark.parametrize("route", ["pandas"] + POLARS_ROUTES)
def test_string_range_filter(route, monkeypatch):
    rows = _rows("MATCH (n) WHERE n.s[-2..] = 'lo' RETURN n.id AS id", route, monkeypatch)
    assert rows == [(1,)]


@pytest.mark.parametrize("route", POLARS_ROUTES)
def test_polars_declines_list_and_dynamic_ranges(route, monkeypatch):
    for expr in ("n.xs[1..]", "n.s[n.id..]"):
        with pytest.raises(NotImplementedError):
            _returned(expr, route, monkeypatch)
