"""String functions and operators across GFQL engines (#3303, inventory for #3263).

Expected values are written by hand from the Neo4j Cypher manual and the openCypher TCK
(``tck/features/expressions/string``), never copied from another engine. Each expression is
in exactly one group:

  ANSWERED     every engine returns the expected rows
  FILTERED     the same, for expressions in ``WHERE``
  PANDAS_ONLY  pandas answers; Polars declines with ``NotImplementedError``
  UNSUPPORTED  no engine answers; the exact error is checked

A wrong answer is a strict xfail. ``=~`` in ``RETURN`` is left to #2992. The cuDF and
polars-gpu cases need their GPU lanes and have not been run yet.
"""
import pandas as pd
import pytest

import graphistry
from graphistry.compute.exceptions import (
    GFQLCallExecutionError, GFQLSyntaxError, GFQLTypeError,
)
from graphistry.tests.gpu_lanes import POLARS_GPU_LANE, skip_unless_cudf

pl = pytest.importorskip("polars")

# "pandas" uses the default text dtype: object before pandas 3, Arrow-backed str since.
PANDAS_ROUTES = ["pandas", "pandas-object", "cudf"]
POLARS_ROUTES = ["polars", "polars-lazy", "polars-gpu"]
ROUTES = PANDAS_ROUTES + POLARS_ROUTES

IDS = [1, 2, 3, 4, 5, 6]
TEXT = ["ß", "ss", "ΟΔΟΣ", "a.b", "", None]
PART = ["s", "S", "Δ", ".", "", None]
NODES = pd.DataFrame({"id": IDS, "s": TEXT, "p": PART, "k": IDS})
EDGES = pd.DataFrame({"src": [1], "dst": [2]})


def _frame(pdf, route):
    if route == "cudf":
        import cudf
        return cudf.from_pandas(pdf)
    if route in POLARS_ROUTES:
        frame = pl.from_pandas(pdf)
        return frame.lazy() if route == "polars-lazy" else frame
    if route == "pandas-object":
        return pdf.astype({"s": object, "p": object}) if "s" in pdf else pdf
    return pdf


def _require_route(route):
    if route == "cudf":
        skip_unless_cudf()
    if route == "polars-gpu" and not POLARS_GPU_LANE:
        pytest.skip("polars-gpu lane off: set TEST_POLARS_GPU=1")


def _rows(query, route, monkeypatch):
    """Run ``query`` and return its rows, checking that the requested engine served it."""
    _require_route(route)
    g = graphistry.nodes(_frame(NODES, route), "id").edges(_frame(EDGES, route), "src", "dst")
    engine = {"pandas-object": "pandas", "polars-lazy": "polars"}.get(route, route)
    if route not in POLARS_ROUTES:
        out = g.gfql(query, engine=engine)._nodes
        out = out.to_pandas() if route == "cudf" else out
        assert isinstance(out, pd.DataFrame)
        rows = out.astype(object).where(out.notna(), None)
        return list(rows.itertuples(index=False, name=None))

    def no_pandas(*args, **kwargs):
        raise AssertionError(f"{route} converted a frame to pandas")

    with monkeypatch.context() as patch:
        patch.setattr(pl.DataFrame, "to_pandas", no_pandas)
        out = g.gfql(query, engine=engine)._nodes
    assert isinstance(out, (pl.DataFrame, pl.LazyFrame))
    return out.lazy().collect().rows()


def _returned(expr, route, monkeypatch):
    rows = _rows(f"MATCH (n) RETURN n.id AS id, {expr} AS v ORDER BY id", route, monkeypatch)
    assert [row[0] for row in rows] == IDS
    return [row[1] for row in rows]


def _filtered(expr, route, monkeypatch):
    query = f"MATCH (n) WHERE {expr} RETURN n.id AS id ORDER BY id"
    return [row[0] for row in _rows(query, route, monkeypatch)]


FULL_CASE_MAPPING = (
    pd.Series(["ß"]).str.upper().iloc[0] == "SS"
    and pd.Series(["ΟΔΟΣ"]).str.lower().iloc[0] == "οδος"
)
SIMPLE_CASE_XFAIL = pytest.mark.xfail(
    not FULL_CASE_MAPPING,
    reason="pandas>=3 str dtype maps case one character at a time (#1802)",
    raises=AssertionError,
    strict=True,
)


def _cases(cases):
    """Cross cases with routes; ``case_mapping`` cases are known wrong on pandas>=3 text."""
    return [
        pytest.param(
            expr, expected, route, id=f"{expr}-{route}",
            marks=[SIMPLE_CASE_XFAIL] if route == "pandas" and case_mapping else [],
        )
        for expr, expected, case_mapping in cases
        for route in ROUTES
    ]


UPPER = ["SS", "SS", "ΟΔΟΣ", "A.B", "", None]
LOWER = ["ß", "ss", "οδος", "a.b", "", None]
NULLS = [None] * 6

ANSWERED = [
    # Java String.toUpperCase / toLowerCase: one letter can become two, final sigma is ς
    ("toUpper(n.s)", UPPER, True),
    ("upper(n.s)", UPPER, True),
    ("toLower(n.s)", LOWER, True),
    ("lower(n.s)", LOWER, True),
    # String1 [1]; Neo4j clamps a start past the end, which gives the empty string
    ("substring(n.s, 1)", ["", "s", "ΔΟΣ", ".b", "", None], False),
    ("substring(n.s, 0, 2)", ["ß", "ss", "ΟΔ", "a.", "", None], False),
    ("substring(n.s, 9, 2)", ["", "", "", "", "", None], False),
    ("substring(n.s, 0, 2147483647)", TEXT, False),
    ("substring(n.s, 2147483647)", ["", "", "", "", "", None], False),
    ("size(n.s)", [1, 2, 4, 3, 0, None], False),
    ("n.s + '!'", ["ß!", "ss!", "ΟΔΟΣ!", "a.b!", "!", None], False),
    ("n.s + n.p", ["ßs", "ssS", "ΟΔΟΣΔ", "a.b.", "", None], False),
    ("n.s + null", NULLS, False),
    ("n.s STARTS WITH 's'", [False, True, False, False, False, None], False),
    ("n.s ENDS WITH n.p", [False, False, False, False, True, None], False),
    ("n.s CONTAINS n.p", [False, False, True, True, True, None], False),
    # String10 [6] and [8]: a null or non-string operand gives null
    ("n.s CONTAINS null", NULLS, False),
    ("n.k CONTAINS '1'", NULLS, False),
]

FILTERED = [
    ("toUpper(n.s) = 'SS'", [1, 2], True),
    ("toLower(n.s) = 'οδος'", [3], True),
    ("substring(n.s, 0, 1) = 's'", [2], False),
    ("size(n.s) = 0", [5], False),
    ("n.s + '!' = 'ss!'", [2], False),
    # String8 [3], [7] and [9]: null text and null operands never pass, even under NOT
    ("n.s STARTS WITH ''", [1, 2, 3, 4, 5], False),
    ("NOT n.s STARTS WITH null", [], False),
    ("NOT n.s STARTS WITH 's'", [1, 3, 4, 5], False),
    ("n.s ENDS WITH 'Σ'", [3], False),
    ("n.s CONTAINS '.'", [4], False),
    # =~ matches the whole string
    ("n.s =~ 's'", [], False),
    ("n.s =~ 's+'", [2], False),
    ("n.s =~ '(?i)SS'", [2], False),
]

# head() and tail() of a string are GFQL extensions; Neo4j accepts only lists.
PANDAS_ONLY = [
    ("reverse(n.s)", ["ß", "ss", "ΣΟΔΟ", "b.a", "", None]),
    ("head(n.s)", ["ß", "s", "Ο", "a", None, None]),
    ("tail(n.s)", ["", "s", "ΔΟΣ", ".b", "", None]),
]

UNSUPPORTED_FUNCTIONS = [
    "trim(n.s)", "ltrim(n.s)", "rtrim(n.s)", "btrim(n.s)", "replace(n.s, 's', 'z')",
    "split(n.s, '.')", "left(n.s, 1)", "right(n.s, 1)", "char_length(n.s)",
    "character_length(n.s)", "normalize(n.s)", "toStringOrNull(n.s)",
]
DECLINED = "polars engine does not yet natively support cypher row op"


@pytest.mark.parametrize("expr,expected,route", _cases(ANSWERED))
def test_return_expression(expr, expected, route, monkeypatch):
    assert _returned(expr, route, monkeypatch) == expected


@pytest.mark.parametrize("expr,expected,route", _cases(FILTERED))
def test_where_expression(expr, expected, route, monkeypatch):
    assert _filtered(expr, route, monkeypatch) == expected


@pytest.mark.parametrize("route", PANDAS_ROUTES)
@pytest.mark.parametrize("expr,expected", PANDAS_ONLY)
def test_pandas_only_expression(expr, expected, route, monkeypatch):
    assert _returned(expr, route, monkeypatch) == expected


@pytest.mark.parametrize("route", POLARS_ROUTES)
@pytest.mark.parametrize("expr", [case[0] for case in PANDAS_ONLY])
def test_polars_declines_pandas_only_expression(expr, route, monkeypatch):
    with pytest.raises(NotImplementedError, match=f"{DECLINED} 'select'"):
        _returned(expr, route, monkeypatch)
    with pytest.raises(NotImplementedError, match=f"{DECLINED} 'where_rows'"):
        _filtered(f"{expr} = 'x'", route, monkeypatch)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("expr", UNSUPPORTED_FUNCTIONS)
def test_unsupported_function(expr, route, monkeypatch):
    if route in POLARS_ROUTES:
        error, message = NotImplementedError, f"{DECLINED} 'select'"
    else:
        name = expr.split("(")[0].lower()
        error, message = GFQLCallExecutionError, f"unsupported function: {name} in"
    with pytest.raises(error, match=message):
        _returned(expr, route, monkeypatch)
    with pytest.raises(GFQLTypeError, match="Invalid type for parameter 'expr' in 'where_rows'"):
        _filtered(f"{expr} = 'x'", route, monkeypatch)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("expr", ["n.s || '!'", "n.s IS NORMALIZED"])
def test_unsupported_syntax(expr, route, monkeypatch):
    with pytest.raises(GFQLSyntaxError, match="Invalid Cypher query syntax"):
        _returned(expr, route, monkeypatch)


@pytest.mark.parametrize("route", [
    pytest.param(route, marks=pytest.mark.xfail(
        reason="#3331: a negative start or length is read as a Python slice",
        raises=pytest.fail.Exception,  # only "did not raise", not some other crash
        strict=False,  # not yet run on cuDF
    )) if route == "cudf" else route
    for route in ROUTES
])
@pytest.mark.parametrize("expr", ["substring(n.s, -1)", "substring(n.s, 0, -1)"])
def test_negative_substring_is_an_error(expr, route, monkeypatch):
    """The Cypher manual requires an error for a negative start or length."""
    with pytest.raises((GFQLCallExecutionError, GFQLTypeError, NotImplementedError)):
        _returned(expr, route, monkeypatch)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("expr", ["substring(n.s, 2147483648)", "substring(n.s, 0, 2147483648)"])
def test_oversized_substring_is_an_error(expr, route, monkeypatch):
    """Start and length must be at most 2147483647 (#3340); Polars declines."""
    with pytest.raises((GFQLCallExecutionError, GFQLTypeError, NotImplementedError)):
        _returned(expr, route, monkeypatch)
    with pytest.raises((GFQLCallExecutionError, GFQLTypeError, NotImplementedError)):
        _filtered(f"{expr} = 'x'", route, monkeypatch)
