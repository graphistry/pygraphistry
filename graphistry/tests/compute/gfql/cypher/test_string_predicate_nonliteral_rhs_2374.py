"""STARTS WITH / ENDS WITH / CONTAINS / =~ accept any right operand; null unless both sides are strings (#2374)."""
from graphistry.tests.gpu_lanes import POLARS_GPU_LANE
from graphistry.tests.gpu_lanes import CUDF_LANE
import os
import sys

import pandas as pd
import pytest

import graphistry
from graphistry.compute.gfql.row import pipeline as row_pipeline
from graphistry.compute.gfql.row.dispatch import apply_string_predicate_scalar
from graphistry.compute.exceptions import GFQLCallExecutionError, GFQLValidationError


@pytest.fixture(params=["pandas", "cudf", "polars", "polars-gpu"])
def engine(request):
    if request.param == "cudf":
        pytest.importorskip("cudf")
        if not CUDF_LANE:
            pytest.skip("cudf tests need TEST_CUDF=1")
    elif request.param == "polars-gpu":
        pytest.importorskip("cudf_polars")
        if not POLARS_GPU_LANE:
            pytest.skip("requires actual polars-gpu")
    elif request.param == "polars":
        pytest.importorskip("polars")
    return request.param


_NODES = pd.DataFrame({
    "id": [1, 2, 3, 4],
    "name": ["abcdef", "abcdef", "xyz", "q"],
    "pre": ["abc", "xyz", None, "q"],
    "suf": ["def", "abc", "z", None],
    "sub": ["cd", "zz", "y", "q"],
})
_EDGES = pd.DataFrame({"s": [1], "d": [2]})


def _graph(engine):
    nodes, edges = _NODES, _EDGES
    if engine == "cudf":
        import cudf

        nodes, edges = cudf.from_pandas(nodes), cudf.from_pandas(edges)
    elif engine in {"polars", "polars-gpu"}:
        import polars as pl

        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _run(engine, query):
    out = _graph(engine).gfql(query, engine=engine)._nodes
    if hasattr(out, "to_pandas"):
        out = out.to_pandas()
    return [{k: (None if pd.isna(v) else v) for k, v in row.items()} for row in out.to_dict("records")]


_POLARS = ("polars", "polars-gpu")
_UNWIND_DECLINE = "row op 'with_'"  # the Polars engines have no native WITH-of-a-list / UNWIND row op, with or without a string predicate


def _rows(engine, query):
    """Rows of the query. Every engine answers; the Polars engines lower the three operators natively."""
    return _run(engine, query)


def _rows_with_unwind(engine, query):
    """Rows of a query that builds its operands with WITH [...] / UNWIND: the Polars engines decline that exact row op, as on develop."""
    if engine in _POLARS:
        with pytest.raises(NotImplementedError, match=_UNWIND_DECLINE):
            _run(engine, query)
        return None
    return _run(engine, query)


@pytest.mark.parametrize("op,right", [("STARTS WITH", "n.pre"), ("ENDS WITH", "n.suf"), ("CONTAINS", "n.sub")])
def test_a_match_where_across_two_properties_still_declines_at_compile_time(engine, op, right):
    """The MATCH ... WHERE same-path form carries comparisons only; a string operator across properties stays an explicit compile-time decline."""
    with pytest.raises(GFQLValidationError, match="cross-property"):
        _graph(engine).gfql(f"MATCH (n) WHERE n.name {op} {right} RETURN n.id AS i", engine=engine)


@pytest.mark.parametrize("op,right,expected_ids", [
    ("STARTS WITH", "n.pre", [1, 4]),
    ("ENDS WITH", "n.suf", [1, 3]),
    ("CONTAINS", "n.sub", [1, 3, 4]),
])
def test_a_with_stage_filter_with_a_column_right_operand(engine, op, right, expected_ids):
    rows = _rows(engine, f"MATCH (n) WITH n.id AS i, n.name AS name, {right} AS other WHERE name {op} other RETURN i ORDER BY i")
    assert [row["i"] for row in rows] == expected_ids


def test_return_is_null_when_either_side_is_null(engine):
    rows = _rows(engine, "MATCH (n) RETURN n.id AS i, n.name STARTS WITH n.pre AS v ORDER BY i")
    assert [row["v"] for row in rows] == [True, False, None, True]


def test_literal_right_operands_are_unchanged(engine):
    rows = _rows(engine, "MATCH (n) WHERE n.name STARTS WITH 'abc' RETURN n.id AS i ORDER BY i")
    assert [row["i"] for row in rows] == [1, 2]


@pytest.mark.parametrize("op", ["STARTS WITH", "ENDS WITH", "CONTAINS"])
def test_every_pair_of_mixed_values_is_null_unless_both_are_strings(engine, op):
    query = (
        "WITH ['ab', 'b', 1, 3.14, true, [], {}, null] AS operands UNWIND operands AS op1 UNWIND operands AS op2 "
        f"WITH op1 {op} op2 AS v RETURN v, count(*) AS c"
    )
    rows = _rows_with_unwind(engine, query)
    if rows is None:
        return
    by_value = {row["v"]: row["c"] for row in rows}
    expected_true = {"STARTS WITH": 2, "ENDS WITH": 3, "CONTAINS": 3}[op]  # of the 4 string pairs: ab/ab and b/b, plus ab/b for ENDS WITH and CONTAINS
    assert by_value.get(True) == expected_true
    assert by_value.get(False) == 4 - expected_true
    assert by_value.get(None) == 64 - 4


@pytest.mark.parametrize("op", ["STARTS WITH", "ENDS WITH", "CONTAINS"])
def test_the_tck_non_string_operand_shape_is_all_null(engine, op):
    query = (
        "WITH [1, 3.14, true, [], {}, null] AS operands UNWIND operands AS op1 UNWIND operands AS op2 "
        f"WITH op1 {op} op2 AS v RETURN v, count(*) AS c"
    )
    rows = _rows_with_unwind(engine, query)
    assert rows is None or rows == [{"v": None, "c": 36}]


def test_a_regex_with_a_column_pattern_is_answered_on_every_engine_that_lowers_it(engine):
    query = "MATCH (n) WITH n.id AS i, n.name AS name, n.pre AS other WHERE name =~ other RETURN i ORDER BY i"
    assert [row["i"] for row in _run(engine, query)] == [4]


def test_the_column_pattern_result_has_the_literal_operand_result_dtype(engine):
    if engine in _POLARS:
        pytest.skip("the Polars engines return a Polars Boolean column on both paths")
    # both results contain a null (pre is null on one row), so they are compared like for like
    literal = _graph(engine).gfql("MATCH (n) RETURN n.id AS i, n.pre STARTS WITH 'a' AS v ORDER BY i", engine=engine)._nodes
    column = _graph(engine).gfql("MATCH (n) RETURN n.id AS i, n.name STARTS WITH n.pre AS v ORDER BY i", engine=engine)._nodes
    assert str(column["v"].dtype) == str(literal["v"].dtype)


# The column form on pandas: the string method mapped over both columns, checked against the scalar definition per pair.
_PAIRS = [
    ("abcdef", "abc"), ("abcdef", "def"), ("abcdef", "cd"), ("abcdef", "xyz"), ("abc", ""), ("", ""), ("", "a"), ("x", "xx"),
    ("a.b", "."), ("a+b", "a+"), ("é-ü", "ü"), ("日本語", "本"), ("日本語", "日本語x"), ("tab\there", "\t"),
]
_OPS = ["contains", "starts_with", "ends_with"]


def _column_form(left, right, op):
    return row_pipeline.RowPipelineMixin._gfql_string_predicate_columns(pd.Series(left), pd.Series(right), op, "x")


@pytest.mark.parametrize("op", _OPS)
def test_the_pandas_column_form_equals_the_scalar_definition_for_every_pair(op):
    left, right = [pair[0] for pair in _PAIRS], [pair[1] for pair in _PAIRS]
    assert list(_column_form(left, right, op)) == [apply_string_predicate_scalar(l, r, op) for l, r in _PAIRS]


@pytest.mark.parametrize("op", _OPS)
def test_values_with_a_nul_character_stay_exact(op):
    pairs = [("ab\x00", "b\x00"), ("ab\x00", "b"), ("a\x00b", "\x00"), ("ab", "ab\x00")]
    result = _column_form([l for l, _ in pairs], [r for _, r in pairs], op)
    assert list(result) == [apply_string_predicate_scalar(l, r, op) for l, r in pairs]


@pytest.mark.parametrize("op", _OPS + ["regex"])
def test_a_cell_that_is_not_a_string_is_null_and_never_stringified(op):
    result = _column_form(["5", 5, "abc", None, 3.5, True], ["5", "5", None, "a", "3", "T"], op)
    assert [None if pd.isna(v) else bool(v) for v in result] == [True, None, None, None, None, None]


@pytest.mark.parametrize("op", _OPS + ["regex"])
def test_a_column_with_no_strings_is_all_null(op):
    assert all(pd.isna(v) for v in _column_form([1, 2, 3], ["a", "b", "c"], op))


def test_a_regex_column_is_answered_one_pass_per_distinct_pattern_like_the_literal_operand():
    left = ["abc", "abd", "ABC", "xyz", "abc", None, "abc"]
    right = ["ab.", "ab.", "(?i)abc", "x.z", "a", "a", None]
    assert [None if pd.isna(v) else bool(v) for v in _column_form(left, right, "regex")] == [True, True, True, True, False, None, None]


def test_a_regex_column_of_many_distinct_patterns_equals_the_scalar_definition():
    left = [f"item{i % 17}x" for i in range(600)]
    right = [f"item{i % 17}." if i % 3 else f"[a-z]+{i % 17}x?" for i in range(600)]  # far more distinct patterns than rows share
    assert len(set(right)) > 20
    expected = [apply_string_predicate_scalar(l, r, "regex") for l, r in zip(left, right)]
    assert [bool(v) for v in _column_form(left, right, "regex")] == expected


def _slices(left, right, usable=None):
    left_s, right_s = pd.Series(left), pd.Series(right)
    mask = usable if usable is not None else left_s.notna() & right_s.notna()
    return row_pipeline.RowPipelineMixin._gfql_string_predicate_by_pattern_slices(left_s, right_s, mask, "regex", "x")


def test_each_regex_pattern_is_applied_to_its_own_rows_and_only_those(monkeypatch):
    seen = []
    original = row_pipeline.apply_string_predicate_series

    def spy(rows, pattern, op_name):
        seen.append((pattern, len(rows)))
        return original(rows, pattern, op_name)

    monkeypatch.setattr(row_pipeline, "apply_string_predicate_series", spy)
    left = ["abc", "abd", "xyz", "abc", None, "q"]
    right = ["ab.", "ab.", "x.z", "a", "a", None]
    result = _slices(left, right)
    assert sorted(seen) == [("a", 1), ("ab.", 2), ("x.z", 1)]  # the null-left and null-pattern rows are applied to no pattern
    assert [bool(v) for v in result] == [True, True, True, False, False, False]


def test_the_slice_routine_equals_the_scalar_definition_and_the_row_pass_for_many_patterns():
    left = [f"item{i % 17}x" for i in range(300)]
    right = [f"item{i % 17}." if i % 3 else f"[a-z]+{i % 17}x?" for i in range(300)]
    expected = [apply_string_predicate_scalar(l, r, "regex") for l, r in zip(left, right)]
    assert [bool(v) for v in _slices(left, right)] == expected == [bool(v) for v in _column_form(left, right, "regex")]


def test_a_python_re_column_is_matched_in_one_row_pass_with_no_per_pattern_vector_call(monkeypatch):
    def refuse(*_args):
        raise AssertionError("an object column is matched by the row pass")

    monkeypatch.setattr(row_pipeline, "apply_string_predicate_series", refuse)
    left, right = pd.Series(["abc", "abd", "xyz"], dtype=object), pd.Series(["ab.", "ab.", "q"], dtype=object)  # a plain Series is Arrow-backed on pandas 3
    result = row_pipeline.RowPipelineMixin._gfql_string_predicate_columns(left, right, "regex", "x")
    assert [bool(v) for v in result] == [True, True, False]


def test_a_regex_column_keeps_the_index_and_the_row_order():
    index = [10, 5, 5, 7, 3]
    left = pd.Series(["abc", "xyz", "abd", "abc", "q"], index=index)
    right = pd.Series(["ab.", "x.z", "zzz", "ab.", "q"], index=index)
    result = row_pipeline.RowPipelineMixin._gfql_string_predicate_columns(left, right, "regex", "x")
    assert list(result.index) == index and [bool(v) for v in result] == [True, True, False, True, True]
    sliced = row_pipeline.RowPipelineMixin._gfql_string_predicate_by_pattern_slices(left, right, left.notna() & right.notna(), "regex", "x")
    assert list(sliced.index) == index and [bool(v) for v in sliced] == [True, True, False, True, True]


@pytest.mark.parametrize("dtype", ["string[python]", "string[pyarrow]"])
def test_a_regex_column_answers_like_the_literal_operand_on_every_string_dtype(dtype):
    if dtype == "string[pyarrow]":
        pytest.importorskip("pyarrow")
    left = pd.Series(["abc", "aab", "ABC", "a1", "ab\nc", "zz"]).astype(dtype)
    patterns = ["abc", "a.c", "(?i)ABC", "a.*", "[a-z]+", "a\\d", "(?s)ab.c"]
    for pattern in patterns:
        column = row_pipeline.RowPipelineMixin._gfql_string_predicate_columns(left, pd.Series([pattern] * len(left)).astype(dtype), "regex", "x")
        literal = row_pipeline.apply_string_predicate_series(left, pattern, "regex")
        assert [bool(v) for v in column] == [bool(v) for v in literal.fillna(False)], pattern


def test_an_invalid_regex_in_the_column_is_a_value_error_on_both_routines():
    for run in (lambda: _column_form(["abc", "abd"], ["(", "ab"], "regex"), lambda: _slices(["abc", "abd"], ["(", "ab"])):
        with pytest.raises(ValueError, match="(?i)invalid regular expression|invalid regex pattern"):  # the message is ours, or pandas' own when pandas wraps re.error
            run()


def test_a_categorical_column_pattern_matches_like_strings():
    left = pd.Series(["abc", "abd", None]).astype("category")
    right = pd.Series(["ab", "x", "a"]).astype("category")
    result = row_pipeline.RowPipelineMixin._gfql_string_predicate_columns(left, right, "starts_with", "x")
    assert [None if pd.isna(v) else bool(v) for v in result] == [True, False, None]


def _error_class(engine, query):
    try:
        _run(engine, query)
    except Exception as exc:  # the class is what is compared
        return type(exc)
    return None


@pytest.mark.parametrize("pattern", ["(", "[a-"])
def test_an_invalid_regex_in_a_column_raises_the_class_the_same_literal_raises(engine, pattern):
    literal = _error_class(engine, f"MATCH (n) WITH n.id AS i, n.name AS name WHERE name =~ '{pattern}' RETURN i")
    column = _error_class(engine, f"MATCH (n) WITH n.id AS i, n.name AS name, '{pattern}' AS other WHERE name =~ other RETURN i")
    assert column is not None and column is literal


# `=~` with a column pattern on the Polars engines (#2415): each distinct pattern is checked like a literal and matched on its own rows.
_REGEX_NODES = pd.DataFrame({
    "id": [1, 2, 3, 4, 5, 6, 7, 8],
    "name": ["abc", "ABC", "a\nc", "", None, "abc", "abc", "x1"],
    "pat": ["a.c", "(?i)abc", "a.c", "", "abc", None, "b|abc", "x\\d"],
})


def _regex_graph(engine, nodes):
    if engine == "cudf":
        import cudf

        return graphistry.nodes(cudf.from_pandas(nodes), "id").edges(cudf.from_pandas(_EDGES), "s", "d")
    if engine in _POLARS:
        import polars as pl

        return graphistry.nodes(pl.from_pandas(nodes), "id").edges(pl.from_pandas(_EDGES), "s", "d")
    return graphistry.nodes(nodes, "id").edges(_EDGES, "s", "d")


def _regex_values(engine, nodes, query):
    out = _regex_graph(engine, nodes).gfql(query, engine=engine)._nodes
    if hasattr(out, "to_pandas"):
        out = out.to_pandas()
    return [None if pd.isna(v) else bool(v) for v in out["v"]]


_REGEX_RETURN = "MATCH (n) RETURN n.id AS i, n.name =~ n.pat AS v ORDER BY i"


def test_a_returned_column_pattern_regex_matches_pandas_including_nulls_flags_newlines_and_the_empty_pattern(engine):
    expected = [True, True, False, True, None, None, True, True]  # '.' skips a newline; an empty pattern matches only ''
    assert _regex_values("pandas", _REGEX_NODES, _REGEX_RETURN) == expected
    assert _regex_values(engine, _REGEX_NODES, _REGEX_RETURN) == expected


def test_a_returned_literal_regex_matches_pandas(engine):
    query = "MATCH (n) RETURN n.id AS i, n.name =~ 'a.c' AS v ORDER BY i"
    assert _regex_values(engine, _REGEX_NODES, query) == _regex_values("pandas", _REGEX_NODES, query)


@pytest.mark.parametrize("pat", [[None] * 8, [1, 2, 3, 4, 5, 6, 7, 8]], ids=["all-null", "not-strings"])
def test_a_pattern_column_with_no_strings_is_all_null(engine, pat):
    nodes = _REGEX_NODES.assign(pat=pd.Series(pat, dtype="object" if pat[0] is None else "int64"))
    assert _regex_values(engine, nodes, _REGEX_RETURN) == [None] * 8


_PYTHON_311_REGEX = [  # possessive and atomic forms: Python 3.11+ reads them, older versions call them invalid
    pytest.param(pattern, marks=pytest.mark.skipif(sys.version_info < (3, 11), reason="invalid in Python re before 3.11"))
    for pattern in ("a*+", "(?>a*)")
]


@pytest.mark.parametrize("pattern", ["a(?=b)c", "(a)\\1", *_PYTHON_311_REGEX, "[[:alpha:]]", "x{2"])
def test_a_pattern_the_polars_engines_cannot_match_like_python_re_is_declined_by_name(engine, pattern):
    if engine not in _POLARS:
        pytest.skip("the Polars-only decline: lookaround, backreferences, possessive and atomic forms, nested sets, and patterns Rust rejects")
    nodes = _REGEX_NODES.assign(pat=["a.c"] * 7 + [pattern])
    with pytest.raises(NotImplementedError, match="cannot match like Python re"):
        _regex_values(engine, nodes, _REGEX_RETURN)


@pytest.mark.skipif(sys.version_info >= (3, 11), reason="valid in Python re from 3.11, where Polars declines them by name")
@pytest.mark.parametrize("pattern", ["a*+", "(?>a*)"])
def test_a_possessive_or_atomic_pattern_is_invalid_like_pandas_before_python_311(engine, pattern):
    nodes = _REGEX_NODES.assign(pat=["a.c"] * 7 + [pattern])
    for name in ("pandas", engine):
        with pytest.raises(GFQLCallExecutionError, match="invalid regex pattern"):
            _regex_values(name, nodes, _REGEX_RETURN)


def test_more_distinct_column_patterns_than_the_bound_is_declined_on_polars(engine, monkeypatch):
    if engine not in _POLARS:
        pytest.skip("the pandas row pass has no pattern bound")
    monkeypatch.setattr(row_pipeline, "_GFQL_STRING_PREDICATE_MAX_PATTERNS", 2)
    with pytest.raises(NotImplementedError, match="distinct column patterns"):
        _regex_values(engine, _REGEX_NODES, _REGEX_RETURN)
