"""#2664: ``IN`` with a float in the list must not round int64 values above 2**53."""
import os

import pandas as pd
import pytest

import graphistry
from graphistry.compute.predicates.is_in import IsIn

BIG = 2 ** 53
KEYS = list("abcdef")


def _graph(values, dtype):
    nodes = pd.DataFrame({"id": KEYS, "k": KEYS, "amount": pd.Series(values, dtype=dtype)})
    edges = pd.DataFrame({"s": KEYS, "d": KEYS[1:] + KEYS[:1]})
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _truth(value, options):
    """Cypher three-valued ``value IN options``, with Python's exact int/float equality."""
    if any(opt is not None and value is not None and value == opt for opt in options):
        return True
    if value is None or any(opt is None for opt in options):
        return None
    return False


def _keys(g, where):
    out = g.gfql(f"MATCH (a)-[r]->(b) WHERE {where} RETURN b.k AS k", engine="pandas")._nodes
    return sorted(out["k"].tolist())


def _cypher_list(options):
    return "[" + ", ".join("null" if opt is None else repr(opt) for opt in options) + "]"


CASES = [
    pytest.param([1, 2, BIG, BIG + 1, BIG + 2, 7], "int64", [1.0, 1.5, BIG + 1], id="positive"),
    pytest.param([-1, -2, -BIG, -BIG - 1, -BIG - 2, 7], "int64", [-1.0, -1.5, -BIG - 1], id="negative"),
    pytest.param([1, 2, BIG, BIG + 1, BIG + 2, None], "Int64", [1.0, 1.5, BIG + 1], id="nullable"),
    pytest.param([1, 2, BIG, BIG + 1, BIG + 2, 7], "int64", [1.0, BIG + 1, None], id="null-member"),
    pytest.param([1, 2, BIG, BIG + 1, BIG + 2, 7], "int64", [float(BIG), 2.5], id="float-only"),
]


@pytest.mark.parametrize(("values", "dtype", "options"), CASES)
@pytest.mark.parametrize("form", ["direct", "negated", "or"])
def test_in_keeps_exact_int64_membership(values, dtype, options, form):
    g = _graph(values, dtype)
    listed = _cypher_list(options)
    truths = {k: _truth(None if pd.isna(v) else int(v), options) for k, v in zip(KEYS, values)}
    if form == "direct":
        where = f"b.amount IN {listed}"
        expected = [k for k, t in truths.items() if t is True]
    elif form == "negated":
        where = f"NOT b.amount IN {listed}"
        expected = [k for k, t in truths.items() if t is False]
    else:
        where = f"b.amount IN {listed} OR b.k = 'f'"
        expected = [k for k, t in truths.items() if t is True or k == "f"]
    assert _keys(g, where) == sorted(expected)


def test_is_in_predicate_keeps_exact_integers():
    s = pd.Series([1, BIG, BIG + 1, -BIG - 1], dtype="int64")
    assert IsIn([1.0, 1.5, BIG + 1, -BIG - 1])(s).tolist() == [True, False, True, True]
    assert IsIn([float(BIG + 1)])(s).tolist() == [False, True, False, False]
    assert IsIn([float("nan"), float("inf")])(s).tolist() == [False] * 4

    unsigned = pd.Series([0, 2 ** 64 - 1], dtype="uint64")
    assert IsIn([0.0, float(2 ** 64)])(unsigned).tolist() == [True, False]


def test_is_in_predicate_keeps_exact_integers_on_arrow_dtype():
    pa = pytest.importorskip("pyarrow")
    s = pd.Series([1, BIG, BIG + 1], dtype=pd.ArrowDtype(pa.int64()))
    assert IsIn([1.0, 1.5, BIG + 1])(s).tolist() == [True, False, True]


@pytest.mark.skipif(os.environ.get("TEST_CUDF") != "1", reason="cudf tests need TEST_CUDF=1")
def test_is_in_predicate_keeps_exact_integers_on_cudf():
    cudf = pytest.importorskip("cudf")
    s = cudf.Series([1, 2, BIG, BIG + 1, BIG + 2, 7], dtype="int64")
    assert IsIn([1.0, 1.5, BIG + 1])(s).to_arrow().to_pylist() == [True, False, False, True, False, False]


@pytest.mark.skipif(os.environ.get("TEST_CUDF") != "1", reason="cudf tests need TEST_CUDF=1")
@pytest.mark.parametrize(
    ("where", "expected"),
    [
        ("b.amount IN [1.0, 1.5, 9007199254740993]", ["a", "d"]),
        ("NOT b.amount IN [1.0, 1.5, 9007199254740993]", ["b", "c", "e", "f"]),
        ("b.amount IN [1.0, 1.5, 9007199254740993] OR b.k = 'f'", ["a", "d", "f"]),
    ],
    ids=["direct", "negated", "or"],
)
def test_in_keeps_exact_int64_membership_on_cudf(where, expected):
    cudf = pytest.importorskip("cudf")
    g = _graph([1, 2, BIG, BIG + 1, BIG + 2, 7], "int64")
    g = g.nodes(cudf.from_pandas(g._nodes)).edges(cudf.from_pandas(g._edges))
    out = g.gfql(f"MATCH (a)-[r]->(b) WHERE {where} RETURN b.k AS k", engine="cudf")._nodes
    assert sorted(out["k"].to_arrow().to_pylist()) == expected


def test_integer_only_lists_are_passed_through_unchanged():
    s = pd.Series([1, BIG + 1], dtype="int64")
    options = [1, BIG + 1]
    predicate = IsIn(options)
    assert predicate(s).tolist() == [True, True]
    from graphistry.compute.predicates.is_in import integer_column_isin_options
    assert integer_column_isin_options(s, predicate.options) is predicate.options
