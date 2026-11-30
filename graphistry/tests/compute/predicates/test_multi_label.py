import pandas as pd
import numpy as np

from graphistry.compute.predicates.multi_label import (
    ContainsAll, ContainsAny, contains_all, contains_any,
)


def test_contains_all_list_column():
    p = contains_all(["a", "b"])
    assert isinstance(p, ContainsAll)
    assert p.values == ["a", "b"]

    s = pd.Series([["a", "b", "c"], ["a"], ["b", "c"], None])
    out = p(s)
    assert list(out) == [True, False, False, False]


def test_contains_any_list_column():
    p = contains_any(["a", "z"])
    assert isinstance(p, ContainsAny)

    s = pd.Series([["a", "b"], ["c"], ["z"], None])
    out = p(s)
    assert list(out) == [True, False, True, False]


def test_contains_all_string_split_default():
    p = contains_all(["Person", "Employee"])
    s = pd.Series(["Person,Employee", "Person;Employee", "Person", "Person Employee"])
    out = p(s)
    assert list(out) == [True, True, False, True]


def test_contains_any_custom_sep():
    p = contains_any(["x"], sep="|")
    s = pd.Series(["a|x", "a,b", "b"])
    out = p(s)
    assert list(out) == [True, False, False]


def test_contains_scalar_column():
    p = contains_all(["red"])
    s = pd.Series(["red", "blue", 5, None])
    out = p(s)
    assert list(out) == [True, False, False, False]


def test_contains_nan_cell_is_false():
    p = contains_any(["a"])
    s = pd.Series([float("nan"), ["a"]])
    out = p(s)
    assert list(out) == [False, True]


def test_to_json_roundtrip():
    p = contains_all(["a", "b"])
    o = p.to_json()
    assert o["type"] == "ContainsAll"
    assert o["values"] == ["a", "b"]
    from graphistry.compute.predicates.from_json import from_json
    p2 = from_json(o)
    assert isinstance(p2, ContainsAll)
    assert p2.values == ["a", "b"]


def test_empty_values_rejected():
    from graphistry.compute.exceptions import GFQLTypeError
    p = contains_all([])
    try:
        p.validate()
        assert False, "expected GFQLTypeError"
    except GFQLTypeError:
        pass


def test_contains_any_matches_is_in_for_scalar():
    p_any = contains_any([1, 2, 3])
    s = pd.Series([1, 2, 4])
    out = p_any(s)
    assert list(out) == [True, True, False]