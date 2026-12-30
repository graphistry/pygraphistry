"""Pandas conversions must agree with a fresh Arrow conversion after a cache hit."""

from typing import Iterator, List

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import graphistry
from graphistry.exceptions import ArrowConversionError
from graphistry.models.types import ValidationMode
from graphistry.PlotterBase import PlotterBase


@pytest.fixture
def plotter() -> Iterator[PlotterBase]:
    g = graphistry.bind()
    g.reset_caches()
    yield g
    g.reset_caches()


@pytest.mark.parametrize('mode', ['strict', 'strict-fast'])
def test_strict_after_autofix(plotter: PlotterBase, mode: ValidationMode) -> None:
    df = pd.DataFrame({'v': pd.Series([1, 'x'], dtype=object)})
    fixed = plotter._table_to_arrow(df, validate_mode='autofix', emit_warnings=False)
    assert fixed is not None and fixed.column('v').to_pylist() == ['1', 'x']
    with pytest.raises(ArrowConversionError, match="columns .*'v'"):
        plotter._table_to_arrow(df.copy(), validate_mode=mode)


@pytest.mark.parametrize('dtype', ['bool', 'int64', 'uint64'])
def test_same_values_different_dtypes(plotter: PlotterBase, dtype: str) -> None:
    df = pd.DataFrame({'v': np.array([0, 1], dtype='int8')})
    plotter._table_to_arrow(df)
    changed = df.astype(dtype)
    assert plotter._table_to_arrow(changed) == plotter._table_to_arrow(changed, memoize=False)


def test_large_unsigned_ids_after_signed(plotter: PlotterBase) -> None:
    df = pd.DataFrame({'id': pd.Series([2**53 + 1, 2**63 - 1], dtype='int64')})
    plotter._table_to_arrow(df)
    out = plotter._table_to_arrow(df.astype('uint64'))
    assert out is not None and out.schema.field('id').type == pa.uint64()
    assert out.column('id').to_pylist() == [2**53 + 1, 2**63 - 1]


@pytest.mark.parametrize('categories,ordered', [
    (['b', 'a'], False),
    (['a', 'b'], True),
    (['a', 'b', 'unused'], False),
])
def test_category_dictionary_and_order(plotter: PlotterBase, categories: List[str], ordered: bool) -> None:
    plotter._table_to_arrow(pd.DataFrame({'v': pd.Categorical(['a', 'b'])}))
    df = pd.DataFrame({'v': pd.Categorical(['a', 'b'], categories=categories, ordered=ordered)})
    out = plotter._table_to_arrow(df)
    assert out is not None
    assert out.column('v').chunk(0).dictionary.to_pylist() == categories
    assert out.schema.field('v').type.ordered == ordered


def test_plain_strings_after_categorical(plotter: PlotterBase) -> None:
    df = pd.DataFrame({'v': pd.Categorical(['a', 'b'])})
    plotter._table_to_arrow(df)
    plain = df.astype(object)
    assert plotter._table_to_arrow(plain) == plotter._table_to_arrow(plain, memoize=False)


def test_object_bytes_after_text(plotter: PlotterBase) -> None:
    plotter._table_to_arrow(pd.DataFrame({'v': pd.Series(['a', 'b'], dtype=object)}))
    df = pd.DataFrame({'v': pd.Series([b'a', b'b'], dtype=object)})
    assert plotter._table_to_arrow(df) == plotter._table_to_arrow(df, memoize=False)


def test_equal_copy_reuses_table_unless_disabled(plotter: PlotterBase) -> None:
    df = pd.DataFrame({'v': pd.Categorical(['b', 'a', None], ordered=True)})
    cached = plotter._table_to_arrow(df)
    assert cached is not None and plotter._table_to_arrow(df.copy()) is cached
    fresh = plotter._table_to_arrow(df.copy(), memoize=False)
    assert fresh is not cached and fresh == cached


@pytest.mark.parametrize('binary', [False, True])
def test_repeated_object_values(plotter: PlotterBase, binary: bool) -> None:
    a, b = (b'a', b'b') if binary else ('a', 'b')
    df = pd.DataFrame({'v': pd.Series([a, b, a, None], dtype=object), 'n': [1, 2, 3, 4]})
    cached = plotter._table_to_arrow(df)
    assert cached is not None and plotter._table_to_arrow(df.copy()) is cached
    for values in ([a, b, b, None], [b, a, b, None], [a, b, None, a]):
        changed = df.assign(v=pd.Series(values, dtype=object))
        assert plotter._table_to_arrow(changed) == plotter._table_to_arrow(changed, memoize=False)
    changed = df.assign(n=[4, 3, 2, 1])
    assert plotter._table_to_arrow(changed) == plotter._table_to_arrow(changed, memoize=False)


def test_large_dictionary_codes_and_unused_label(plotter: PlotterBase) -> None:
    labels = [f'k{i}' for i in range(257)]

    def frame(codes: List[int], levels: List[str]) -> pd.DataFrame:
        v = pd.Categorical.from_codes(codes, categories=levels, ordered=True)
        return pd.DataFrame({'v': v, 'n': [0, 1, 2, 3]})

    original = frame([0, 256, -1, 0], labels)
    cached = plotter._table_to_arrow(original)
    assert cached is not None and plotter._table_to_arrow(original.copy()) is cached
    for changed in (
        frame([0, -1, 256, 0], labels),
        frame([0, 256, -1, 0], [labels[0], 'unused', *labels[2:]]),
        original.assign(n=[3, 2, 1, 0]),
    ):
        out = plotter._table_to_arrow(changed)
        assert out is not None and out is not cached
        assert out == plotter._table_to_arrow(changed, memoize=False)
        assert out.column('v').chunk(0).dictionary.to_pylist() == changed['v'].cat.categories.tolist()
