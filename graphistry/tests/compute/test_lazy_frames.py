import pandas as pd
import pytest

from graphistry.compute.lazy_frames import frame_columns, frame_row_count, is_lazy_frame, with_eager_frame


def test_pandas_probes():
    df = pd.DataFrame({'a': [1, 2]})
    assert not is_lazy_frame(df)
    assert frame_row_count(df) == 2
    assert frame_columns(df) == ['a']
    assert with_eager_frame(df) is df


def test_lazy_probes():
    pl = pytest.importorskip("polars")
    lf = pl.DataFrame({'a': [1, 2, 3], 'b': [4, 5, 6]}).lazy()
    assert frame_row_count(lf) == 3
    assert frame_columns(lf) == ['a', 'b']
    assert isinstance(with_eager_frame(lf), pl.DataFrame)


def test_eager_probes():
    pl = pytest.importorskip("polars")
    df = pl.DataFrame({'a': [1, 2]})
    assert frame_row_count(df) == 2
    assert frame_columns(df) == ['a']
    assert with_eager_frame(df) is df
