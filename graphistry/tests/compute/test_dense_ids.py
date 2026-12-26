"""The dense-id range check and its flag column, on stand-ins (pandas columns for cuDF)."""
from __future__ import annotations

import sys
import types
from typing import Any

import numpy as np
import pandas as pd
import pytest

from graphistry.compute.dense_ids import dense_bound, id_flags


def _ids(values: Any, dtype: Any = np.int32) -> Any:
    return pd.Series(np.asarray(values, dtype=dtype))


def test_the_bound_is_the_largest_value_over_all_columns() -> None:
    assert dense_bound((_ids([0, 2]), _ids([1, 9])), vertices=10, slack=1.0) == 9
    assert dense_bound((_ids([10], np.int64),), vertices=10, slack=1.1) == 10


@pytest.mark.parametrize("columns", [
    (_ids([10]),),  # at the limit: ten vertices, slack 1
    (_ids([-1, 2]),),
    (_ids([1]), _ids([1], np.int64)),
    (_ids([1], np.int16),),
    (_ids([1], np.uint32),),
    (pd.Series(pd.array([1, None], dtype="Int32")),),
])
def test_what_is_not_dense(columns: Any) -> None:
    assert dense_bound(columns, vertices=10, slack=1.0) is None


def test_the_flags_mark_exactly_the_ids_present(monkeypatch: pytest.MonkeyPatch) -> None:
    cudf = types.ModuleType("cudf")
    cudf.Series = pd.Series  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cudf", cudf)

    assert id_flags((_ids([0, 3]), _ids([3, 4])), highest=5).tolist() == [True, False, False, True, True, False]
