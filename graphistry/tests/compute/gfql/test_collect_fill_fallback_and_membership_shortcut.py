"""Paths no CPU query reaches: the collect() empty-list fallback and the cuDF membership shortcut check."""
import numpy as np
import pandas as pd
import pytest

import graphistry
from graphistry.compute.chain_fast_paths import _index_answered_cudf_integral_membership
from graphistry.compute.gfql.row.pipeline import RowPipelineMixin
from graphistry.compute.predicates.is_in import IsIn


def test_collect_keeps_empty_lists_when_the_vectorized_fill_fails(monkeypatch):
    g = graphistry.nodes(pd.DataFrame({"id": [1, 2, 3], "x": [10.0, None, 30.0]}), "id").edges(
        pd.DataFrame({"s": [1], "d": [2]}), "s", "d"
    )
    query = "MATCH (a) RETURN a.id AS k, collect(a.x) AS xs"
    expected = g.gfql(query, engine="pandas")._nodes.to_dict("records")
    assert expected == [{"k": 1, "xs": [10.0]}, {"k": 2, "xs": []}, {"k": 3, "xs": [30.0]}]

    broadcast = RowPipelineMixin._gfql_broadcast_scalar

    def broadcast_without_lists(self, table_df, value):
        if value == []:
            raise TypeError("list broadcast unavailable")
        return broadcast(self, table_df, value)

    monkeypatch.setattr(RowPipelineMixin, "_gfql_broadcast_scalar", broadcast_without_lists)
    assert g.gfql(query, engine="pandas")._nodes.to_dict("records") == expected


@pytest.mark.parametrize(
    "value, answered",
    [
        (IsIn([3, 1, 2]), True),
        ([2, 1, 3, 3], True),
        ((1, 2), False),
        ([1, 2, 3.0], False),
        ([1, 2, True], False),
        ([1, 2, 2**40], False),
        ([1, 2, "3"], False),
        ([], False),
        (3, False),
    ],
)
def test_membership_shortcut_only_answers_for_the_exact_in_range_integer_set(value, answered):
    seed = pd.DataFrame({"id": np.array([1, 2, 3], dtype="int32")})
    assert _index_answered_cudf_integral_membership(seed, {"id": value}, {"id": (1, 2, 3)}) is answered


def test_membership_shortcut_declines_non_integer_columns_and_unindexed_filters():
    floats = pd.DataFrame({"id": [1.0, 2.0, 3.0]})
    assert _index_answered_cudf_integral_membership(floats, {"id": [1, 2, 3]}, {"id": (1, 2, 3)}) is False
    ints = pd.DataFrame({"id": np.array([1, 2, 3], dtype="int64")})
    assert _index_answered_cudf_integral_membership(ints, {"id": [1, 2, 3]}, {"id": [1, 2, 3]}) is False
