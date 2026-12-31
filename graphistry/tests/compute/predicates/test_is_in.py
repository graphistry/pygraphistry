import pandas as pd
import pytest

from graphistry.compute.exceptions import GFQLTypeError
from graphistry.compute.predicates.from_json import from_json
from graphistry.compute.predicates.is_in import IsIn, IsNotIn, is_in, is_not_in


def test_is_in():

    d = is_in([1, 2, 3])
    assert isinstance(d, IsIn)
    assert d.options == [1, 2, 3]

    o = d.to_json()
    assert isinstance(o, dict)
    assert o['type'] == 'IsIn'

    d2 = IsIn.from_json(o)
    assert isinstance(d2, IsIn)
    assert d2.options == [1, 2, 3]


@pytest.mark.parametrize("options, expected", [
    (["bot"], [False, True, False]),
    (["bot", None], [False, False, False]),
    ([None], [False, False, False]),
    ([], [True, True, True]),
])
def test_is_not_in(options, expected):
    assert is_not_in(options)(pd.Series(["bot", "human", None])).to_list() == expected


def test_is_not_in_json():
    o = is_not_in(["a", pd.Timestamp("2024-01-02")]).to_json()
    assert o["type"] == "IsNotIn"
    d = from_json(o)
    assert isinstance(d, IsNotIn) and not isinstance(d, IsIn)
    assert d.options == ["a", pd.Timestamp("2024-01-02", tz="UTC")]


def test_is_not_in_rejects_unserializable_options():
    with pytest.raises(GFQLTypeError):
        is_not_in([object()]).validate()
