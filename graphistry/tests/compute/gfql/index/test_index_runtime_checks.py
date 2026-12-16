"""Reachable index guards raise explicit errors, also under ``python -O`` (#2527)."""
import pandas as pd
import pytest

import graphistry
from graphistry.Engine import Engine
from graphistry.compute.gfql.index.api import gfql_index_edges, show_indexes
from graphistry.compute.gfql.index.property_keys import (
    bool_property_keys, categorical_property_keys, float_property_keys, string_property_keys, timestamp_property_keys,
)


def test_show_indexes_without_endpoint_bindings_raises():
    g = gfql_index_edges(graphistry.edges(pd.DataFrame({"s": [1, 2], "d": [2, 3]}), "s", "d")).copy()
    g._source = None
    with pytest.raises(ValueError, match="source/destination binding"):
        show_indexes(g)


@pytest.mark.parametrize("extract", [
    bool_property_keys, categorical_property_keys, float_property_keys, string_property_keys, timestamp_property_keys,
])
def test_polars_property_keys_reject_lazy_frames(extract):
    pl = pytest.importorskip("polars")
    with pytest.raises(TypeError, match="eager polars DataFrame"):
        extract(pl.LazyFrame({"v": [1]}), "v", Engine.POLARS)
