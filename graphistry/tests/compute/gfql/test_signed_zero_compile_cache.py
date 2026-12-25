"""Signed zero is part of the value identity for compiled query cache keys."""

import math

import pandas as pd

import graphistry
from graphistry.compute.gfql_unified import (
    _compile_cache_params_key,
    gfql_clear_caches,
)


def test_compiled_query_cache_key_distinguishes_signed_zero():
    assert _compile_cache_params_key({"x": -0.0}) != _compile_cache_params_key({"x": 0.0})


def test_compiled_query_cache_preserves_signed_zero_params_in_both_orders():
    graph = graphistry.nodes(pd.DataFrame({"id": [0]}), "id")
    query = "MATCH (n) RETURN $x AS x"

    for values in ((-0.0, 0.0), (0.0, -0.0)):
        gfql_clear_caches()
        for value in values:
            output = graph.gfql(query, params={"x": value}, engine="pandas")._nodes
            result = float(output["x"].iloc[0])
            assert math.copysign(1.0, result) == math.copysign(1.0, value)
