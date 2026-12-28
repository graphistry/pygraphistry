"""count() over an optional column of large integers keeps its int64 dtype and value."""
import numpy as np
import pandas as pd
import pytest

import graphistry

B = 2 ** 53


def graph(base, dtype="int64"):
    nodes = pd.DataFrame({"id": np.array([base + 1, base + 3], dtype), "w": np.array([base + 5, base + 7], dtype)})
    edges = pd.DataFrame({"s": np.array([base + 1], dtype), "d": np.array([base + 3], dtype)})
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


@pytest.mark.parametrize("base,dtype", [(B, "int64"), (B, "uint64"), (-(2 ** 60), "int64"), (1000, "int64")])
@pytest.mark.parametrize("count", ["count(b.w)", "count(DISTINCT b.w)"])
def test_count_of_an_optional_integer_column(base, dtype, count):
    out = graph(base, dtype).gfql("MATCH (a) OPTIONAL MATCH (a)-[]->(b) RETURN %s AS x" % count)._nodes
    assert out["x"].tolist() == [1]
    assert str(out["x"].dtype) == "int64"


def test_a_user_nullable_column_is_left_alone():
    g = graph(B)
    g = g.nodes(g._nodes.astype({"w": "Int64"}), "id")
    out = g.gfql("MATCH (a) OPTIONAL MATCH (a)-[]->(b) RETURN count(b.w) AS x")._nodes
    assert out["x"].tolist() == [1] and str(out["x"].dtype) == "Int64"
