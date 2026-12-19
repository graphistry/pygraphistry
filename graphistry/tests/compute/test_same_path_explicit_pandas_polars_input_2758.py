"""Explicit engine='pandas' serves same-path WHERE on Polars input like AUTO does (#2758)."""
import pandas as pd
import pytest

import graphistry
from graphistry import e_forward, n
from graphistry.compute.gfql.same_path_types import col, compare

pl = pytest.importorskip("polars")

BIG = 2 ** 53


def _graph(id_dtype):
    # ids above 2**53 with a null score: a float round trip would merge 2**53 and 2**53 + 1
    ids = [BIG, BIG + 1, BIG + 2, BIG + 3]
    nodes = pl.DataFrame({"id": ids, "score": [1, 2, 3, None]},
                         schema={"id": id_dtype, "score": pl.Int64})
    edges = pl.DataFrame({"src": ids[:3], "dst": ids[1:]},
                         schema={"src": id_dtype, "dst": id_dtype})
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


def _pairs(frame, a="a", b="b"):
    if hasattr(frame, "to_pandas"):
        frame = frame.to_pandas()
    return sorted((int(x), int(y)) for x, y in zip(frame[a], frame[b]))


EXPECTED = [(BIG, BIG + 1), (BIG + 1, BIG + 2)]


@pytest.mark.parametrize("id_dtype", [pl.Int64, pl.UInt64])
@pytest.mark.parametrize("engine", ["pandas", "auto"])
def test_cypher_same_path_where_on_polars_input(engine, id_dtype):
    q = "MATCH (a)-[r]->(b) WHERE a.score < b.score RETURN a.id AS a, b.id AS b"
    assert _pairs(_graph(id_dtype).gfql(q, engine=engine)._nodes) == EXPECTED


@pytest.mark.parametrize("id_dtype", [pl.Int64, pl.UInt64])
def test_native_chain_same_path_where_on_polars_input(id_dtype):
    g = _graph(id_dtype)
    out = g.gfql([n(name="a"), e_forward(name="r"), n(name="b")], engine="pandas",
                 where=[compare(col("a", "score"), "<", col("b", "score"))])
    edges = out._edges
    assert isinstance(edges, pd.DataFrame)
    assert _pairs(edges, "src", "dst") == EXPECTED


def test_explicit_polars_still_declines_same_path_where():
    q = "MATCH (a)-[r]->(b) WHERE a.score < b.score RETURN a.id AS a, b.id AS b"
    with pytest.raises(NotImplementedError, match="same-path"):
        _graph(pl.Int64).gfql(q, engine="polars")
