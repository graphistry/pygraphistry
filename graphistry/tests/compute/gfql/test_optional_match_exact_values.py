"""OPTIONAL MATCH: integers beyond 2**53 stay exact beside unmatched rows,."""
import pandas as pd
import pytest

import graphistry

B = 2 ** 53
QUERY = "MATCH (a) OPTIONAL MATCH (a)-[]->(b) RETURN a.id AS a, b.id AS b"


def cells(frame):
    pandas_frame = isinstance(frame, pd.DataFrame)
    raw = frame.astype(object).itertuples(index=False) if pandas_frame else frame.iter_rows()
    return sorted((tuple(None if v is None or pd.isna(v) else int(v) for v in row) for row in raw), key=repr)


def graph(engine, base, links):
    edges = pd.DataFrame({"s": [base + s for s, _ in links], "d": [base + d for _, d in links]}, dtype="int64")
    nodes = pd.DataFrame({"id": [base + 1, base + 3], "w": [base + 5, base + 7]}, dtype="int64")
    if engine == "polars":
        pl = pytest.importorskip("polars")
        edges, nodes = pl.from_pandas(edges), pl.from_pandas(nodes)
    return graphistry.edges(edges, "s", "d").nodes(nodes, "id")


@pytest.mark.parametrize("base", [B, -(2 ** 60), 1000])
@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_unmatched_rows_keep_exact_values(engine, base):
    g = graph(engine, base, [(1, 3)])
    assert cells(g.gfql(QUERY, engine=engine)._nodes) == sorted([(base + 1, base + 3), (base + 3, None)], key=repr)
    props = g.gfql("MATCH (a) OPTIONAL MATCH (a)-[]->(b) RETURN b.w AS w", engine=engine)._nodes
    assert cells(props) == sorted([(base + 7,), (None,)], key=repr)


@pytest.mark.parametrize("base,dtype", [(B, "int64"), (1000, "int64")])
def test_fully_matched_columns_keep_their_dtype(base, dtype):
    out = graph("pandas", base, [(1, 3), (3, 1)]).gfql(QUERY, engine="pandas")._nodes
    assert str(out["b"].dtype) == dtype


def test_small_unmatched_values_keep_the_float_column():
    out = graph("pandas", 1000, [(1, 3)]).gfql(QUERY, engine="pandas")._nodes
    assert str(out["b"].dtype) == "float64"
