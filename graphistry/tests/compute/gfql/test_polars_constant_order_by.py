"""A constant ORDER BY key orders nothing (#2909)."""
import pandas as pd
import pytest

import graphistry
from graphistry.compute.ast import limit, order_by, rows

pl = pytest.importorskip("polars")

NODES = {"id": [3, 1, 2, 4], "x": [10, 30, 20, 30]}
KEYS = {
    "only": [("1", "asc")],
    "only_desc": [("1", "desc")],
    "two_constants": [("1", "asc"), ("'a'", "desc")],
    "constant_then_column": [("1", "asc"), ("id", "desc")],
    "column_then_constant": [("x", "asc"), ("1 + 1", "desc"), ("id", "asc")],
}
CYPHER = [
    "MATCH (n) RETURN n.id AS id ORDER BY 1",
    "MATCH (n) RETURN n.id AS id ORDER BY 1 DESC, id DESC",
    "MATCH (n) RETURN n.id AS id ORDER BY 'a' LIMIT 2",
    "MATCH (n) RETURN n.id AS id ORDER BY 1 + 1 DESC SKIP 1 LIMIT 2",
]


def _graph(engine, lazy=False):
    frame = pd.DataFrame(NODES)
    if engine == "pandas":
        return graphistry.nodes(frame, "id")
    nodes = pl.from_pandas(frame)
    return graphistry.nodes(nodes.lazy() if lazy else nodes, "id")


def _records(result):
    frame = result._nodes
    if isinstance(frame, pl.LazyFrame):
        frame = frame.collect()
    if not isinstance(frame, pd.DataFrame):
        frame = frame.to_pandas()
    return frame.to_dict("records")


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
@pytest.mark.parametrize("page", [None, 2], ids=["all", "limit"])
@pytest.mark.parametrize("name", sorted(KEYS))
def test_constant_order_by_key_matches_pandas(name, page, lazy) -> None:
    ops = [rows(), order_by(KEYS[name])] + ([] if page is None else [limit(page)])
    want = _records(_graph("pandas").gfql(ops, engine="pandas"))
    assert len(want) == (len(NODES["id"]) if page is None else page)
    assert _records(_graph("polars", lazy).gfql(ops, engine="polars")) == want


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
@pytest.mark.parametrize("query", CYPHER)
def test_cypher_constant_order_by_matches_pandas(query, lazy) -> None:
    want = _records(_graph("pandas").gfql(query, engine="pandas"))
    assert want
    assert _records(_graph("polars", lazy).gfql(query, engine="polars")) == want
