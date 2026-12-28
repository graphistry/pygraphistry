"""Regression tests for #3217: GFQL pandas min/max and categorical grouping parity with Polars."""

import pandas as pd
import pytest

import graphistry

pytest.importorskip("polars")

_EDGES = pd.DataFrame({"s": [0, 0, 0, 1, 1, 1, 2], "d": [1, 2, 3, 3, 4, 5, 4]})
_TEXT = ["pear", "apple", "fig", "apple", None, "zebra"]


def _make_values(kind: str):
    if kind == "text_with_null":
        return pd.Series(_TEXT, dtype=object)
    if kind == "text_cat_unordered":
        return pd.Categorical(_TEXT, categories=["zebra", "pear", "fig", "apple"])
    if kind == "text_cat_ordered":
        return pd.Categorical(_TEXT, categories=["zebra", "pear", "fig", "apple"], ordered=True)
    if kind == "numeric_cat_unordered":
        return pd.Categorical([3, 1, 2, 1, None, 9], categories=[9, 3, 2, 1])
    raise ValueError(kind)


def _run(values, query: str, engine: str):
    nodes = pd.DataFrame({"id": range(6), "v": values})
    out = graphistry.nodes(nodes, "id").edges(_EDGES, "s", "d").gfql(query, engine=engine)._nodes
    if engine == "polars":
        rows = out.to_dicts()
    else:
        rows = out.to_dict(orient="records")
    normalized = []
    for row in rows:
        item = {}
        for k, v in row.items():
            item[k] = None if pd.isna(v) else v
        normalized.append(item)
    return normalized


@pytest.mark.parametrize(
    "kind",
    [
        "text_with_null",
        "text_cat_unordered",
        "text_cat_ordered",
        "numeric_cat_unordered",
    ],
)
@pytest.mark.parametrize(
    "query,sort_keys",
    [
        ("MATCH (a)-[]->(b) RETURN a.id AS k, min(b.v) AS lo, max(b.v) AS hi", ("k",)),
        ("MATCH (a)-[]->(b) RETURN min(b.v) AS lo, max(b.v) AS hi", ()),
        (
            "MATCH (a)-[]->(b) WITH a.id AS k, min(b.v) AS lo, max(b.v) AS hi RETURN k, lo, hi",
            ("k",),
        ),
    ],
)
def test_min_max_pandas_matches_polars(kind: str, query: str, sort_keys):
    pd_rows = _run(_make_values(kind), query, "pandas")
    pl_rows = _run(_make_values(kind), query, "polars")
    if sort_keys:
        pd_rows.sort(key=lambda r: tuple(r[k] for k in sort_keys))
        pl_rows.sort(key=lambda r: tuple(r[k] for k in sort_keys))
    assert pd_rows == pl_rows


def test_group_by_categorical_omits_unused_categories():
    query = "MATCH (a)-[]->(b) RETURN b.v AS v, count(*) AS c"
    pd_rows = _run(_make_values("text_cat_unordered"), query, "pandas")
    pl_rows = _run(_make_values("text_cat_unordered"), query, "polars")
    key = lambda r: (r["v"] is None, "" if r["v"] is None else r["v"])
    pd_rows.sort(key=key)
    pl_rows.sort(key=key)
    assert pd_rows == pl_rows
    assert all(row["v"] != "pear" for row in pd_rows)
