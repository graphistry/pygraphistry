"""Regression tests for #3217: GFQL pandas min/max and categorical grouping parity with Polars."""

import pandas as pd
import pytest

import graphistry

_EDGES = pd.DataFrame({"s": [0, 0, 0, 1, 1, 1, 2], "d": [1, 2, 3, 3, 4, 5, 4]})
_TEXT = ["pear", "apple", "fig", "apple", None, "zebra"]

_EXPECTED_GROUPED_TEXT = [
    {"k": 0, "lo": "apple", "hi": "fig"},
    {"k": 1, "lo": "apple", "hi": "zebra"},
    {"k": 2, "lo": None, "hi": None},
]
_EXPECTED_GLOBAL_TEXT = [{"lo": "apple", "hi": "zebra"}]
_EXPECTED_GROUPED_NUM = [
    {"k": 0, "lo": 1, "hi": 2},
    {"k": 1, "lo": 1, "hi": 9},
    {"k": 2, "lo": None, "hi": None},
]
_EXPECTED_GLOBAL_NUM = [{"lo": 1, "hi": 9}]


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


def _cat_group_sort_key(row):
    return (row["v"] is None, "" if row["v"] is None else row["v"])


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
    if sort_keys:
        pd_rows.sort(key=lambda r: tuple(r[k] for k in sort_keys))
        expected = _EXPECTED_GROUPED_NUM if kind == "numeric_cat_unordered" else _EXPECTED_GROUPED_TEXT
    else:
        expected = _EXPECTED_GLOBAL_NUM if kind == "numeric_cat_unordered" else _EXPECTED_GLOBAL_TEXT
    assert pd_rows == expected

    pytest.importorskip("polars")
    pl_rows = _run(_make_values(kind), query, "polars")
    if sort_keys:
        pl_rows.sort(key=lambda r: tuple(r[k] for k in sort_keys))
    assert pd_rows == pl_rows


def test_group_by_categorical_omits_unused_categories():
    query = "MATCH (a)-[]->(b) RETURN b.v AS v, count(*) AS c"
    pd_rows = _run(_make_values("text_cat_unordered"), query, "pandas")
    pd_rows.sort(key=_cat_group_sort_key)
    assert all(row["v"] != "pear" for row in pd_rows)
    assert pd_rows == [
        {"v": "apple", "c": 3},
        {"v": "fig", "c": 1},
        {"v": "zebra", "c": 1},
        {"v": None, "c": 2},
    ]

    pytest.importorskip("polars")
    pl_rows = _run(_make_values("text_cat_unordered"), query, "polars")
    pl_rows.sort(key=_cat_group_sort_key)
    assert pd_rows == pl_rows
