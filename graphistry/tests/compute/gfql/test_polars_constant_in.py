"""A constant ``IN`` / ``NOT IN`` must give one value per row beside columns (#2903)."""
import pandas as pd
import pytest

import graphistry

pl = pytest.importorskip("polars")

CONSTANT_FORMS = [
    "1 IN [1, 2]", "3 IN [1, 2]", "-1 IN [1, 2]", "(1 + 1) IN [2]", "1 IN [1.0, 2]", "1.5 IN [1, 2]",
    "'a' IN ['a', 'b']", "'c' IN ['a', 'b']", "true IN [true]",
]
DECLINED_FORMS = ["1 IN []", "null IN [1]", "1 IN [1, null]", "1 IN ['a']"]
COLUMN_FORMS = ["n.x IN [1, 2]", "n.x IN [1.0]", "n.s IN ['a', 'b']"]
EXPRS = [form for base in CONSTANT_FORMS + COLUMN_FORMS for form in (base, f"NOT ({base})")]
ROW_COUNTS = [0, 1, 3]


def _graph(rows, engine):
    nodes = pl.DataFrame(
        {"id": list(range(rows)), "x": [1, 3, 2][:rows], "s": ["a", "c", "b"][:rows]},
        schema={"id": pl.Int64, "x": pl.Int64, "s": pl.String},
    )
    return graphistry.nodes(nodes if engine == "polars" else nodes.to_pandas(), "id")


def _column(result, name):
    frame = result._nodes
    if not isinstance(frame, pd.DataFrame):
        frame = frame.to_pandas()
    return [None if pd.isna(value) else value for value in frame[name].tolist()]


@pytest.mark.parametrize("rows", ROW_COUNTS)
@pytest.mark.parametrize("expr", EXPRS)
def test_constant_in_as_a_projection_matches_pandas(expr, rows) -> None:
    query = f"MATCH (n) RETURN n.id AS id, {expr} AS v ORDER BY id"
    want = _graph(rows, "pandas").gfql(query, engine="pandas")
    got = _graph(rows, "polars").gfql(query, engine="polars")
    assert _column(got, "id") == list(range(rows))
    assert _column(got, "v") == _column(want, "v")


@pytest.mark.parametrize("rows", ROW_COUNTS)
@pytest.mark.parametrize("expr", EXPRS)
def test_constant_in_as_a_filter_matches_pandas(expr, rows) -> None:
    query = f"MATCH (n) WHERE {expr} RETURN n.id AS id ORDER BY id"
    want = _graph(rows, "pandas").gfql(query, engine="pandas")
    got = _graph(rows, "polars").gfql(query, engine="polars")
    assert _column(got, "id") == _column(want, "id")


@pytest.mark.parametrize("expr", DECLINED_FORMS)
def test_unsupported_constant_in_declines_instead_of_crashing(expr) -> None:
    with pytest.raises(NotImplementedError):
        _graph(3, "polars").gfql(f"MATCH (n) RETURN n.id AS id, {expr} AS v", engine="polars")
