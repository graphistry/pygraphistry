"""#3182 typed pattern combined with ``WHERE r.type IN [...]`` on ``label__`` flag tables.

THE BUG: when edge types live as boolean ``label__<TYPE>`` columns (no scalar ``type``
column), the query that combines a typed pattern with a WHERE membership on ``r.type``
returned NO rows plus a UserWarning ``column "type" is absent in edge dataframe``::

    MATCH (a {id: 1})-[r:R]->(b) WHERE r.type IN ['R', 'S'] RETURN b.id AS v ORDER BY v

ROOT CAUSE: the membership peel merges ``r.type IN ['R', 'S']`` into the pattern's
existing ``type: 'R'`` filter as ``AllOf(eq('R'), is_in(['R', 'S']))``. The flag-column
mirror rewrite in ``filter_by_dict.resolve_filter_column`` only fires for a raw ``str``
value, so the merged predicate looked for a scalar ``type`` column, found none, and
resolved to null under warn/quiet strictness -- dropping every row. ``type == 'R' AND
type IN ['R', 'S']`` with ``'R'`` in the list is just ``type == 'R'``; keeping the raw
scalar lets both table kinds resolve it (scalar ``type`` column directly, ``label__R``
flag via the mirror rewrite), with scalar-column precedence unchanged.

CONTROLS: the same combined query on an equivalent table WITH a scalar ``type`` column
must keep returning the same rows (existing behavior must not regress), and the typed
pattern alone on the flag table pins the raw-scalar resolution the fix relies on.

ENGINES: pandas and polars run everywhere; cudf / polars-gpu are parametrized and
SKIPPED with a named reason off-GPU (the dgx sweep is their gate).
"""
import warnings

import pandas as pd
import pytest

import graphistry

from .polars_test_utils import to_pandas_any

pl = pytest.importorskip("polars")

ALL_ENGINES = ["pandas", "polars", "cudf", "polars-gpu"]


def _require_engine(engine: str) -> None:
    """Skip with a NAMED reason so an absent GPU stack is visible in the report, not silent."""
    if engine == "cudf":
        pytest.importorskip("cudf", reason="cudf engine lane requires a GPU box (--gpus all)")
    if engine == "polars-gpu":
        pytest.importorskip("cudf", reason="polars-gpu lane requires a GPU box (--gpus all)")
        import importlib.util
        if importlib.util.find_spec("cudf_polars") is None:
            pytest.skip("polars-gpu lane requires cudf_polars (RAPIDS 26.02+ image)")


def _frame(pdf: pd.DataFrame, engine: str):
    if engine in ("polars", "polars-gpu"):
        return pl.from_pandas(pdf)
    if engine == "cudf":
        import cudf
        return cudf.from_pandas(pdf)
    return pdf


# --- FIXTURES + hand-computed oracles ---------------------------------------------------------
#
# Flag table: edge types as boolean label__<TYPE> columns, NO scalar "type" column.
#   (1->2) label__R only        -> pattern :R matches; membership [R,S] matches
#   (1->3) label__S only        -> pattern :R does NOT match
#   (1->4) label__R and label__S -> pattern :R matches; membership [R,S] matches
#   (1->5) neither              -> no match
#   => combined query returns v = [2, 4]; typed pattern alone also returns [2, 4].
FLAG_NODES = pd.DataFrame({"id": [1, 2, 3, 4, 5]})
FLAG_EDGES = pd.DataFrame({
    "src": [1, 1, 1, 1],
    "dst": [2, 3, 4, 5],
    "w": [1, 5, 9, 7],
    "label__R": [True, False, True, False],
    "label__S": [False, True, True, False],
})

# Scalar control: the same shape with a scalar "type" column instead of flag columns.
#   type = R, S, R, S for dst = 2, 3, 4, 5
#   => pattern type == 'R' selects dst 2 and 4; membership [R, S] keeps both => [2, 4].
SCALAR_EDGES = pd.DataFrame({
    "src": [1, 1, 1, 1],
    "dst": [2, 3, 4, 5],
    "w": [1, 5, 9, 7],
    "type": ["R", "S", "R", "S"],
})

COMBINED_QUERY = (
    "MATCH (a {id: 1})-[r:R]->(b) WHERE r.type IN ['R', 'S'] RETURN b.id AS v ORDER BY v"
)
COMBINED_EQ_QUERY = (
    "MATCH (a {id: 1})-[r:R]->(b) WHERE r.type = 'R' RETURN b.id AS v ORDER BY v"
)
CONTRADICTORY_EQ_QUERY = (
    "MATCH (a {id: 1})-[r:R]->(b) WHERE r.type = 'S' RETURN b.id AS v ORDER BY v"
)
TYPED_ONLY_QUERY = "MATCH (a {id: 1})-[r:R]->(b) RETURN b.id AS v ORDER BY v"


def _bind(engine: str, edges: pd.DataFrame):
    return (graphistry
            .nodes(_frame(FLAG_NODES, engine), "id")
            .edges(_frame(edges, engine), "src", "dst"))


def _values(g) -> list:
    return list(to_pandas_any(g._nodes)["v"])


def _run(engine: str, edges: pd.DataFrame, query: str) -> list:
    _require_engine(engine)
    g = _bind(engine, edges)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = g.gfql(query, engine=engine)
    absent_warnings = [str(w.message) for w in caught if "absent" in str(w.message)]
    assert absent_warnings == [], f"unexpected absent-column warnings: {absent_warnings}"
    return _values(out)


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_typed_pattern_with_where_type_membership_on_flag_table(engine):
    """#3182: the combined query must return [2, 4] on the label__ flag table."""
    assert _run(engine, FLAG_EDGES, COMBINED_QUERY) == [2, 4]


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_typed_pattern_with_where_type_membership_on_scalar_type_column(engine):
    """Control: the same combined query on a scalar ``type`` column keeps returning [2, 4]."""
    assert _run(engine, SCALAR_EDGES, COMBINED_QUERY) == [2, 4]


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_typed_pattern_alone_on_flag_table(engine):
    """Control: the typed pattern alone resolves on flag tables (raw-scalar mirror rewrite)."""
    assert _run(engine, FLAG_EDGES, TYPED_ONLY_QUERY) == [2, 4]


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_typed_pattern_with_where_type_eq_on_flag_table(engine):
    """Follow-up to #3182: -[r:R]-> WHERE r.type = 'R' must return [2, 4] on flag tables."""
    assert _run(engine, FLAG_EDGES, COMBINED_EQ_QUERY) == [2, 4]


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_typed_pattern_with_where_type_eq_on_scalar_type_column(engine):
    """Control: -[r:R]-> WHERE r.type = 'R' keeps returning [2, 4] on scalar type column."""
    assert _run(engine, SCALAR_EDGES, COMBINED_EQ_QUERY) == [2, 4]


@pytest.mark.parametrize("engine", ALL_ENGINES)
def test_typed_pattern_with_contradictory_where_type_eq_on_scalar_type_column(engine):
    """Control: -[r:R]-> WHERE r.type = 'S' still returns [] on scalar type column."""
    assert _run(engine, SCALAR_EDGES, CONTRADICTORY_EQ_QUERY) == []
