"""#3150: ORDER BY a projected scalar that is named like a MATCH alias.

``RETURN count(p) AS n, c.city AS p ... ORDER BY p`` names an output after a MATCH alias.
ORDER BY resolves against the projected columns first, so it must sort the projected
scalar, not the node identity. Lowering rewrote the item to ``p.__gfql_node_id__``, which
the row pipeline refused ("property access requires a graph element alias"), and the
two-star grouped fast path merged two columns both called ``p`` ("The column label 'p' is
not unique").

openCypher null placement is pinned too: ASC puts nulls last, DESC puts them first.
"""

import os

import pandas as pd
import pytest

import graphistry

try:
    import polars
except ImportError:
    polars = None

ENGINES = [
    "pandas",
    pytest.param("polars", marks=pytest.mark.skipif(polars is None, reason="polars not installed")),
    pytest.param(
        "polars-gpu",
        marks=[
            pytest.mark.skipif(polars is None, reason="polars not installed"),
            pytest.mark.skipif(
                os.environ.get("TEST_POLARS_GPU") != "1",
                reason="requires actual polars-gpu",
            ),
        ],
    ),
    pytest.param(
        "cudf",
        marks=pytest.mark.skipif(os.environ.get("TEST_CUDF") != "1", reason="cudf tests need TEST_CUDF=1"),
    ),
]

# p1 and p2 are :P; c1 and c2 are :C, and only c2 has a city. p1 likes i1 and is in c2,
# p2 likes i1 and is in c1, so each city group counts exactly one person.
NODES = pd.DataFrame(
    {
        "id": [1, 2, 3, 4, 5],
        "kind": list("PPICC"),
        "city": [None, None, None, "b", None],
    }
)
EDGES = pd.DataFrame(
    {
        "s": [1, 2, 1, 2],
        "d": [3, 3, 4, 5],
        "type": ["LIKES", "LIKES", "IN", "IN"],
    }
)

MATCH = "MATCH (p {kind:'P'})-[:LIKES]->(i {kind:'I'}), (p)-[:IN]->(c {kind:'C'}) "


def _graph(engine):
    if engine in {"polars", "polars-gpu"}:
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(NODES), pl.from_pandas(EDGES)
    elif engine == "cudf":
        cudf = pytest.importorskip("cudf")
        nodes, edges = cudf.from_pandas(NODES), cudf.from_pandas(EDGES)
    else:
        nodes, edges = NODES.copy(), EDGES.copy()
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _rows(engine, query, column="p"):
    frame = _graph(engine).gfql(query, engine=engine)._nodes
    if hasattr(frame, "to_pandas"):
        frame = frame.to_pandas()
    records = frame.to_dict(orient="records") if isinstance(frame, pd.DataFrame) else frame.to_dicts()
    out = []
    for record in records:
        city = record[column]
        out.append((None if city is None or pd.isna(city) else city, int(record["n"])))
    return out


@pytest.mark.parametrize("engine", ENGINES)
def test_order_by_a_projected_scalar_named_like_a_match_alias(engine):
    assert _rows(engine, MATCH + "RETURN count(p) AS n, c.city AS p ORDER BY p ASC") == [
        ("b", 1),
        (None, 1),
    ]


@pytest.mark.parametrize("engine", ENGINES)
def test_limit_after_that_order_by_keeps_the_first_group(engine):
    assert _rows(engine, MATCH + "RETURN count(p) AS n, c.city AS p ORDER BY p ASC LIMIT 1") == [("b", 1)]


@pytest.mark.parametrize("engine", ENGINES)
def test_desc_puts_the_null_first(engine):
    assert _rows(engine, MATCH + "RETURN count(p) AS n, c.city AS p ORDER BY p DESC") == [
        (None, 1),
        ("b", 1),
    ]


@pytest.mark.parametrize("engine", ENGINES)
def test_the_same_projection_under_another_name_answers_the_same(engine):
    # Control: an output name that is not a MATCH alias already worked, and it has to keep
    # answering the same rows as the aliased shape above.
    assert _rows(engine, MATCH + "RETURN count(p) AS n, c.city AS city ORDER BY city ASC", column="city") == [
        ("b", 1),
        (None, 1),
    ]


@pytest.mark.parametrize("engine", ENGINES)
def test_order_by_the_aggregate_beside_that_alias(engine):
    assert _rows(engine, MATCH + "RETURN count(p) AS n, c.city AS p ORDER BY n DESC, p ASC") == [
        ("b", 1),
        (None, 1),
    ]
