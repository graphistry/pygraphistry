"""Regression tests for #3314: OPTIONAL MATCH on edges-only graphs."""
import pandas as pd
import pytest

import graphistry

from .polars_test_utils import to_pandas_any

pl = pytest.importorskip("polars")

QUERY = "MATCH (a) OPTIONAL MATCH (a)-[]->(b) RETURN a.id AS a, b.id AS b ORDER BY a"
EDGES_PD = pd.DataFrame({"s": [1], "d": [2]})
NODES_PD = pd.DataFrame({"id": [1, 2]})


def _records(g) -> list:
    df = to_pandas_any(g._nodes).sort_values("a").reset_index(drop=True)
    return [
        (int(row["a"]), None if pd.isna(row["b"]) else int(row["b"]))
        for _, row in df.iterrows()
    ]


@pytest.mark.parametrize("kind", ["pandas", "polars_df", "polars_lazy"])
def test_optional_match_edges_only_matches_explicit_nodes(kind: str) -> None:
    if kind == "pandas":
        edges_only = graphistry.edges(EDGES_PD, "s", "d")
        explicit = graphistry.nodes(NODES_PD, "id").edges(EDGES_PD, "s", "d")
        engine = "pandas"
    elif kind == "polars_df":
        edges_only = graphistry.edges(pl.from_pandas(EDGES_PD), "s", "d")
        explicit = graphistry.nodes(pl.from_pandas(NODES_PD), "id").edges(
            pl.from_pandas(EDGES_PD), "s", "d"
        )
        engine = "polars"
    else:
        edges_only = graphistry.edges(pl.from_pandas(EDGES_PD).lazy(), "s", "d")
        explicit = graphistry.nodes(pl.from_pandas(NODES_PD).lazy(), "id").edges(
            pl.from_pandas(EDGES_PD).lazy(), "s", "d"
        )
        engine = "polars"

    expected = [(1, 2), (2, None)]
    assert _records(explicit.gfql(QUERY, engine=engine)) == expected
    assert _records(edges_only.gfql(QUERY, engine=engine)) == expected
