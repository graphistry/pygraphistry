from __future__ import annotations

import pandas as pd
import pytest

import graphistry


QUERIES = [
    "MATCH (a)-[:F]->(b) WITH DISTINCT a, b MATCH (b)-[:F]->(c) RETURN count(*) AS n",
    "MATCH (a)-[:F]->(b) WITH a, b, count(*) AS m MATCH (b)-[:F]->(c) RETURN count(*) AS n",
    "MATCH (a)-[:F]->(b) WITH a, b MATCH (b)-[:F]->(c) RETURN count(*) AS n",
]


def _graph(engine: str):
    nodes = pd.DataFrame({"id": [1, 2, 3]})
    edges = pd.DataFrame({"s": [1, 3, 2], "d": [2, 2, 1], "type": ["F"] * 3})
    if engine == "polars":
        pl = pytest.importorskip("polars")
        nodes_df = pl.from_pandas(nodes)
        edges_df = pl.from_pandas(edges)
    else:
        nodes_df = nodes
        edges_df = edges
    return graphistry.nodes(nodes_df, "id").edges(edges_df, "s", "d")


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("query", QUERIES)
def test_with_whole_row_aliases_preserves_pair_multiplicity_before_reentry(
    engine: str, query: str
) -> None:
    result = _graph(engine).gfql(query, engine=engine)._nodes
    assert result["n"].to_list() == [3]
