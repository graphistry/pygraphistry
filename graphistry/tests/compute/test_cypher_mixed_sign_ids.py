"""Edges-only graph with int64 and uint64 endpoints: MATCH refuses ids that float64 would round, as 0.62.2 raised."""
from typing import Any, List

import numpy as np
import pandas as pd
import pytest

import graphistry

B = 2 ** 53
MATCHES = ["MATCH (a)-[]->(b) RETURN a.id AS a, b.id AS b", "MATCH (a)-[]->(b) WHERE a.id > 0 RETURN a.id AS a, b.id AS b"]
ROUNDED = {"signed above 2**53": ([B + 1], [B + 3]), "unsigned above 2**63": ([3], [2 ** 63 + 1]), "uint64 top": ([3], [2 ** 64 - 1])}
EXACT = {"small": ([1, 2], [2, 3]), "large but exact in float64": ([2 ** 54], [2 ** 54 + 4])}
ENGINES = ["pandas", "cudf"]


def graph(engine: str, src: List[int], dst: List[int], dst_dtype: str = "uint64") -> Any:
    edges = pd.DataFrame({"s": np.array(src, "int64"), "d": np.array(dst, dst_dtype)})
    if engine == "cudf":
        cudf = pytest.importorskip("cudf")
        return graphistry.edges(cudf.from_pandas(edges), "s", "d")
    return graphistry.edges(edges, "s", "d")


def pairs(result: Any) -> List[tuple]:
    frame = result._nodes
    frame = frame.to_pandas() if hasattr(frame, "to_pandas") else frame
    return sorted((int(a), int(b)) for a, b in frame.itertuples(index=False, name=None))


@pytest.mark.parametrize("query", MATCHES, ids=["return", "where"])
@pytest.mark.parametrize("name", list(ROUNDED))
@pytest.mark.parametrize("engine", ENGINES)
def test_match_refuses_ids_float64_would_round(engine: str, name: str, query: str) -> None:
    g = graph(engine, *ROUNDED[name])
    with pytest.raises(Exception, match="cannot be held exactly"):
        g.gfql(query, engine=engine)


@pytest.mark.parametrize("name", list(EXACT))
@pytest.mark.parametrize("engine", ENGINES)
def test_ids_that_stay_exact_still_match(engine: str, name: str) -> None:
    src, dst = EXACT[name]
    assert pairs(graph(engine, src, dst).gfql(MATCHES[0], engine=engine)) == sorted(zip(src, dst))


@pytest.mark.parametrize("engine", ENGINES)
def test_one_integer_type_keeps_large_ids(engine: str) -> None:
    g = graph(engine, [B + 1], [B + 3], "int64")
    assert pairs(g.gfql(MATCHES[0], engine=engine)) == [(B + 1, B + 3)]
