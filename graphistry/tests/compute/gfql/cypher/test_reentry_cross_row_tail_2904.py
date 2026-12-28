"""The tail of a ``MATCH`` after ``WITH`` reads all carried rows together, not one carried row at a time (#2904)."""
from typing import Any, List

import pandas as pd
import pytest

import graphistry
import graphistry.compute.gfql_unified as gfql_unified

ENGINES = ["pandas", "polars"]
SCALAR = "MATCH (a) WITH a.id AS k MATCH (b) "
NODE = "MATCH (a) WITH a MATCH (b) "


def _graph(engine: str) -> Any:
    nodes = pd.DataFrame({"id": [1, 2, 3], "p": [1, 1, 2]})
    edges = pd.DataFrame({"s": [1, 2], "d": [2, 3]})
    if engine == "polars":
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _rows(graph: Any, query: str, engine: str) -> Any:
    table = graph.gfql(query, engine=engine)._nodes
    return table if isinstance(table, pd.DataFrame) else table.to_pandas()


# three carried rows, three matches each
CASES = [
    (SCALAR + "RETURN b.id AS v ORDER BY v", [1, 1, 1, 2, 2, 2, 3, 3, 3]),
    (SCALAR + "RETURN b.id AS v ORDER BY v DESC LIMIT 4", [3, 3, 3, 2]),
    (SCALAR + "RETURN b.id AS v ORDER BY v SKIP 2 LIMIT 3", [1, 2, 2]),
    (SCALAR + "RETURN b.id AS v ORDER BY v SKIP 7", [3, 3]),
    (SCALAR + "RETURN DISTINCT b.id AS v ORDER BY v", [1, 2, 3]),
    (SCALAR + "RETURN DISTINCT b.id AS v ORDER BY v SKIP 1 LIMIT 1", [2]),
    (SCALAR + "RETURN count(*) AS v", [9]),
    (SCALAR + "RETURN count(*) + 1 AS v", [10]),
    (SCALAR + "RETURN count(*) AS v ORDER BY v LIMIT 1", [9]),
    (SCALAR + "RETURN count(DISTINCT b.id) AS v", [3]),
    (SCALAR + "WITH b.id AS x ORDER BY x DESC LIMIT 2 RETURN x AS v", [3, 3]),
    (SCALAR + "WITH DISTINCT b.p AS x RETURN count(*) AS v", [2]),
    (SCALAR + "UNWIND [1, 2] AS u RETURN u AS v ORDER BY v LIMIT 3", [1, 1, 1]),
    (NODE + "RETURN count(*) AS v", [9]),
    (NODE + "RETURN count(*) + 1 AS v", [10]),
    ("MATCH (a) WITH a.id AS k MATCH (b {id: 99}) RETURN count(*) AS v", [0]),
]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("query,expected", CASES)
def test_tail_reads_all_carried_rows(engine: str, query: str, expected: List[int]) -> None:
    assert _rows(_graph(engine), query, engine)["v"].tolist() == expected


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("tail,size", [("RETURN b.id AS v LIMIT 4", 4), ("RETURN DISTINCT b AS v", 3)])
def test_unordered_tail_sizes(engine: str, tail: str, size: int) -> None:
    assert len(_rows(_graph(engine), SCALAR + tail, engine)) == size


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("tail,per_row", [
    ("RETURN DISTINCT b.p AS v", 2),
    ("RETURN b.id AS v LIMIT 1", 1),
    ("RETURN b.id AS v ORDER BY v LIMIT 1", 1),
    ("RETURN b.id AS v ORDER BY v SKIP 1 LIMIT 1", 2),
    ("RETURN count(*) AS v", 1),
])
def test_each_carried_row_hands_on_only_what_the_tail_needs(
    engine: str, tail: str, per_row: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    handed: List[int] = []
    union = gfql_unified._union_scalar_reentry_results

    def _spy(results: Any, **kwargs: Any) -> Any:
        handed.append(sum(len(result._nodes) for result in results))
        return union(results, **kwargs)

    monkeypatch.setattr(gfql_unified, "_union_scalar_reentry_results", _spy)

    _rows(_graph(engine), SCALAR + tail, engine)

    assert handed == [3 * per_row]


# whole nodes: rows from different carried rows are the same node
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("query,size", [
    (SCALAR + "RETURN DISTINCT b AS v", 3),
    (SCALAR + "RETURN DISTINCT b AS v, k AS k", 9),
    (SCALAR + "WITH DISTINCT b RETURN count(*) AS n", 1),
    (NODE + "RETURN DISTINCT b AS v", 3),
])
def test_distinct_whole_nodes_ignores_which_row_carried_them(engine: str, query: str, size: int) -> None:
    out = _rows(_graph(engine), query, engine)
    assert len(out) == size
    if "count" in query:
        assert out["n"].tolist() == [3]


# pandas only: polars declines a whole node beside an expression
@pytest.mark.parametrize("tail,size", [("RETURN DISTINCT b AS v, k + 1 AS j", 9), ("RETURN DISTINCT b AS v, 7 AS j", 3)])
def test_distinct_whole_nodes_keeps_the_carried_values_it_reads(tail: str, size: int) -> None:
    assert len(_rows(_graph("pandas"), SCALAR + tail, "pandas")) == size
