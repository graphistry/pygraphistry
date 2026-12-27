"""Relationship type alternation on edge tables with label flags."""
import pandas as pd
import pytest

import graphistry
from graphistry.plotter import Plotter
from graphistry.compute.exceptions import GFQLSchemaError, GFQLValidationError
from graphistry.compute.gfql_validate import gfql_validate


def _graph(mode: str, mixed: bool = False) -> Plotter:
    nodes = pd.DataFrame({"id": [1, 2, 3, 4, 5, 6]})
    edges = pd.DataFrame({
        "s": [1] * 5, "d": [2, 3, 4, 5, 6],
        "label__R": pd.array([True, False, True, None, False], dtype="boolean"),
        "label__S": pd.array([None, True, True, None, False], dtype="boolean"),
        "active": [True, True, False, True, True],
    })
    if mixed:
        edges["type"] = ["Q", "Q", "Q", "S", "R"]
    if mode == "pandas":
        graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
        assert isinstance(graph, Plotter)
        return graph
    pl = pytest.importorskip("polars")
    n, e = pl.from_pandas(nodes), pl.from_pandas(edges)
    graph = graphistry.nodes(n.lazy() if mode == "lazy" else n, "id").edges(
        e.lazy() if mode == "lazy" else e, "s", "d"
    )
    assert isinstance(graph, Plotter)
    return graph


@pytest.mark.parametrize("mode", ["pandas", "polars", "lazy"])
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("pattern", [":R|S", ":S|R", ":R|S {active: true}"])
def test_relationship_alternation(mode: str, mixed: bool, pattern: str) -> None:
    graph = _graph(mode, mixed)
    result = graph.gfql(
        f"MATCH (a)-[{pattern}]->(b) RETURN b.id AS v ORDER BY v",
        engine="pandas" if mode == "pandas" else "polars",
    )._nodes
    if mode == "lazy" and isinstance(result, pytest.importorskip("polars").LazyFrame):
        result = result.collect()
    expected = [5, 6] if mixed else ([2, 3] if "active" in pattern else [2, 3, 4])
    assert result["v"].to_list() == expected


def test_alternation_strict_missing_label() -> None:
    graph = _graph("pandas")
    query = "MATCH (a)-[:R|Missing]->(b) RETURN b.id AS v ORDER BY v"
    assert graph.gfql(query, strict="quiet")._nodes["v"].tolist() == [2, 4]
    with pytest.raises((GFQLSchemaError, GFQLValidationError)):
        gfql_validate(graph, query, strict="strict")
    with pytest.raises((GFQLSchemaError, GFQLValidationError)):
        graph.gfql(query, strict="strict")
