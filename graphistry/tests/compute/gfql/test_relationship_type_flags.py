"""Relationship type alternation on edge tables with label flags."""
from collections import Counter
from typing import Counter as CounterT, Dict, List, Optional, Tuple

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


_N = None
_SHAPE_EDGES: Dict[str, List[Tuple[int, int, Optional[bool], Optional[bool]]]] = {
    "A": [(1, 2, True, False), (2, 3, False, True), (3, 1, True, True), (1, 3, False, False), (2, 2, True, False)],
    "B": [(1, 2, True, _N), (1, 2, _N, True), (2, 1, False, False), (3, 3, True, True)],
}
_PAIR = " RETURN a.id AS x, b.id AS y"
_A_ANY = [(1, 2), (2, 3), (3, 1), (2, 2)]
_B_ANY = [(1, 2), (1, 2), (3, 3)]
_ZEROS = [(1, 1), (2, 2), (3, 3), (4, 4)]
_Bag = List[Tuple[int, int]]
_SHAPES: Dict[str, Tuple[str, _Bag, _Bag]] = {
    "reverse": ("MATCH (a)<-[:R|S]-(b)", [(2, 1), (3, 2), (1, 3), (2, 2)], [(2, 1), (2, 1), (3, 3)]),
    "undirected": (
        "MATCH (a)-[:R|S]-(b)",
        [(1, 2), (2, 1), (2, 3), (3, 2), (3, 1), (1, 3), (2, 2)],
        [(1, 2), (2, 1), (1, 2), (2, 1), (3, 3)],
    ),
    "duplicate": ("MATCH (a)-[:R|R]->(b)", [(1, 2), (3, 1), (2, 2)], [(1, 2), (3, 3)]),
    "one_or_two": ("MATCH (a)-[:R|S*1..2]->(b)", _A_ANY + [(1, 3), (1, 2), (2, 1), (3, 2), (2, 3)], _B_ANY),
    "zero_or_one": ("MATCH (a)-[:R|S*0..1]->(b)", _ZEROS + _A_ANY, _ZEROS + _B_ANY),
    "property_in": ("MATCH (a)-[r]->(b) WHERE r.type IN ['R', 'S']", _A_ANY, _B_ANY),
}


def _shape_graph(mode: str, which: str) -> Plotter:
    rows = _SHAPE_EDGES[which]
    nodes = pd.DataFrame({"id": [1, 2, 3, 4]})
    edges = pd.DataFrame({
        "s": [r[0] for r in rows], "d": [r[1] for r in rows],
        "label__R": pd.array([r[2] for r in rows], dtype="boolean"),
        "label__S": pd.array([r[3] for r in rows], dtype="boolean"),
    })
    if mode == "pandas":
        graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    else:
        pl = pytest.importorskip("polars")
        n, e = pl.from_pandas(nodes), pl.from_pandas(edges)
        graph = graphistry.nodes(n.lazy() if mode == "lazy" else n, "id").edges(
            e.lazy() if mode == "lazy" else e, "s", "d"
        )
    assert isinstance(graph, Plotter)
    return graph


def _pairs(graph: Plotter, query: str, mode: str, **options: str) -> "CounterT[Tuple[int, int]]":
    out = graph.gfql(query + _PAIR, engine="pandas" if mode == "pandas" else "polars", **options)._nodes
    if mode != "pandas" and isinstance(out, pytest.importorskip("polars").LazyFrame):
        out = out.collect()
    return Counter(zip(out["x"].to_list(), out["y"].to_list()))


@pytest.mark.parametrize("mode", ["pandas", "polars", "lazy"])
@pytest.mark.parametrize("which", ["A", "B"])
@pytest.mark.parametrize("shape", sorted(_SHAPES))
def test_alternation_sibling_shapes(mode: str, which: str, shape: str) -> None:
    query, on_a, on_b = _SHAPES[shape]
    assert _pairs(_shape_graph(mode, which), query, mode) == Counter(on_a if which == "A" else on_b)


@pytest.mark.parametrize("mode", ["pandas", "polars", "lazy"])
def test_alternation_unknown_types_only(mode: str) -> None:
    graph = _shape_graph(mode, "A")
    assert not _pairs(graph, "MATCH (a)-[:Z|Y]->(b)", mode, strict="quiet")
    assert _pairs(graph, "MATCH (a)-[:R|S]->(b)", mode, strict="quiet") == Counter(_A_ANY)


@pytest.mark.parametrize("mode", ["pandas", "polars"])
@pytest.mark.parametrize("which", ["A", "B"])
def test_alternation_with_forced_resident_indexes(mode: str, which: str) -> None:
    graph = _shape_graph(mode, which).gfql_index_all(engine=mode)
    for seed in (1, 3):
        want = Counter(p for p in (_A_ANY if which == "A" else _B_ANY) if p[0] == seed)
        assert _pairs(graph, f"MATCH (a {{id: {seed}}})-[:R|S]->(b)", mode, index_policy="force") == want


@pytest.mark.parametrize("mode", ["pandas", "polars"])
def test_type_membership_without_flag_columns_warns_once(mode: str) -> None:
    import warnings

    nodes = pd.DataFrame({"id": [1, 2, 3]})
    edges = pd.DataFrame({"s": [1, 2], "d": [2, 3]})
    if mode == "pandas":
        graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    else:
        pl = pytest.importorskip("polars")
        graph = graphistry.nodes(pl.from_pandas(nodes), "id").edges(pl.from_pandas(edges), "s", "d")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = graph.gfql("MATCH (a)-[:X|Y|Z]->(b) RETURN b.id AS v", engine=mode)._nodes
    assert len(out) == 0
    absent = [str(w.message) for w in caught if "absent" in str(w.message)]
    assert len(absent) <= 1, absent
