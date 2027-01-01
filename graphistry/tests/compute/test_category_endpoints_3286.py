"""Edge endpoints with a pandas category dtype give the same result as plain ones, also when their categories differ."""

from __future__ import annotations

from typing import Any, Callable, Dict, List

import pandas as pd
import pytest

import graphistry
from graphistry import e_undirected, n
from graphistry.Plottable import Plottable
from graphistry.compute.dataframe_utils import comparable_endpoints

# Node 1 is only a source and node 3 only a destination, so the two columns get different categories.
EDGES = pd.DataFrame({"s": [1, 1, 2, 2], "d": [2, 3, 3, 2], "w": [5, 6, 7, 8]})

RUNS: Dict[str, Callable[[Plottable], Plottable]] = {
    "get_degrees": lambda g: g.get_degrees(),
    "prune_self_edges": lambda g: g.prune_self_edges(),
    "get_topological_levels": lambda g: g.get_topological_levels(),
    "undirected hops": lambda g: g.gfql([n(), e_undirected(hops=2), n()]),
    "undirected range": lambda g: g.gfql("MATCH (a)-[*1..2]-(b) RETURN DISTINCT b"),
}


def _rows(frame: pd.DataFrame) -> List[str]:
    return sorted(map(repr, frame.astype(object).where(frame.notna(), None).values.tolist()))


@pytest.mark.parametrize("ids", [{1: 1, 2: 2, 3: 3}, {1: "a", 2: "b", 3: "c"}], ids=["int", "str"])
@pytest.mark.parametrize("with_nodes", [True, False])
@pytest.mark.parametrize("name", list(RUNS))
def test_same_result_as_plain_endpoints(name: str, with_nodes: bool, ids: Dict[int, Any]) -> None:
    edges = EDGES.assign(s=EDGES["s"].map(ids), d=EDGES["d"].map(ids))
    categories = edges.astype({"s": "category", "d": "category"})
    assert categories["s"].dtype != categories["d"].dtype

    def run(frame: pd.DataFrame) -> Plottable:
        g = graphistry.edges(frame, "s", "d")
        if with_nodes:
            g = g.nodes(pd.DataFrame({"id": list(ids.values()), "kind": ["x", "y", "x"]}), "id")
        return RUNS[name](g)

    expected, result = run(edges), run(categories)
    assert _rows(result._nodes) == _rows(expected._nodes) if expected._nodes is not None else result._nodes is None
    assert _rows(result._edges) == _rows(expected._edges)


def test_a_missing_endpoint_is_not_a_self_edge() -> None:
    edges = pd.DataFrame({"s": [1, None, None], "d": [1, 2, None]}).astype("category")
    assert graphistry.edges(edges, "s", "d").prune_self_edges()._edges.index.tolist() == [1, 2]


def test_large_ids_stay_exact_beside_a_missing_endpoint() -> None:
    big = 2 ** 53
    source = pd.Categorical.from_codes([0, 0, -1], categories=[big])
    destination = pd.Categorical.from_codes([1, 0, 0], categories=[big, big + 1])
    g = graphistry.edges(pd.DataFrame({"s": source, "d": destination}), "s", "d")
    assert g.prune_self_edges()._edges.index.tolist() == [0, 2]


@pytest.mark.parametrize("first", [1, 2 ** 53], ids=["small", "past 2^53"])
@pytest.mark.parametrize("same_categories", [True, False])
def test_a_missing_endpoint_keeps_the_other_ids_exact(same_categories: bool, first: int) -> None:
    ids = [first, first + 1, first + 2]
    source = pd.Categorical.from_codes([0, 0, 1, -1], categories=ids if same_categories else ids[:2])
    destination = pd.Categorical.from_codes([1, 2, 2, 2], categories=ids)
    g = graphistry.edges(pd.DataFrame({"s": source, "d": destination}), "s", "d")
    assert len(g.prune_self_edges()._edges) == 4

    def by_id(frame: pd.DataFrame, columns: List[str]) -> Dict[int, List[int]]:
        return {row[0]: row[1:] for row in frame.dropna(subset=["id"])[["id"] + columns].astype(object).values.tolist()}

    degrees, levels = g.get_degrees()._nodes, g.get_topological_levels(allow_cycles=True)._nodes
    assert by_id(degrees, ["degree_in", "degree_out"]) == {ids[0]: [0, 2], ids[1]: [1, 1], ids[2]: [3, 0]}
    assert by_id(levels, ["level"]) == {ids[0]: [0], ids[1]: [1], ids[2]: [2]}
    assert len(degrees) == len(levels) == 4


def test_equal_categories_are_not_converted() -> None:
    edges = EDGES.astype({"s": pd.CategoricalDtype([1, 2, 3]), "d": pd.CategoricalDtype([3, 2, 1])})
    assert comparable_endpoints(edges, "s", "d") is edges


def test_the_edge_table_keeps_its_dtypes() -> None:
    edges = EDGES.astype({"s": "category", "d": "category"})
    pruned = graphistry.edges(edges, "s", "d").prune_self_edges()._edges
    assert pruned.dtypes.tolist() == edges.dtypes.tolist()


def test_plain_pruning_skips_endpoint_conversion(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    def unexpected(*args: Any) -> None:
        pytest.fail("ordinary endpoints should compare directly")

    monkeypatch.setattr(importlib.import_module("graphistry.compute.ComputeMixin"), "comparable_endpoints", unexpected)
    assert graphistry.edges(EDGES, "s", "d").prune_self_edges()._edges.index.tolist() == [0, 1, 2]


def test_pruning_preserves_unrelated_comparison_errors() -> None:
    class Uncomparable:
        def __ne__(self, other: object) -> bool:
            raise TypeError("unsupported endpoint")

    frame = pd.DataFrame({"s": [Uncomparable()], "d": [Uncomparable()]})
    with pytest.raises(TypeError, match="unsupported endpoint"):
        graphistry.edges(frame, "s", "d").prune_self_edges()
