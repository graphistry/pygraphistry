"""Edge endpoints with a pandas category dtype give the same result as plain ones, also when their categories differ."""

from __future__ import annotations

from typing import Any, Callable, Dict, List

import pandas as pd
import pytest

import graphistry
from graphistry import e_undirected, n
from graphistry.Plottable import Plottable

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


def test_the_edge_table_keeps_its_dtypes() -> None:
    edges = EDGES.astype({"s": "category", "d": "category"})
    pruned = graphistry.edges(edges, "s", "d").prune_self_edges()._edges
    assert pruned.dtypes.tolist() == edges.dtypes.tolist()
