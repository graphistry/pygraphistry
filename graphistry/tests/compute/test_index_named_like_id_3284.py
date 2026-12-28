"""A pandas table indexed by its own id column (``set_index("id", drop=False)``) works like one that is not."""

from __future__ import annotations

from typing import Callable, Dict, List, Tuple

import pandas as pd
import pytest

import graphistry
from graphistry import e_undirected, n
from graphistry.Plottable import Plottable

NODES = pd.DataFrame({"id": ["a", "b", "c", "d"], "kind": ["x", "y", "x", "y"], "val": [1, 2, 3, 4]})
EDGES = pd.DataFrame({"eid": [10, 11, 12, 13], "s": ["a", "b", "c", "a"], "d": ["b", "c", "d", "c"], "w": [5, 6, 7, 8]})

INDEXED: Dict[str, Tuple[pd.DataFrame, pd.DataFrame]] = {
    "nodes by id": (NODES.set_index("id", drop=False), EDGES),
    "nodes by id and kind": (NODES.set_index(["id", "kind"], drop=False), EDGES),
    "edges by edge id": (NODES, EDGES.set_index("eid", drop=False)),
}

RUNS: Dict[str, Callable[[Plottable], Plottable]] = {
    "get_degrees": lambda g: g.get_degrees(),
    "hop": lambda g: g.hop(hops=1),
    "undirected hops": lambda g: g.hop(hops=2, direction="undirected"),
    "undirected chain": lambda g: g.gfql([n({"kind": "x"}), e_undirected(hops=2, name="hit"), n()]),
    "get_topological_levels": lambda g: g.get_topological_levels(),
    "collapse": lambda g: g.collapse(node="a", attribute="x", column="kind"),
    "Cypher MATCH": lambda g: g.gfql("MATCH (a)-[r]->(b) RETURN a.id AS a, r.w AS w, b.val AS val"),
    "Cypher OPTIONAL MATCH": lambda g: g.gfql("MATCH (a) OPTIONAL MATCH (a)-[r]->(b) RETURN a.id AS a, b.id AS b"),
    "Cypher degree": lambda g: g.gfql("CALL graphistry.degree()"),
}


def _graph(nodes: pd.DataFrame, edges: pd.DataFrame) -> Plottable:
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d", "eid")


def _rows(frame: pd.DataFrame) -> List[str]:
    return sorted(map(repr, frame.astype(object).where(frame.notna(), None).values.tolist()))


def _assert_same_result(run: Callable[[Plottable], Plottable], tables: str) -> None:
    expected = run(_graph(NODES, EDGES))
    result = run(_graph(*INDEXED[tables]))
    for frame, want in ((result._nodes, expected._nodes), (result._edges, expected._edges)):
        assert list(frame.columns) == list(want.columns)
        assert _rows(frame) == _rows(want)


@pytest.mark.parametrize("tables", list(INDEXED))
@pytest.mark.parametrize("name", list(RUNS))
def test_same_result_as_without_the_index(name: str, tables: str) -> None:
    _assert_same_result(RUNS[name], tables)


@pytest.mark.parametrize("tables", list(INDEXED))
def test_igraph_round_trip(tables: str) -> None:
    pytest.importorskip("igraph")
    _assert_same_result(lambda g: g.from_igraph(g.to_igraph()), tables)


def test_the_callers_index_keeps_its_name() -> None:
    nodes = NODES.set_index("id", drop=False)
    _graph(nodes, EDGES).get_degrees()
    assert nodes.index.name == "id"
