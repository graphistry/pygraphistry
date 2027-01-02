from typing import Dict, Hashable, Iterable, List, Mapping, Tuple

import pandas as pd
import pytest

import graphistry
from graphistry.constants import NODE
from graphistry.plugins.networkx.convert import (
    from_networkx,
    networkx2pandas,
    networkx_checkoverlap,
)


nx = pytest.importorskip("networkx")


def _plain(kind):
    G = kind()
    G.add_node("a", color="red")
    G.add_node("b")
    G.add_edge("a", "b", weight=1.5)
    G.add_edge("b", "c")
    return G


def _clashing(kind):
    G = kind()
    G.add_node("a", id="other", s="x")
    G.add_node("b")
    G.add_edge("a", "b", s="not-a", d="b", weight=2)
    G.add_edge("b", "a", d="elsewhere")
    return G


GRAPH_KINDS = [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
BUILDERS = [_plain, _clashing]


@pytest.mark.parametrize("kind", GRAPH_KINDS)
@pytest.mark.parametrize("build", BUILDERS)
def test_networkx2pandas_method_matches_module_function(kind, build):
    G = build(kind)
    edges, nodes = networkx2pandas(G, "id", "s", "d")
    method_edges, method_nodes = graphistry.bind(source="s", destination="d", node="id").networkx2pandas(G)
    pd.testing.assert_frame_equal(method_edges, edges)
    pd.testing.assert_frame_equal(method_nodes, nodes)


def test_networkx2pandas_returns_edges_then_nodes_with_the_given_names():
    edges, nodes = networkx2pandas(_plain(nx.DiGraph), "id", "s", "d")
    assert edges[["s", "d"]].to_dict("list") == {"s": ["a", "b"], "d": ["b", "c"]}
    assert edges["weight"].iloc[0] == 1.5
    assert pd.isna(edges["weight"].iloc[1])
    assert nodes["id"].tolist() == ["a", "b", "c"]
    assert nodes["color"].iloc[0] == "red"


def test_networkx2pandas_keeps_clashing_attributes_as_properties():
    edges, nodes = networkx2pandas(_clashing(nx.DiGraph), "id", "s", "d")
    assert nodes["id"].tolist() == ["a", "b"]
    assert nodes["id_property"].iloc[0] == "other"
    assert edges["s"].tolist() == ["a", "b"]
    assert edges["d"].tolist() == ["b", "a"]
    assert edges["s_property"].iloc[0] == "not-a"
    assert edges["d_property"].tolist() == ["b", "elsewhere"]


def test_networkx2pandas_method_uses_the_default_node_column_when_unbound():
    _, nodes = graphistry.bind(source="s", destination="d").networkx2pandas(_plain(nx.Graph))
    assert nodes[NODE].tolist() == ["a", "b", "c"]


def test_networkx2pandas_method_requires_source_and_destination():
    with pytest.raises(ValueError, match='Both "source" and "destination" must be bound'):
        graphistry.bind().networkx2pandas(_plain(nx.Graph))


@pytest.mark.parametrize("kind", GRAPH_KINDS)
@pytest.mark.parametrize("build", BUILDERS)
def test_from_networkx_method_matches_module_function(kind, build):
    G = build(kind)
    for base in (graphistry.bind(), graphistry.bind(source="s", destination="d", node="id")):
        via_function = from_networkx(base, G)
        via_method = base.from_networkx(G)
        assert (via_method._node, via_method._source, via_method._destination) == (
            via_function._node,
            via_function._source,
            via_function._destination,
        )
        pd.testing.assert_frame_equal(via_method._edges, via_function._edges)
        pd.testing.assert_frame_equal(via_method._nodes, via_function._nodes)


def test_from_networkx_function_defaults_unbound_names():
    g = from_networkx(graphistry.bind(), _plain(nx.Graph))
    assert (g._node, g._source, g._destination) == ("n", "src", "dst")
    assert g._nodes["n"].tolist() == ["a", "b", "c"]
    assert g._edges[["src", "dst"]].to_dict("list") == {"src": ["a", "b"], "dst": ["b", "c"]}


def test_networkx_checkoverlap_function_accepts_repeated_ids_and_unbound_names():
    G = nx.DiGraph()
    G.add_node("a", id="a")
    G.add_edge("a", "b", s="a", d="b")
    networkx_checkoverlap(G, "id", "s", "d")
    networkx_checkoverlap(_clashing(nx.DiGraph), None, None, None)


def test_networkx_checkoverlap_function_rejects_clashes_like_the_method():
    G = _clashing(nx.DiGraph)
    with pytest.raises(ValueError, match='Vertex attribute "id" differs from the id of node'):
        networkx_checkoverlap(G, "id", None, None)
    with pytest.raises(ValueError, match='Vertex attribute "id" differs from the id of node'):
        graphistry.bind(node="id").networkx_checkoverlap(G)
    with pytest.raises(ValueError, match='Edge attribute "s" or "d" differs from the endpoints of edge'):
        networkx_checkoverlap(G, None, "s", "d")
    with pytest.raises(ValueError, match='Edge attribute "s" or "d" differs from the endpoints of edge'):
        graphistry.bind(source="s", destination="d").networkx_checkoverlap(G)


def test_networkx_checkoverlap_function_allows_reversed_endpoints_only_when_undirected():
    undirected = nx.Graph()
    undirected.add_edge("a", "b", s="b", d="a")
    networkx_checkoverlap(undirected, None, "s", "d")
    directed = nx.DiGraph()
    directed.add_edge("a", "b", s="b", d="a")
    with pytest.raises(ValueError, match="differs from the endpoints"):
        networkx_checkoverlap(directed, None, "s", "d")


class _CountingGraph:
    """Records how often the conversion reads the node and edge lists"""

    def __init__(self, G) -> None:
        self._G = G
        self.reads: Dict[str, int] = {"nodes": 0, "edges": 0}

    def nodes(self, data: bool) -> Iterable[Tuple[Hashable, Mapping[str, Hashable]]]:
        self.reads["nodes"] += 1
        return self._G.nodes(data=data)

    def edges(self, data: bool) -> Iterable[Tuple[Hashable, Hashable, Mapping[str, Hashable]]]:
        self.reads["edges"] += 1
        return self._G.edges(data=data)

    def is_directed(self) -> bool:
        return self._G.is_directed()


@pytest.mark.parametrize("build", BUILDERS)
def test_conversion_reads_nodes_and_edges_once(build):
    counted: List[_CountingGraph] = [_CountingGraph(build(nx.DiGraph)) for _ in range(3)]
    networkx2pandas(counted[0], "id", "s", "d")
    graphistry.bind(source="s", destination="d", node="id").networkx2pandas(counted[1])
    graphistry.bind().from_networkx(counted[2])
    assert [c.reads for c in counted] == [{"nodes": 1, "edges": 1}] * 3
