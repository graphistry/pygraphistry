import pandas as pd
import pytest

import graphistry
from graphistry import n, e_undirected


def _graph(ids, with_nodes, dtype):
    edges = pd.DataFrame({"s": [ids[0], ids[0], ids[1]], "d": [ids[1], ids[2], ids[2]]})
    edges = edges.astype({"s": dtype, "d": dtype})
    g = graphistry.edges(edges, "s", "d")
    if with_nodes:
        g = g.nodes(pd.DataFrame({"id": ids, "kind": ["x", "y", "x"]}), "id")
    return g


@pytest.mark.parametrize("ids", [[1, 2, 3], ["a", "b", "c"]])
@pytest.mark.parametrize("with_nodes", [True, False])
class TestCategoricalEndpoints:
    def test_get_degrees(self, ids, with_nodes):
        g = _graph(ids, with_nodes, "category").get_degrees()
        assert len(g._nodes) == 3
        assert sorted(g._nodes["degree"]) == [2, 2, 2]

    def test_prune_self_edges(self, ids, with_nodes):
        assert len(_graph(ids, with_nodes, "category").prune_self_edges()._edges) == 3

    def test_topological_levels(self, ids, with_nodes):
        g = _graph(ids, with_nodes, "category").get_topological_levels()
        assert len(g._nodes) == 3

    def test_undirected_two_hops(self, ids, with_nodes):
        g = _graph(ids, with_nodes, "category")
        if not with_nodes:
            g = g.materialize_nodes()
        res = g.gfql([n({"id": ids[0]}), e_undirected(hops=2), n()])
        assert len(res._nodes) == 3
