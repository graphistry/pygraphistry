"""Missing-binding checks in the polars engine raise ValueError, also under ``python -O`` (#2527)."""
import pytest

pl = pytest.importorskip("polars")

import graphistry  # noqa: E402
from graphistry.compute.ast import call, e_forward, n  # noqa: E402
from graphistry.compute.gfql.lazy.engine.polars.degrees import (  # noqa: E402
    get_degrees_polars, get_indegrees_polars, get_outdegrees_polars,
)
from graphistry.compute.gfql.lazy.engine.polars.hop_eager import hop_polars  # noqa: E402

EDGES = pl.DataFrame({"s": [1, 2], "d": [2, 3]})
NODES = pl.DataFrame({"id": [1, 2, 3], "v": [1, 1, 0]})


def _nodes_without_node_binding():
    return graphistry.edges(EDGES, "s", "d").nodes(NODES)


def test_edges_without_endpoint_bindings_raise():
    g = graphistry.bind().edges(EDGES)
    with pytest.raises(ValueError, match="source/destination binding"):
        g.gfql([call("get_degrees")], engine="polars")


@pytest.mark.parametrize("query", [
    [n({"v": 1})],
    [n({"v": 1}), e_forward(), n()],
    [n({"v": 1}), e_forward(), n(), e_forward(), n()],
], ids=["single_node", "single_hop", "two_hop"])
def test_chain_without_node_binding_raises(query):
    with pytest.raises(ValueError, match="node id"):
        _nodes_without_node_binding().gfql(query, engine="polars")


def test_hop_without_edges_raises():
    with pytest.raises(ValueError, match="hop requires edges"):
        hop_polars(graphistry.nodes(NODES, "id"))


def test_get_degrees_without_edges_raises():
    with pytest.raises(ValueError, match="get_degrees requires edges"):
        get_degrees_polars(graphistry.nodes(NODES, "id"))


@pytest.mark.parametrize("fn,match", [
    (get_indegrees_polars, "Missing destination binding"),
    (get_outdegrees_polars, "Missing source binding"),
])
def test_single_direction_degree_without_endpoint_binding_raises(fn, match):
    with pytest.raises(ValueError, match=match):
        fn(graphistry.nodes(NODES, "id"))


@pytest.mark.parametrize("fn", [get_indegrees_polars, get_outdegrees_polars])
def test_single_direction_degree_without_node_binding_raises(fn):
    with pytest.raises(ValueError, match="node binding"):
        fn(_nodes_without_node_binding())
