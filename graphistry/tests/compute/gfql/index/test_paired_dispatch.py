"""Public CPU and cuDF controls for the shared hop entry point."""

import pytest
import graphistry
from graphistry.compute.gfql.index import with_index_policy
from graphistry.tests.gpu_lanes import requires_cudf


@pytest.mark.parametrize("engine", ["pandas", pytest.param("cudf", marks=requires_cudf)])
@pytest.mark.parametrize("direction", ["forward", "reverse", "undirected"])
def test_shared_hop_scan_parity(engine, direction):
    frame = pytest.importorskip(engine).DataFrame
    nodes = frame({"id": range(101)})
    edges = frame({"s": range(100), "d": range(1, 101), "eid": range(100)})
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d", edge="eid")
    seeds = frame({"id": [2, 3, 4]})

    def query(policy):
        return with_index_policy(graph, policy).hop(nodes=seeds, direction=direction, engine=engine)

    expected = query("off")
    actual = query("auto")
    for name, col in (("_edges", "eid"), ("_nodes", "id")):
        left = getattr(actual, name).sort_values(col).reset_index(drop=True)
        right = getattr(expected, name).sort_values(col).reset_index(drop=True)
        assert len(left) > 0 and left.equals(right)
