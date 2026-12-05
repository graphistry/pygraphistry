"""Duplicate node properties stay first-row stable across GFQL routes."""

import pandas as pd
import pytest

import graphistry
from graphistry.compute.ast import e_forward, n
from graphistry.tests.compute.gfql.routes.switch import ROUTES, routes_off


def _as_pandas(frame):
    return frame.to_pandas() if hasattr(frame, "to_pandas") else frame


@pytest.mark.parametrize("engine", ["pandas", "cudf"])
def test_general_chain_keeps_first_duplicate_node_property(engine):
    nodes = pd.DataFrame({"id": [1, 2, 1], "value": [1, 2, 99]})
    edges = pd.DataFrame({"src": [1], "dst": [2]})
    if engine == "cudf":
        cudf = pytest.importorskip("cudf")
        nodes = cudf.from_pandas(nodes)
        edges = cudf.from_pandas(edges)
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")

    shapes = (
        [n(), e_forward()],
        [n(name="source"), e_forward(name="edge"), n(name="target")],
    )
    for ops in shapes:
        optimized = graph.gfql(ops, engine=engine)
        with routes_off(ROUTES):
            general = graph.gfql(ops, engine=engine)

        for result in (optimized, general):
            output_nodes = _as_pandas(result._nodes)
            id_one = output_nodes.loc[output_nodes["id"] == 1, "value"].tolist()
            assert id_one == [1]
