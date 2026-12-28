"""A multi-alias match that finds nothing, over node ids that hold nulls (a float id column)."""
import pandas as pd
import pytest

import graphistry
from graphistry.tests.compute.gfql.routes.switch import routes_off

NODES = pd.DataFrame({"id": [1.0, 2.0, 3.0, None], "kind": ["p", "q", "r", "r"]})
# no edge leaves a "p" node; or one does, but not to a "q" node
EDGES = {"no_hop": {"s": [2.0], "d": [1.0]}, "wrong_destination": {"s": [1.0], "d": [3.0]}}
RETURNS = {
    "count_destination": "RETURN b.kind AS k, count(b) AS v ORDER BY v DESC, k",
    "count_edge": "RETURN a.kind AS k, count(e) AS v ORDER BY v DESC, k",
}


@pytest.mark.parametrize("returns", sorted(RETURNS))
@pytest.mark.parametrize("edges", sorted(EDGES))
@pytest.mark.parametrize("engine", ["pandas", "cudf"])
def test_grouped_match_of_nothing_is_an_empty_result(engine, edges, returns):
    nodes, frame = NODES, pd.DataFrame(EDGES[edges])
    if engine == "cudf":
        cudf = pytest.importorskip("cudf")
        nodes, frame = cudf.from_pandas(nodes), cudf.from_pandas(frame)
    g = graphistry.nodes(nodes, "id").edges(frame, "s", "d")
    with routes_off(["cypher-fast"]):
        out = g.gfql(f"MATCH (a {{kind:'p'}})-[e]->(b {{kind:'q'}}) {RETURNS[returns]}", engine=engine)._nodes
    assert len(out) == 0
    assert list(out.columns) == ["k", "v"]
