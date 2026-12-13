import pandas as pd
import pytest

import graphistry


@pytest.mark.parametrize("bind_edge", [False, True])
@pytest.mark.parametrize(
    "edges, expected",
    [
        ({"s": [1, 2, 2], "d": [2, 3, 4], "key": [11, 22, 33]}, [11, 11]),
        ({"s": [1], "d": [1], "key": [99]}, []),
    ],
)
def test_relationship_projection_preserves_match_rows(bind_edge, edges, expected):
    frame = pd.DataFrame(edges)
    nodes = pd.DataFrame({"id": sorted(set(frame.s) | set(frame.d))})
    graph = graphistry.nodes(nodes, "id").edges(frame, "s", "d")
    if bind_edge:
        graph = graph.bind(edge="key")
    result = graph.gfql("MATCH ()-[x]->()-[y]->() RETURN x.key AS k")._nodes
    assert sorted(result["k"].tolist()) == expected
