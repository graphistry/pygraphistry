"""#2527: Cypher CALL runtime checks raise explicit errors, so they also run under ``python -O``."""

import pandas as pd
import pytest

import graphistry
from graphistry.compute.exceptions import ErrorCode, GFQLValidationError


def _nodes_only_graph():
    return graphistry.nodes(pd.DataFrame({"id": ["a", "b", "c"]}), "id")


@pytest.mark.parametrize(
    "query",
    [
        "CALL graphistry.nx.pagerank()",
        "CALL graphistry.nx.pagerank.write()",
        "CALL graphistry.nx.edge_betweenness_centrality()",
        "CALL graphistry.nx.edge_betweenness_centrality.write()",
    ],
)
def test_networkx_call_without_edge_bindings_raises_validation_error(query):
    # The check runs before networkx is imported, so this needs no networkx install.
    with pytest.raises(GFQLValidationError) as exc_info:
        _nodes_only_graph().gfql(query)
    assert exc_info.value.code == ErrorCode.E108
    assert "requires edge source and destination bindings" in str(exc_info.value)
