import pandas as pd

import graphistry
from graphistry.io.metadata import (
    deserialize_plottable_metadata,
    serialize_plottable_metadata,
)


def _graph():
    edges = pd.DataFrame({"src": ["a"], "dst": ["b"], "eid": ["e1"]})
    return graphistry.edges(edges, "src", "dst")


def test_edge_id_binding_survives_round_trip():
    metadata = serialize_plottable_metadata(_graph().bind(edge="eid"))
    assert metadata["bindings"]["edge"] == "eid"
    out = deserialize_plottable_metadata(metadata, _graph())

    assert (out._source, out._destination, out._edge) == ("src", "dst", "eid")


def test_graph_without_edge_id_binding_stays_unbound():
    metadata = serialize_plottable_metadata(_graph())
    assert "edge" not in metadata["bindings"]
    out = deserialize_plottable_metadata(metadata, _graph())

    assert (out._source, out._destination, out._edge) == ("src", "dst", None)
