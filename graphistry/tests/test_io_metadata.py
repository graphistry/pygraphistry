import pandas as pd

import graphistry
from graphistry.io.metadata import (
    deserialize_plottable_metadata,
    serialize_plottable_metadata,
)


def _graph():
    edges = pd.DataFrame({"src": ["a"], "dst": ["b"], "eid": ["e1"]})
    return graphistry.edges(edges, "src", "dst")


def _round_trip(g):
    return deserialize_plottable_metadata(serialize_plottable_metadata(g), _graph())


def test_edge_id_binding_survives_round_trip():
    out = _round_trip(_graph().bind(edge="eid"))

    assert (out._source, out._destination, out._edge) == ("src", "dst", "eid")


def test_graph_without_edge_id_binding_stays_unbound():
    out = _round_trip(_graph())

    assert (out._source, out._destination, out._edge) == ("src", "dst", None)
