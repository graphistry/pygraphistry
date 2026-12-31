from typing import Dict, Hashable, List, Set

import pandas as pd
import pytest

from graphistry.gremlin import (
    FlatRow,
    edges_to_queries,
    element_id,
    flatten_edge_dict,
    flatten_edge_dict_adder,
    flatten_vertex_dict,
    flatten_vertex_dict_adder,
    node_to_query,
)
from graphistry.tests.common import NoAuthTestCase
from graphistry.plotter import PlotterBase


def test_element_id_prefers_neptune_t_id() -> None:
    item: Dict[str, object] = {"T.id": "a", "id": "b"}
    assert element_id(item) == "a"
    assert element_id({"id": 7}) == 7
    assert element_id({"label": "x"}) is None


@pytest.mark.parametrize("bad_id", [[1], {"a": 1}, {1}])
def test_element_id_rejects_unhashable_ids(bad_id: object) -> None:
    kind = type(bad_id).__name__
    with pytest.raises(TypeError, match=f"unhashable type: '{kind}'"):
        hash(bad_id)
    with pytest.raises(TypeError, match=f"unhashable type: '{kind}'"):
        element_id({"id": bad_id})
    with pytest.raises(TypeError, match=f"unhashable type: '{kind}'"):
        flatten_vertex_dict_adder([], set(), {"T.id": bad_id})


def test_flatten_vertex_dict_reads_single_valued_properties() -> None:
    vertex: Dict[str, object] = {
        "id": 1, "label": "person", "type": "vertex",
        "properties": {"name": [{"id": 9, "value": "marko"}], "tags": ["a", "b"]},
    }
    assert flatten_vertex_dict(vertex) == {"name": "marko", "tags": "['a', 'b']", "id": 1, "label": "person"}


def test_flatten_vertex_dict_accepts_value_map_shape() -> None:
    value_map: Dict[str, List[str]] = {"name": ["marko"], "age": ["29"]}
    assert flatten_vertex_dict(value_map) == {"name": "marko", "age": "29"}


def test_flatten_vertex_dict_remaps_neptune_t_label() -> None:
    vertex: Dict[str, object] = {
        "T.id": "v1",
        "T.label": "person",
        "properties": {"name": [{"id": 1, "value": "alice"}]},
    }
    assert flatten_vertex_dict(vertex) == {"name": "alice", "id": "v1", "label": "person"}


def test_flatten_vertex_dict_custom_id_and_label_cols() -> None:
    assert flatten_vertex_dict(
        {"id": 1, "label": "person"}, id_col="node_id", label_col="node_label"
    ) == {"node_id": 1, "node_label": "person"}
    assert flatten_vertex_dict(
        {"T.id": "v1", "T.label": "person"}, id_col="node_id", label_col="node_label"
    ) == {"node_id": "v1", "node_label": "person"}


def test_flatten_vertex_dict_empty_and_none_label() -> None:
    assert flatten_vertex_dict({}) == {}
    assert flatten_vertex_dict({"id": 1, "label": None}) == {"id": 1, "label": None}
    assert flatten_vertex_dict(
        {"T.id": "v1", "T.label": None}, label_col="node_label"
    ) == {"id": "v1", "node_label": None}


def test_flatten_vertex_dict_adder_neptune_and_custom_cols() -> None:
    nodes: List[FlatRow] = []
    hits: Set[Hashable] = set()
    added = flatten_vertex_dict_adder(
        nodes, hits, {"T.id": "v1", "T.label": "person"}, id_col="node_id", label_col="node_label"
    )
    assert added == {"node_id": "v1", "node_label": "person"}
    assert nodes == [{"node_id": "v1", "node_label": "person"}]
    assert hits == {"v1"}


def test_flatten_edge_dict_reads_element_map_endpoints() -> None:
    edge: Dict[str, object] = {
        "id": "e1", "label": "knows", "IN": {"id": "v2"}, "OUT": {"id": "v1"}, "weight": [0.5],
    }
    assert flatten_edge_dict(edge) == {"id": "e1", "label": "knows", "src": "v2", "dst": "v1", "weight": 0.5}


def test_adders_dedupe_by_id_across_id_types() -> None:
    nodes: List[FlatRow] = []
    edges: List[FlatRow] = []
    hits: Set[Hashable] = set()
    assert flatten_vertex_dict_adder(nodes, hits, {"id": 1, "label": "a"}) is not None
    assert flatten_vertex_dict_adder(nodes, hits, {"id": 1, "label": "a"}) is None
    assert flatten_vertex_dict_adder(nodes, hits, {"id": "1", "label": "a"}) is not None
    assert flatten_edge_dict_adder(edges, set(), {"T.id": "e", "inV": 1, "outV": 2}) is not None
    assert [n["id"] for n in nodes] == [1, "1"]
    assert hits == {1, "1"}


def test_node_to_query_needs_a_type_col_unless_untyped() -> None:
    with pytest.raises(ValueError, match="type_col"):
        node_to_query({"n": "a"})
    assert node_to_query({"n": "a"}, untyped=True, keys=["n"]) == "g.addV().property('n', 'a')"


class TestEdgesToQueriesBindings(NoAuthTestCase):
    def test_missing_source_binding_is_a_value_error(self) -> None:
        g = PlotterBase().edges(pd.DataFrame({"s": ["a"], "d": ["b"]}))
        with pytest.raises(ValueError, match="source/destination"):
            edges_to_queries(g, untyped=True)
