"""Hop labels when the graph already has a column with the requested label name."""
import pandas as pd

import graphistry
from graphistry import e_forward, n


def _path_graph(**node_columns):
    nodes = pd.DataFrame({"id": ["a", "b", "c", "d"], "score": [1, 2, 3, 4], **node_columns})
    edges = pd.DataFrame({"s": ["a", "b", "c"], "d": ["b", "c", "d"], "eid": [1, 2, 3]})
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _labels(g, column):
    return g._nodes.set_index("id")[column].dropna().astype(int).to_dict()


def test_explicit_label_on_a_result_that_already_has_it_gets_a_suffixed_column():
    chain = [n({"id": "a"}), e_forward(hops=2, label_node_hops="hop"), n()]
    first = _path_graph().gfql(chain)
    second = first.gfql(chain)
    assert _labels(first, "hop") == {"b": 1, "c": 2}
    assert _labels(second, "hop_1") == {"b": 1, "c": 2}
    assert _labels(second, "hop") == {"b": 1, "c": 2}


def test_output_window_applies_when_a_user_column_has_the_explicit_label_name():
    g = _path_graph(hop=[7, 7, 7, 7])
    out = g.gfql([n({"id": "a"}), e_forward(hops=3, output_min_hops=2, label_node_hops="hop"), n()])
    assert sorted(out._nodes["id"].tolist()) == ["b", "c", "d"]
    assert _labels(out, "hop_1") == {"c": 2, "d": 3}


def test_output_window_applies_on_a_result_of_an_earlier_windowed_query():
    first = _path_graph().gfql([n({"id": "a"}), e_forward(hops=3, output_min_hops=2, output_max_hops=3), n()])
    assert sorted(first._nodes["id"].tolist()) == ["b", "c", "d"]
    second = first.gfql([n({"id": "b"}), e_forward(hops=2, output_min_hops=2), n()])
    assert sorted(second._nodes["id"].tolist()) == ["c", "d"]


def test_output_window_ignores_a_user_column_named_like_the_internal_label():
    g = _path_graph(**{"__gfql_output_node_hop__": [9, 9, 9, 9]})
    out = g.gfql([n({"id": "a"}), e_forward(hops=3, output_min_hops=2, output_max_hops=3), n()])
    assert sorted(out._nodes["id"].tolist()) == ["b", "c", "d"]


PRUNE_THEN_HOP = [n({"id": "b"}), e_forward(min_hops=2, max_hops=2, prune_to_endpoints=True), e_forward(), n()]


def _long_path_graph(**edge_columns):
    nodes = pd.DataFrame({"id": ["a", "b", "c", "d", "e"]})
    edges = pd.DataFrame({"s": ["a", "b", "c", "d"], "d": ["b", "c", "d", "e"], "eid": [1, 2, 3, 4], **edge_columns})
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def test_pruning_after_an_earlier_windowed_query_reads_this_query_hop_numbers():
    first = _long_path_graph().gfql([n({"id": "a"}), e_forward(hops=4, output_min_hops=2), n()])
    assert first.gfql(PRUNE_THEN_HOP)._edges["eid"].tolist() == [4]


def test_pruning_ignores_a_column_already_named_like_the_internal_edge_label():
    g = _long_path_graph(**{"__gfql_output_edge_hop__": [9, 9, 9, 9]})
    assert g.gfql(PRUNE_THEN_HOP)._edges["eid"].tolist() == [4]


def test_pruning_reads_the_suffixed_column_when_the_explicit_edge_label_already_exists():
    g = _long_path_graph(ehop=[9, 9, 9, 9])
    ops = [n({"id": "b"}), e_forward(min_hops=2, max_hops=2, prune_to_endpoints=True, label_edge_hops="ehop"), e_forward(), n()]
    out = g.gfql(ops)
    assert out._edges["eid"].tolist() == [4]
    assert out._edges["ehop"].tolist() == [9]
