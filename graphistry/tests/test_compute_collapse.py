import sys
import threading

import pandas as pd
import pytest
from common import NoAuthTestCase

from graphistry.pygraphistry import GraphistryClient
import graphistry as gr
from graphistry.tests.test_compute import CGFull


# ##############################################################################


parent_result_nodes_should_stay_same = {
    "node": {
        0: "0",
        1: "1",
        2: "2",
        3: "3",
        4: "4",
        5: "5",
        6: "6",
        7: "7",
        8: "-1",
        9: "8",
        10: "9",
        11: "10",
    },
    "level": {
        0: "0",
        1: "1",
        2: "1",
        3: "1",
        4: "2",
        5: "2",
        6: "1",
        7: "1",
        8: "0",
        9: "1",
        10: "2",
        11: "1",
    },
}

parent_result_edges_should_stay_same = {
    "src": {
        0: "0",
        1: "-1",
        2: "1",
        3: "2",
        4: "3",
        5: "3",
        6: "4",
        7: "3",
        8: "0",
        9: "6",
        10: "2",
        11: "8",
        12: "-1",
        13: "1",
        14: "6",
    },
    "dst": {
        0: "-1",
        1: "1",
        2: "2",
        3: "3",
        4: "4",
        5: "7",
        6: "5",
        7: "5",
        8: "6",
        9: "5",
        10: "8",
        11: "3",
        12: "9",
        13: "9",
        14: "10",
    },
}

collapse_result_nodes_overwrite = {
    "node": {
        0: "0",
        1: "1",
        2: "2",
        3: "3",
        4: "4",
        5: "5",
        6: "6",
        7: "7",
        8: "-1",
        9: "8",
        10: "9",
        11: "10",
    },
    "level": {
        0: "0",
        1: "1",
        2: "1",
        3: "1",
        4: "2",
        5: "2",
        6: "1",
        7: "1",
        8: "0",
        9: "1",
        10: "2",
        11: "1",
    },
    "node_collapse": {
        0: "None",
        1: "~1~ ~2~ ~3~ ~7~ ~8~",
        2: "~1~ ~2~ ~3~ ~7~ ~8~",
        3: "~1~ ~2~ ~3~ ~7~ ~8~",
        4: "None",
        5: "None",
        6: "~10~ ~6~",
        7: "~1~ ~2~ ~3~ ~7~ ~8~",
        8: "None",
        9: "~1~ ~2~ ~3~ ~7~ ~8~",
        10: "None",
        11: "~10~ ~6~",
    },
    "node_final": {
        0: "0",
        1: "~1~ ~2~ ~3~ ~7~ ~8~",
        2: "~1~ ~2~ ~3~ ~7~ ~8~",
        3: "~1~ ~2~ ~3~ ~7~ ~8~",
        4: "4",
        5: "5",
        6: "~10~ ~6~",
        7: "~1~ ~2~ ~3~ ~7~ ~8~",
        8: "-1",
        9: "~1~ ~2~ ~3~ ~7~ ~8~",
        10: "9",
        11: "~10~ ~6~",
    },
}


collapse_result_edges_overwrite = {
    "src": {
        0: "0",
        1: "-1",
        2: "1",
        3: "2",
        4: "3",
        5: "3",
        6: "4",
        7: "3",
        8: "0",
        9: "6",
        10: "2",
        11: "8",
        12: "-1",
        13: "1",
        14: "6",
    },
    "dst": {
        0: "-1",
        1: "1",
        2: "2",
        3: "3",
        4: "4",
        5: "7",
        6: "5",
        7: "5",
        8: "6",
        9: "5",
        10: "8",
        11: "3",
        12: "9",
        13: "9",
        14: "10",
    },
    "src_collapse": {
        0: "None",
        1: "None",
        2: "~1~ ~2~ ~3~ ~7~ ~8~",
        3: "~1~ ~2~ ~3~ ~7~ ~8~",
        4: "~1~ ~2~ ~3~ ~7~ ~8~",
        5: "~1~ ~2~ ~3~ ~7~ ~8~",
        6: "None",
        7: "~1~ ~2~ ~3~ ~7~ ~8~",
        8: "None",
        9: "~10~ ~6~",
        10: "~1~ ~2~ ~3~ ~7~ ~8~",
        11: "~1~ ~2~ ~3~ ~7~ ~8~",
        12: "None",
        13: "~1~ ~2~ ~3~ ~7~ ~8~",
        14: "~10~ ~6~",
    },
    "dst_collapse": {
        0: "None",
        1: "~1~ ~2~ ~3~ ~7~ ~8~",
        2: "~1~ ~2~ ~3~ ~7~ ~8~",
        3: "~1~ ~2~ ~3~ ~7~ ~8~",
        4: "None",
        5: "~1~ ~2~ ~3~ ~7~ ~8~",
        6: "None",
        7: "None",
        8: "~10~ ~6~",
        9: "None",
        10: "~1~ ~2~ ~3~ ~7~ ~8~",
        11: "~1~ ~2~ ~3~ ~7~ ~8~",
        12: "None",
        13: "None",
        14: "~10~ ~6~",
    },
    "src_final": {
        0: "0",
        1: "-1",
        2: "~1~ ~2~ ~3~ ~7~ ~8~",
        3: "~1~ ~2~ ~3~ ~7~ ~8~",
        4: "~1~ ~2~ ~3~ ~7~ ~8~",
        5: "~1~ ~2~ ~3~ ~7~ ~8~",
        6: "4",
        7: "~1~ ~2~ ~3~ ~7~ ~8~",
        8: "0",
        9: "~10~ ~6~",
        10: "~1~ ~2~ ~3~ ~7~ ~8~",
        11: "~1~ ~2~ ~3~ ~7~ ~8~",
        12: "-1",
        13: "~1~ ~2~ ~3~ ~7~ ~8~",
        14: "~10~ ~6~",
    },
    "dst_final": {
        0: "-1",
        1: "~1~ ~2~ ~3~ ~7~ ~8~",
        2: "~1~ ~2~ ~3~ ~7~ ~8~",
        3: "~1~ ~2~ ~3~ ~7~ ~8~",
        4: "4",
        5: "~1~ ~2~ ~3~ ~7~ ~8~",
        6: "5",
        7: "5",
        8: "~10~ ~6~",
        9: "5",
        10: "~1~ ~2~ ~3~ ~7~ ~8~",
        11: "~1~ ~2~ ~3~ ~7~ ~8~",
        12: "9",
        13: "9",
        14: "~10~ ~6~",
    },
}

collapse_all_nodes = {
    "node": {
        0: "0",
        1: "1",
        2: "2",
        3: "3",
        4: "4",
        5: "5",
        6: "6",
        7: "7",
        8: "-1",
        9: "8",
        10: "9",
        11: "10",
    },
    "level": {
        0: "0",
        1: "1",
        2: "1",
        3: "1",
        4: "2",
        5: "2",
        6: "1",
        7: "1",
        8: "0",
        9: "1",
        10: "2",
        11: "1",
    },
    "node_collapse": {
        0: "~-1~ ~0~",
        1: "~1~ ~2~ ~3~ ~7~ ~8~",
        2: "~1~ ~2~ ~3~ ~7~ ~8~",
        3: "~1~ ~2~ ~3~ ~7~ ~8~",
        4: "~4~ ~5~",
        5: "~4~ ~5~",
        6: "~10~ ~6~",
        7: "~1~ ~2~ ~3~ ~7~ ~8~",
        8: "~-1~ ~0~",
        9: "~1~ ~2~ ~3~ ~7~ ~8~",
        10: "None",
        11: "~10~ ~6~",
    },
    "node_final": {
        0: "~-1~ ~0~",
        1: "~1~ ~2~ ~3~ ~7~ ~8~",
        2: "~1~ ~2~ ~3~ ~7~ ~8~",
        3: "~1~ ~2~ ~3~ ~7~ ~8~",
        4: "~4~ ~5~",
        5: "~4~ ~5~",
        6: "~10~ ~6~",
        7: "~1~ ~2~ ~3~ ~7~ ~8~",
        8: "~-1~ ~0~",
        9: "~1~ ~2~ ~3~ ~7~ ~8~",
        10: "9",
        11: "~10~ ~6~",
    },
}

collapse_all_edges = {
    "src": {
        0: "0",
        1: "-1",
        2: "1",
        3: "2",
        4: "3",
        5: "3",
        6: "4",
        7: "3",
        8: "0",
        9: "6",
        10: "2",
        11: "8",
        12: "-1",
        13: "1",
        14: "6",
    },
    "dst": {
        0: "-1",
        1: "1",
        2: "2",
        3: "3",
        4: "4",
        5: "7",
        6: "5",
        7: "5",
        8: "6",
        9: "5",
        10: "8",
        11: "3",
        12: "9",
        13: "9",
        14: "10",
    },
    "src_collapse": {
        0: "~-1~ ~0~",
        1: "~-1~ ~0~",
        2: "~1~ ~2~ ~3~ ~7~ ~8~",
        3: "~1~ ~2~ ~3~ ~7~ ~8~",
        4: "~1~ ~2~ ~3~ ~7~ ~8~",
        5: "~1~ ~2~ ~3~ ~7~ ~8~",
        6: "~4~ ~5~",
        7: "~1~ ~2~ ~3~ ~7~ ~8~",
        8: "~-1~ ~0~",
        9: "~10~ ~6~",
        10: "~1~ ~2~ ~3~ ~7~ ~8~",
        11: "~1~ ~2~ ~3~ ~7~ ~8~",
        12: "~-1~ ~0~",
        13: "~1~ ~2~ ~3~ ~7~ ~8~",
        14: "~10~ ~6~",
    },
    "dst_collapse": {
        0: "~-1~ ~0~",
        1: "~1~ ~2~ ~3~ ~7~ ~8~",
        2: "~1~ ~2~ ~3~ ~7~ ~8~",
        3: "~1~ ~2~ ~3~ ~7~ ~8~",
        4: "~4~ ~5~",
        5: "~1~ ~2~ ~3~ ~7~ ~8~",
        6: "~4~ ~5~",
        7: "~4~ ~5~",
        8: "~10~ ~6~",
        9: "~4~ ~5~",
        10: "~1~ ~2~ ~3~ ~7~ ~8~",
        11: "~1~ ~2~ ~3~ ~7~ ~8~",
        12: "None",
        13: "None",
        14: "~10~ ~6~",
    },
    "src_final": {
        0: "~-1~ ~0~",
        1: "~-1~ ~0~",
        2: "~1~ ~2~ ~3~ ~7~ ~8~",
        3: "~1~ ~2~ ~3~ ~7~ ~8~",
        4: "~1~ ~2~ ~3~ ~7~ ~8~",
        5: "~1~ ~2~ ~3~ ~7~ ~8~",
        6: "~4~ ~5~",
        7: "~1~ ~2~ ~3~ ~7~ ~8~",
        8: "~-1~ ~0~",
        9: "~10~ ~6~",
        10: "~1~ ~2~ ~3~ ~7~ ~8~",
        11: "~1~ ~2~ ~3~ ~7~ ~8~",
        12: "~-1~ ~0~",
        13: "~1~ ~2~ ~3~ ~7~ ~8~",
        14: "~10~ ~6~",
    },
    "dst_final": {
        0: "~-1~ ~0~",
        1: "~1~ ~2~ ~3~ ~7~ ~8~",
        2: "~1~ ~2~ ~3~ ~7~ ~8~",
        3: "~1~ ~2~ ~3~ ~7~ ~8~",
        4: "~4~ ~5~",
        5: "~1~ ~2~ ~3~ ~7~ ~8~",
        6: "~4~ ~5~",
        7: "~4~ ~5~",
        8: "~10~ ~6~",
        9: "~4~ ~5~",
        10: "~1~ ~2~ ~3~ ~7~ ~8~",
        11: "~1~ ~2~ ~3~ ~7~ ~8~",
        12: "9",
        13: "9",
        14: "~10~ ~6~",
    },
}


# ##############################################################################


def get_collapse_graph(as_string=False):
    edges = pd.DataFrame(
        {
            "src": [0, -1, 1, 2, 3, 3, 4, 3, 0, 6, 2, 8, -1, 1, 6],
            "dst": [-1, 1, 2, 3, 4, 7, 5, 5, 6, 5, 8, 3, 9, 9, 10],
        }
    )
    nodes = pd.DataFrame(
        {
            "node": [0, 1, 2, 3, 4, 5, 6, 7, -1, 8, 9, 10],
            "level": [0, 1, 1, 1, 2, 2, 1, 1, 0, 1, 2, 1],
        }
    )
    if as_string:
        g = (
            CGFull()
            .edges(edges.astype(str), "src", "dst")
            .nodes(nodes.astype(str), "node")
        )
    else:
        g = CGFull().edges(edges, "src", "dst").nodes(nodes, "node")
    return g


@pytest.mark.parametrize("driver_on", ["graph", "session", None])
@pytest.mark.parametrize("indexed", [False, True])
def test_collapse_preserves_client_and_inputs(driver_on, indexed):
    client = GraphistryClient()
    nodes = pd.DataFrame({"id": ["a", "b"], "k": ["T", "T"]})
    edges = pd.DataFrame({"s": ["a"], "d": ["b"]})
    g = client.nodes(nodes.copy(), "id").edges(edges.copy(), "s", "d")
    if indexed:
        g = g.create_index("edge_out_adj")

    # Stand in for a live driver that cannot be deep-copied.
    handle = threading.Lock()
    if driver_on == "graph":
        g._bolt_driver = handle
    elif driver_on == "session":
        client.session._bolt_driver = handle

    out = g.collapse(node="a", attribute="T", column="k", self_edges=True)

    assert out._pygraphistry is client
    assert out.session is client.session
    if driver_on == "graph":
        assert out._bolt_driver is handle
    elif driver_on == "session":
        assert out.session._bolt_driver is handle
    assert out._nodes[out._node].tolist() == ["~a~ ~b~", "~a~ ~b~"]
    assert out._edges[out._source].tolist() == ["~a~ ~b~"]
    assert out._edges[out._destination].tolist() == ["~a~ ~b~"]
    assert out.show_indexes().empty
    if indexed:
        assert g.show_indexes()["usable"].tolist() == [True]

    out._nodes.loc[0, "k"] = "changed"
    out._edges.loc[0, "s"] = "changed"
    assert (g._node, g._source, g._destination) == ("id", "s", "d")
    pd.testing.assert_frame_equal(g._nodes, nodes)
    pd.testing.assert_frame_equal(g._edges, edges)


@pytest.mark.parametrize("via_gfql", [False, True])
@pytest.mark.parametrize("case", ["strings", "integers", "reordered"])
def test_collapse_reuses_only_matching_adjacency(case, via_gfql):
    from graphistry.compute.gfql.index import get_registry, index_trace

    ids = list(range(5)) if case == "integers" else list("abcxy")
    a, b, c, x, y = ids
    nodes = pd.DataFrame({"id": ids, "k": ["T", "T", "F", "F", "F"]})
    edges = pd.DataFrame({"s": [a, b, x], "d": [b, c, y]})
    g = gr.nodes(nodes.copy(), "id").edges(edges.copy(), "s", "d").create_index("edge_out_adj")
    if case == "reordered":
        edges = edges.iloc[::-1].reset_index(drop=True)
        g = g.edges(edges.copy())
    registry = get_registry(g)
    assert g.show_indexes()["usable"].tolist() == [case != "reordered"]

    def run(graph):
        kwargs = {"node": str(a) if via_gfql else a, "attribute": "T", "column": "k"}
        return graph.gfql([gr.call("collapse", kwargs)]) if via_gfql else graph.collapse(**kwargs)

    expected = run(g.drop_index())
    with index_trace() as steps:
        out = run(g)

    hits = [step["index_kind"] for step in steps if step["path"] == "index"]
    assert hits == (["edge_out_adj"] * 3 if case == "strings" else [])
    pd.testing.assert_frame_equal(out._nodes, expected._nodes)
    pd.testing.assert_frame_equal(out._edges, expected._edges)
    assert out.show_indexes().empty
    assert get_registry(g) is registry
    pd.testing.assert_frame_equal(g._nodes, nodes)
    pd.testing.assert_frame_equal(g._edges, edges)


class TestCollapse(NoAuthTestCase):

    def _test_graph_collapse(self, g, g2):
        assert len(g._nodes) == len(g2._nodes)  # now we don't drop any since we write to FINAL columns instead. so nodes table will be same
        assert len(g._edges) >= len(g2._edges)

        # Test user-visible columns (node, level, node_final)
        actual_nodes = g2._nodes.astype(str).to_dict()
        assert actual_nodes['node'] == collapse_result_nodes_overwrite['node'], "node column should match"
        assert actual_nodes['level'] == collapse_result_nodes_overwrite['level'], "level column should match"
        assert actual_nodes['node_final'] == collapse_result_nodes_overwrite['node_final'], "node_final column should match"

        # Test the generated collapse column (will be __gfql_node_collapse_0__)
        if g2._collapse_node_col:
            assert g2._collapse_node_col in actual_nodes, f"collapse column {g2._collapse_node_col} should exist"
            assert actual_nodes[g2._collapse_node_col] == collapse_result_nodes_overwrite['node_collapse'], "collapse column data should match"

        assert g._nodes.astype(str).to_dict() == parent_result_nodes_should_stay_same, "original node dataframe.astype(str) should match parent ndf"

        # Test edges
        actual_edges = g2._edges.astype(str).to_dict()
        assert actual_edges['src'] == collapse_result_edges_overwrite['src'], "src column should match"
        assert actual_edges['dst'] == collapse_result_edges_overwrite['dst'], "dst column should match"
        assert actual_edges['src_final'] == collapse_result_edges_overwrite['src_final'], "src_final column should match"
        assert actual_edges['dst_final'] == collapse_result_edges_overwrite['dst_final'], "dst_final column should match"

        # Test the generated collapse columns
        if g2._collapse_src_col:
            assert g2._collapse_src_col in actual_edges, f"src collapse column {g2._collapse_src_col} should exist"
            assert actual_edges[g2._collapse_src_col] == collapse_result_edges_overwrite['src_collapse'], "src_collapse data should match"
        if g2._collapse_dst_col:
            assert g2._collapse_dst_col in actual_edges, f"dst collapse column {g2._collapse_dst_col} should exist"
            assert actual_edges[g2._collapse_dst_col] == collapse_result_edges_overwrite['dst_collapse'], "dst_collapse data should match"

        assert g._edges.astype(str).to_dict() == parent_result_edges_should_stay_same, "original edge dataframe.astype(str) should match parent edf"

    def _test_graph_chain_collapse(self, g, g2):
        assert len(g._nodes) == len(g2._nodes)  # now we don't drop any since we write to FINAL columns instead. so nodes table will be same
        assert len(g._edges) >= len(g2._edges)

        # For chained collapse, we only care about node_final, not intermediate collapse columns
        # The intermediate columns will have names like __gfql_node_collapse_0__, __gfql_node_collapse_1__, etc.
        actual_nodes = g2._nodes.astype(str).to_dict()
        assert actual_nodes['node'] == collapse_all_nodes['node'], "node column should match"
        assert actual_nodes['level'] == collapse_all_nodes['level'], "level column should match"
        assert actual_nodes['node_final'] == collapse_all_nodes['node_final'], "node_final column should match"

        # For edges
        actual_edges = g2._edges.astype(str).to_dict()
        assert actual_edges['src'] == collapse_all_edges['src'], "src column should match"
        assert actual_edges['dst'] == collapse_all_edges['dst'], "dst column should match"
        assert actual_edges['src_final'] == collapse_all_edges['src_final'], "src_final column should match"
        assert actual_edges['dst_final'] == collapse_all_edges['dst_final'], "dst_final column should match"

    def test_collapse_over_string_values(self):
        g = get_collapse_graph(as_string=True)
        g2 = g.collapse(
            node="0", attribute="1", column="level", unwrap=False, verbose=True
        )
        self._test_graph_collapse(g, g2)

    def test_collapse_numeric_start_node_matches_string_start_node(self):
        g = get_collapse_graph(as_string=False)
        g2 = g.collapse(node=0, attribute=1, column="level", unwrap=False)
        self._test_graph_collapse(g, g2)

    def test_chained_collapse(self):
        g = get_collapse_graph(as_string=True)  # order matters here
        g2 = g.collapse(node="0", attribute="1", column="level", unwrap=False)
        g3 = g2.collapse(node="0", attribute="2", column="level", unwrap=False)
        g4 = g3.collapse(node="0", attribute="0", column="level", unwrap=False)
        self._test_graph_chain_collapse(g, g4)

    def test_collapse_start_self_loop_is_order_independent(self):
        nodes = pd.DataFrame({"id": ["a", "b", "c"], "color": ["other", "red", "red"]})
        cases = [
            (
                [("a", "a"), ("a", "b"), ("b", "c")],
                [("a", "a"), ("a", "~b~ ~c~"), ("~b~ ~c~", "~b~ ~c~")],
            ),
            (
                [("a", "b"), ("a", "a"), ("b", "c")],
                [("a", "~b~ ~c~"), ("a", "a"), ("~b~ ~c~", "~b~ ~c~")],
            ),
            (
                [("a", "b"), ("b", "c")],
                [("a", "~b~ ~c~"), ("~b~ ~c~", "~b~ ~c~")],
            ),
        ]

        for edge_rows, expected_edges in cases:
            g = (
                CGFull()
                .nodes(nodes, "id")
                .edges(pd.DataFrame(edge_rows, columns=["s", "d"]), "s", "d")
            )
            g2 = g.collapse(node="a", attribute="red", column="color", unwrap=False)
            assert g2._nodes["node_final"].tolist() == ["a", "~b~ ~c~", "~b~ ~c~"]
            assert list(zip(g2._edges["src_final"], g2._edges["dst_final"])) == expected_edges

    def test_collapse_nonmatching_cycle_terminates_without_matching_nodes(self):
        cases = [
            (["a", "b"], [("a", "b")]),
            (["a", "b"], [("a", "b"), ("b", "a")]),
            (["a", "b", "c"], [("a", "b"), ("b", "c"), ("c", "a")]),
        ]
        old_limit = sys.getrecursionlimit()
        try:
            sys.setrecursionlimit(150)
            for node_ids, edge_rows in cases:
                nodes = pd.DataFrame({"id": node_ids, "color": ["other"] * len(node_ids)})
                g = (
                    CGFull()
                    .nodes(nodes, "id")
                    .edges(pd.DataFrame(edge_rows, columns=["s", "d"]), "s", "d")
                )
                g2 = g.collapse(node="a", attribute="red", column="color", unwrap=False)
                assert g2._nodes["node_final"].tolist() == node_ids
                assert list(zip(g2._edges["src_final"], g2._edges["dst_final"])) == edge_rows
        finally:
            sys.setrecursionlimit(old_limit)

    def test_collapse_nonmatching_cycle_visits_reachable_matching_branch(self):
        nodes = pd.DataFrame(
            {"id": ["a", "b", "c", "d"], "color": ["other", "other", "red", "red"]}
        )
        cases = [
            (
                [("a", "b"), ("b", "a"), ("b", "c"), ("c", "d")],
                [("a", "b"), ("b", "a"), ("b", "~c~ ~d~"), ("~c~ ~d~", "~c~ ~d~")],
            ),
            (
                [("a", "b"), ("b", "c"), ("b", "a"), ("c", "d")],
                [("a", "b"), ("b", "~c~ ~d~"), ("b", "a"), ("~c~ ~d~", "~c~ ~d~")],
            ),
            (
                [("a", "b"), ("b", "b"), ("b", "c"), ("c", "d")],
                [("a", "b"), ("b", "b"), ("b", "~c~ ~d~"), ("~c~ ~d~", "~c~ ~d~")],
            ),
            (
                [("a", "b"), ("b", "c"), ("b", "b"), ("c", "d")],
                [("a", "b"), ("b", "~c~ ~d~"), ("b", "b"), ("~c~ ~d~", "~c~ ~d~")],
            ),
        ]
        old_limit = sys.getrecursionlimit()
        try:
            sys.setrecursionlimit(150)
            for edge_rows, expected_edges in cases:
                g = (
                    CGFull()
                    .nodes(nodes, "id")
                    .edges(pd.DataFrame(edge_rows, columns=["s", "d"]), "s", "d")
                )
                g2 = g.collapse(node="a", attribute="red", column="color", unwrap=False)
                assert g2._nodes["node_final"].tolist() == ["a", "b", "~c~ ~d~", "~c~ ~d~"]
                assert list(zip(g2._edges["src_final"], g2._edges["dst_final"])) == expected_edges
        finally:
            sys.setrecursionlimit(old_limit)

    def test_collapse_preserves_distinct_incoming_paths_matching_cycles_and_repeat(self):
        nodes = pd.DataFrame(
            {
                "id": ["a", "x", "y", "m", "n"],
                "color": ["other", "other", "other", "red", "red"],
            }
        )
        edges = pd.DataFrame(
            [("a", "a"), ("a", "x"), ("a", "y"), ("x", "m"), ("y", "m"), ("m", "n"), ("n", "m")],
            columns=["s", "d"],
        )
        g = CGFull().nodes(nodes, "id").edges(edges, "s", "d")
        g2 = g.collapse(node="a", attribute="red", column="color", unwrap=False)
        assert g2._nodes["node_final"].tolist() == ["a", "x", "y", "~m~ ~n~", "~m~ ~n~"]
        assert list(zip(g2._edges["src_final"], g2._edges["dst_final"])) == [
            ("a", "a"),
            ("a", "x"),
            ("a", "y"),
            ("x", "~m~ ~n~"),
            ("y", "~m~ ~n~"),
            ("~m~ ~n~", "~m~ ~n~"),
            ("~m~ ~n~", "~m~ ~n~"),
        ]

        chain_nodes = pd.DataFrame(
            {"id": ["a", "b", "c", "d", "e"], "level": ["0", "1", "1", "2", "2"]}
        )
        chain_edges = pd.DataFrame(
            [("a", "b"), ("b", "c"), ("c", "b"), ("c", "d"), ("d", "e")],
            columns=["s", "d"],
        )
        g_chain = CGFull().nodes(chain_nodes, "id").edges(chain_edges, "s", "d")
        g_step1 = g_chain.collapse(node="a", attribute="1", column="level", unwrap=False)
        assert g_step1._nodes["node_final"].tolist() == ["a", "~b~ ~c~", "~b~ ~c~", "d", "e"]

        g_from_root = g_step1.collapse(node="a", attribute="2", column="level", unwrap=False)
        assert g_from_root._nodes["node_final"].tolist() == [
            "a",
            "~b~ ~c~",
            "~b~ ~c~",
            "~d~ ~e~",
            "~d~ ~e~",
        ]

        g_from_supernode = g_step1.collapse(
            node="~b~ ~c~", attribute="2", column="level", unwrap=False
        )
        assert g_from_supernode._nodes["node_final"].tolist() == [
            "a",
            "~b~ ~c~",
            "~b~ ~c~",
            "~d~ ~e~",
            "~d~ ~e~",
        ]

        mixed_nodes = pd.DataFrame(
            {
                "id": ["a", "x", "y", "m"],
                "color": ["other", "other", "red", "red"],
            }
        )
        mixed_edges = pd.DataFrame(
            [("a", "x"), ("x", "m"), ("a", "y"), ("y", "m")],
            columns=["s", "d"],
        )
        g_mixed = CGFull().nodes(mixed_nodes, "id").edges(mixed_edges, "s", "d")
        g_mixed_out = g_mixed.collapse(node="a", attribute="red", column="color", unwrap=False)
        assert g_mixed_out._nodes["node_final"].tolist() == ["a", "x", "~m~ ~y~", "~m~ ~y~"]
        assert list(zip(g_mixed_out._edges["src_final"], g_mixed_out._edges["dst_final"])) == [
            ("a", "x"),
            ("x", "~m~ ~y~"),
            ("a", "~m~ ~y~"),
            ("~m~ ~y~", "~m~ ~y~"),
        ]


@pytest.mark.parametrize("unwrap", [False, True])
@pytest.mark.parametrize("verbose", [False, True])
@pytest.mark.parametrize("dtype", ["string", "object"])
def test_collapse_filtered_out_edges(dtype, verbose, unwrap):
    nodes = pd.DataFrame({"id": pd.Series(["a", "b", "c"], dtype=dtype), "k": [1, 0, 0]})
    edges = pd.DataFrame({"s": ["b"], "d": ["c"]}, dtype=dtype).assign(weight=pd.Series([1], dtype="Int64"))
    graph = gr.nodes(nodes, "id").edges(edges, "s", "d")
    filtered = graph.edges(edges[edges["weight"] > 1])
    original_nodes = filtered._nodes.copy()
    original_edges = filtered._edges.copy()

    control = graph.collapse(node="a", column="k", attribute=1, unwrap=unwrap, verbose=verbose)
    out = filtered.collapse(node="a", column="k", attribute=1, unwrap=unwrap, verbose=verbose)

    assert (out._node, out._source, out._destination) == ("node_final", "src_final", "dst_final")
    assert out._nodes[out._node].tolist() == ["a" if unwrap else "~a~", "b", "c"]
    pd.testing.assert_frame_equal(out._nodes, control._nodes)
    pd.testing.assert_frame_equal(out._edges, control._edges.iloc[:0])
    assert (filtered._node, filtered._source, filtered._destination) == ("id", "s", "d")
    pd.testing.assert_frame_equal(filtered._nodes, original_nodes)
    pd.testing.assert_frame_equal(filtered._edges, original_edges)


@pytest.mark.parametrize("ids", [[], ["b", "c"]])
def test_collapse_empty_edges_without_start_node(ids):
    nodes = pd.DataFrame({"id": ids, "k": [1] * len(ids)}, dtype="object")
    edges = pd.DataFrame(columns=["s", "d"], dtype="string")
    out = gr.nodes(nodes, "id").edges(edges, "s", "d").collapse(node="a", column="k", attribute=1)

    assert (out._node, out._source, out._destination) == ("node_final", "src_final", "dst_final")
    assert out._nodes[out._node].tolist() == ids
    assert out._edges[[out._source, out._destination]].empty


@pytest.mark.parametrize("missing", ["id", "s", "d"])
def test_collapse_empty_tables_still_require_bound_columns(missing):
    nodes = pd.DataFrame(columns=["id", "k"], dtype="string").drop(columns=[missing], errors="ignore")
    edges = pd.DataFrame(columns=["s", "d"], dtype="string").drop(columns=[missing], errors="ignore")
    graph = gr.nodes(nodes, "id").edges(edges, "s", "d")
    with pytest.raises(KeyError) as exc:
        graph.collapse(node="a", column="k", attribute=1)
    assert exc.value.args == (missing,)


def test_collapse_verbose_estimate_preserves_large_graph():
    nodes = pd.DataFrame({"id": ["a", "b", "c"], "k": [1, 0, 0]})
    edges = pd.DataFrame({"s": ["b"] * 5001, "d": ["c"] * 5001})
    graph = gr.nodes(nodes, "id").edges(edges, "s", "d")

    quiet = graph.collapse(node="a", column="k", attribute=1, self_edges=True)
    verbose = graph.collapse(node="a", column="k", attribute=1, self_edges=True, verbose=True)

    pd.testing.assert_frame_equal(verbose._nodes, quiet._nodes)
    pd.testing.assert_frame_equal(verbose._edges, quiet._edges)
