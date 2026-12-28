import pandas as pd
from common import NoAuthTestCase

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


def _collapse_pair(src, dst, start, unwrap):
    nodes = pd.DataFrame({"id": [src, dst], "kind": ["k", "k"]})
    edges = pd.DataFrame({"s": [src], "d": [dst]})
    g = CGFull().nodes(nodes, "id").edges(edges, "s", "d")
    out = g.collapse(node=start, attribute="k", column="kind", unwrap=unwrap, verbose=False)
    return (
        out._nodes["node_final"].tolist(),
        out._edges["src_final"].tolist(),
        out._edges["dst_final"].tolist(),
    )


class TestCollapseTildeIds(NoAuthTestCase):

    def test_plain_id_control(self):
        assert _collapse_pair("ab", "c", "ab", unwrap=False) == (
            ["~ab~ ~c~", "~ab~ ~c~"], ["~ab~ ~c~"], ["~ab~ ~c~"]
        )
        assert _collapse_pair("ab", "c", "ab", unwrap=True) == (
            ["ab c", "ab c"], ["ab c"], ["ab c"]
        )

    def test_tilde_in_either_endpoint_collapses_and_unwraps_literally(self):
        # collapse follows outgoing edges, so the traversal starts at the source
        for src, dst in [("a~b", "c"), ("c", "a~b"), ("a~", "~c")]:
            nodes, srcs, dsts = _collapse_pair(src, dst, src, unwrap=False)
            assert len(set(nodes + srcs + dsts)) == 1, (src, dst, nodes, srcs, dsts)
            nodes, srcs, dsts = _collapse_pair(src, dst, src, unwrap=True)
            labels = set(nodes + srcs + dsts)
            assert len(labels) == 1, (src, dst, labels)
            assert sorted(labels.pop().split()) == sorted([src, dst]), (src, dst, nodes)

    def test_tilde_id_is_not_conflated_with_plain_id(self):
        nodes = pd.DataFrame({"id": ["ab", "a~b", "c"], "kind": ["x", "k", "k"]})
        edges = pd.DataFrame({"s": ["a~b", "ab"], "d": ["c", "c"]})
        g = CGFull().nodes(nodes, "id").edges(edges, "s", "d")
        out = g.collapse(node="a~b", attribute="k", column="kind", unwrap=True, verbose=False)
        final = dict(zip(out._nodes["id"], out._nodes["node_final"]))
        assert final == {"ab": "ab", "a~b": "a~b c", "c": "a~b c"}

    def test_untouched_tilde_id_keeps_its_characters_when_unwrapped(self):
        nodes = pd.DataFrame({"id": ["a~b", "c"], "kind": ["x", "k"]})
        edges = pd.DataFrame({"s": ["a~b"], "d": ["c"]})
        g = CGFull().nodes(nodes, "id").edges(edges, "s", "d")
        out = g.collapse(node="a~b", attribute="k", column="kind", unwrap=True, verbose=False)
        assert dict(zip(out._nodes["id"], out._nodes["node_final"]))["a~b"] == "a~b"

    def test_percent_ids_round_trip(self):
        assert _collapse_pair("50%7E", "c", "50%7E", unwrap=True)[0] == ["50%7E c", "50%7E c"]
        assert _collapse_pair("50%", "c", "50%", unwrap=True)[0] == ["50% c", "50% c"]
