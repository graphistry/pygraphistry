# -*- coding: utf-8 -*-

import datetime as dt, logging, pandas as pd, pyarrow as pa
import pytest

import graphistry, graphistry.plotter
import graphistry.PlotterBase as plotter_base
from common import NoAuthTestCase

logger = logging.getLogger(__name__)

nid = graphistry.plotter.Plotter._defaultNodeId

_EXPECTED_HYPERGRAPH_RESET_FIELDS = (
    "_node_embedding", "_node_encoder", "_node_features", "_node_features_raw",
    "_node_target", "_node_target_encoder", "_node_target_raw",
    "_edge_embedding", "_edge_encoder", "_edge_features", "_edge_features_raw",
    "_edge_target", "_edge_target_raw",
    "_weighted_adjacency_nodes", "_weighted_adjacency_edges", "_weighted_edges_df",
    "_weighted_edges_df_from_nodes", "_weighted_edges_df_from_edges", "_xy",
    "_umap", "_umap_engine", "_umap_params", "_umap_fit_kwargs", "_umap_transform_kwargs",
    "DGL_graph", "_adjacency", "_entity_to_index", "_index_to_entity",
    "_node2id", "_relation2id", "_id2node", "_id2relation", "_kg_embeddings",
    "_embed_model", "_train_idx", "_test_idx", "_num_nodes", "_train_split", "_eval_flag",
    "_build_new_embedding_model", "_triplets", "_relation", "dgl_initialized",
    "_gfql_index_registry", "_gfql_indexed_bindings_handoff", "_gfql_rows_base_graph",
    "_gfql_start_nodes", "_gfql_preserve_start_node_multiplicity",
    "_gfql_rows_edge_aliases", "_gfql_rows_node_aliases",
    "_cypher_entity_projection_kinds", "_cypher_entity_projection_presence",
    "_cypher_entity_projection_meta",
)
_EXPECTED_HYPERGRAPH_DYNAMIC_FIELDS = (
    "_weighted_adjacency", "_dgl_graph", "_MASK", "_removed_edges_previously",
    "_gfql_native_sp_cache",
)

triangleNodesDict = {
    "id": ["a", "b", "c"],
    "a1": [1, 2, 3],
    "a2": ["red", "blue", "green"],
    "🙈": ["æski ēˈmōjē", "😋", "s"],
}
triangleNodes = pd.DataFrame(triangleNodesDict)

hyper_df = pd.DataFrame({"aa": [0, 1, 2], "bb": ["a", "b", "c"], "cc": ["b", 0, 1]})

squareEvil = pd.DataFrame(
    {
        "src": [0, 1, 2, 3],
        "dst": [1, 2, 3, 0],
        "colors": [1, 1, 2, 2],
        "list_int": [[1], [2, 3], [4], []],
        "list_str": [["x"], ["1", "2"], ["y"], []],
        "list_bool": [[True], [True, False], [False], []],
        "list_date_str": [
            ["2018-01-01 00:00:00"],
            ["2018-01-02 00:00:00", "2018-01-03 00:00:00"],
            ["2018-01-05 00:00:00"],
            [],
        ],
        "list_date": [
            [pd.Timestamp("2018-01-05")],
            [pd.Timestamp("2018-01-05"), pd.Timestamp("2018-01-05")],
            [],
            [],
        ],
        "list_mixed": [[1], ["1", "2"], [False, None], []],
        "bool": [True, False, True, True],
        "char": ["a", "b", "c", "d"],
        "str": ["a", "b", "c", "d"],
        "ustr": [u"a", u"b", u"c", u"d"],
        "emoji": ["😋", "😋😋", "😋", "😋"],
        "int": [0, 1, 2, 3],
        "num": [0.5, 1.5, 2.5, 3.5],
        "date_str": [
            "2018-01-01 00:00:00",
            "2018-01-02 00:00:00",
            "2018-01-03 00:00:00",
            "2018-01-05 00:00:00",
        ],
        # API 1 BUG: Try with https://github.com/graphistry/pygraphistry/pull/126
        "date": [
            dt.datetime(2018, 1, 1),
            dt.datetime(2018, 1, 1),
            dt.datetime(2018, 1, 1),
            dt.datetime(2018, 1, 1),
        ],
        "time": [
            pd.Timestamp("2018-01-05"),
            pd.Timestamp("2018-01-05"),
            pd.Timestamp("2018-01-05"),
            pd.Timestamp("2018-01-05"),
        ],
        # API 2 BUG: Need timedelta in https://github.com/graphistry/pygraphistry/blob/master/graphistry/vgraph.py#L108
        "delta": [
            pd.Timedelta("1 day"),
            pd.Timedelta("1 day"),
            pd.Timedelta("1 day"),
            pd.Timedelta("1 day"),
        ],
    }
)
for c in squareEvil.columns:
    try:
        squareEvil[c + "_cat"] = squareEvil[c].astype("category")
    except:
        # lists aren't categorical
        # print('could not make categorical', c)
        1


def assertFrameEqual(df1, df2, **kwds):
    """Assert that two dataframes are equal, ignoring ordering of columns"""

    from pandas.testing import assert_frame_equal

    return assert_frame_equal(
        df1.sort_index(axis=1), df2.sort_index(axis=1), check_names=True, **kwds
    )


class TestHypergraphPlain(NoAuthTestCase):
    def test_hyperedges(self):

        h = graphistry.hypergraph(triangleNodes, verbose=False)

        self.assertEqual(
            len(h.keys()), len(["entities", "nodes", "edges", "events", "graph"])
        )

        edges = pd.DataFrame(
            {
                "a1": [1, 2, 3] * 4,
                "a2": ["red", "blue", "green"] * 4,
                "id": ["a", "b", "c"] * 4,
                "🙈": ["æski ēˈmōjē", "😋", "s"] * 4,
                "edgeType": [
                    "a1",
                    "a1",
                    "a1",
                    "a2",
                    "a2",
                    "a2",
                    "id",
                    "id",
                    "id",
                    "🙈",
                    "🙈",
                    "🙈",
                ],
                "attribID": [
                    "a1::1",
                    "a1::2",
                    "a1::3",
                    "a2::red",
                    "a2::blue",
                    "a2::green",
                    "id::a",
                    "id::b",
                    "id::c",
                    "🙈::æski ēˈmōjē",
                    "🙈::😋",
                    "🙈::s",
                ],
                "EventID": [
                    "EventID::0",
                    "EventID::1",
                    "EventID::2",
                    "EventID::0",
                    "EventID::1",
                    "EventID::2",
                    "EventID::0",
                    "EventID::1",
                    "EventID::2",
                    "EventID::0",
                    "EventID::1",
                    "EventID::2",
                ],
            }
        )

        assertFrameEqual(h["edges"], edges)
        for (k, v) in [("entities", 12), ("nodes", 15), ("edges", 12), ("events", 3)]:
            self.assertEqual(len(h[k]), v)

    def test_hyperedges_direct(self):

        h = graphistry.hypergraph(hyper_df, verbose=False, direct=True)

        self.assertEqual(len(h["edges"]), 9)
        self.assertEqual(len(h["nodes"]), 9)

    def test_hyperedges_direct_categories(self):

        h = graphistry.hypergraph(
            hyper_df,
            verbose=False,
            direct=True,
            opts={"CATEGORIES": {"n": ["aa", "bb", "cc"]}},
        )

        self.assertEqual(len(h["edges"]), 9)
        self.assertEqual(len(h["nodes"]), 6)

    def test_hyperedges_direct_manual_shaping(self):

        h1 = graphistry.hypergraph(
            hyper_df,
            verbose=False,
            direct=True,
            opts={"EDGES": {"aa": ["cc"], "cc": ["cc"]}},
        )
        self.assertEqual(len(h1["edges"]), 6)

        h2 = graphistry.hypergraph(
            hyper_df,
            verbose=False,
            direct=True,
            opts={"EDGES": {"aa": ["cc", "bb", "aa"], "cc": ["cc"]}},
        )
        self.assertEqual(len(h2["edges"]), 12)

    def test_drop_edge_attrs(self):

        h = graphistry.hypergraph(
            triangleNodes, ["id", "a1", "🙈"], verbose=False, drop_edge_attrs=True
        )

        self.assertEqual(
            len(h.keys()), len(["entities", "nodes", "edges", "events", "graph"])
        )

        edges = pd.DataFrame(
            {
                "edgeType": ["a1", "a1", "a1", "id", "id", "id", "🙈", "🙈", "🙈"],
                "attribID": [
                    "a1::1",
                    "a1::2",
                    "a1::3",
                    "id::a",
                    "id::b",
                    "id::c",
                    "🙈::æski ēˈmōjē",
                    "🙈::😋",
                    "🙈::s",
                ],
                "EventID": [
                    "EventID::0",
                    "EventID::1",
                    "EventID::2",
                    "EventID::0",
                    "EventID::1",
                    "EventID::2",
                    "EventID::0",
                    "EventID::1",
                    "EventID::2",
                ],
            }
        )

        assertFrameEqual(h["edges"], edges)
        for (k, v) in [("entities", 9), ("nodes", 12), ("edges", 9), ("events", 3)]:
            self.assertEqual(len(h[k]), v)

    def test_drop_edge_attrs_direct(self):

        h = graphistry.hypergraph(
            triangleNodes,
            ["id", "a1", "🙈"],
            verbose=False,
            direct=True,
            drop_edge_attrs=True,
            opts={"EDGES": {"id": ["a1"], "a1": ["🙈"]}},
        )

        logger.debug("h.nodes: %s", h["graph"]._nodes)
        logger.debug("h.edges: %s", h["graph"]._edges)

        self.assertEqual(
            len(h.keys()), len(["entities", "nodes", "edges", "events", "graph"])
        )

        edges = pd.DataFrame(
            {
                "edgeType": ["a1::🙈", "a1::🙈", "a1::🙈", "id::a1", "id::a1", "id::a1"],
                "src": ["a1::1", "a1::2", "a1::3", "id::a", "id::b", "id::c"],
                "dst": ["🙈::æski ēˈmōjē", "🙈::😋", "🙈::s", "a1::1", "a1::2", "a1::3"],
                "EventID": [
                    "EventID::0",
                    "EventID::1",
                    "EventID::2",
                    "EventID::0",
                    "EventID::1",
                    "EventID::2",
                ],
            }
        )

        assertFrameEqual(h["edges"], edges)
        for (k, v) in [("entities", 9), ("nodes", 9), ("edges", 6), ("events", 0)]:
            logger.error("testing: %s", k)
            logger.error("actual: %s", h[k])
            self.assertEqual(len(h[k]), v)

    def test_drop_na_hyper(self):

        df = pd.DataFrame({"a": ["a", None, "c"], "i": [1, 2, None]})

        hg = graphistry.hypergraph(df, drop_na=True)

        assert len(hg["graph"]._nodes) == 7
        assert len(hg["graph"]._edges) == 4

    def test_drop_na_direct(self):

        df = pd.DataFrame({"a": ["a", None, "a"], "i": [1, 1, None]})

        hg = graphistry.hypergraph(df, drop_na=True, direct=True)

        assert len(hg["graph"]._nodes) == 2
        assert len(hg["graph"]._edges) == 1

    def test_skip_na_hyperedge(self):

        nans_df = pd.DataFrame({"x": ["a", "b", "c"], "y": ["aa", None, "cc"]})
        expected_hits = ["a", "b", "c", "aa", "cc"]

        skip_attr_h_edges = graphistry.hypergraph(nans_df, drop_edge_attrs=True)[
            "edges"
        ]
        self.assertEqual(len(skip_attr_h_edges), len(expected_hits))

        default_h_edges = graphistry.hypergraph(nans_df)["edges"]
        self.assertEqual(len(default_h_edges), len(expected_hits))

    #categorical astype(str) throws a warning
    @pytest.mark.filterwarnings("ignore:invalid value encountered in cast")
    def test_hyper_evil(self):
        graphistry.hypergraph(squareEvil)

    def test_hyper_to_pa_vanilla(self):

        df = pd.DataFrame({"x": ["a", "b", "c"], "y": ["d", "e", "f"]})

        hg = graphistry.hypergraph(df)
        nodes_arr = pa.Table.from_pandas(hg["graph"]._nodes)
        assert len(nodes_arr) == 9
        edges_err = pa.Table.from_pandas(hg["graph"]._edges)
        assert len(edges_err) == 6

    def test_hyper_to_pa_mixed(self):

        df = pd.DataFrame({"x": ["a", "b", "c"], "y": [1, 2, 3]})

        hg = graphistry.hypergraph(df)
        nodes_arr = pa.Table.from_pandas(hg["graph"]._nodes)
        assert len(nodes_arr) == 9
        edges_err = pa.Table.from_pandas(hg["graph"]._edges)
        assert len(edges_err) == 6

    def test_hyper_to_pa_na(self):

        df = pd.DataFrame({"x": ["a", None, "c"], "y": [1, 2, None]})

        hg = graphistry.hypergraph(df, drop_na=False)
        nodes_arr = pa.Table.from_pandas(hg["graph"]._nodes)
        assert len(hg["graph"]._nodes) == 9
        assert len(nodes_arr) == 9
        edges_err = pa.Table.from_pandas(hg["graph"]._edges)
        assert len(hg["graph"]._edges) == 6
        assert len(edges_err) == 6

    def test_hyper_to_pa_all(self):
        hg = graphistry.hypergraph(triangleNodes, ["id", "a1", "🙈"])
        nodes_arr = pa.Table.from_pandas(hg["graph"]._nodes)
        assert len(hg["graph"]._nodes) == 12
        assert len(nodes_arr) == 12
        edges_err = pa.Table.from_pandas(hg["graph"]._edges)
        assert len(hg["graph"]._edges) == 9
        assert len(edges_err) == 9

    def test_hyper_to_pa_all_direct(self):
        hg = graphistry.hypergraph(triangleNodes, ["id", "a1", "🙈"], direct=True)
        nodes_arr = pa.Table.from_pandas(hg["graph"]._nodes)
        assert len(hg["graph"]._nodes) == 9
        assert len(nodes_arr) == 9
        edges_err = pa.Table.from_pandas(hg["graph"]._edges)
        assert len(hg["graph"]._edges) == 9
        assert len(edges_err) == 9


@pytest.mark.parametrize("client_owned", [False, True])
def test_hypergraph_resets_only_returned_graph_topology_state(client_owned):
    owner = graphistry.client().bind() if client_owned else graphistry.bind()
    old_nodes = pd.DataFrame({"id": [1], "stale_node": ["red"], "type": ["old"]})
    old_edges = pd.DataFrame({"src": [1], "dst": [1], "stale_edge": ["red"], "edgeType": ["old"]})
    graph = (
        owner.bind(
            source="src", destination="dst", node="id",
            point_label="stale_label", point_color="stale_node", point_size="type",
            edge_color="stale_edge", edge_size="edgeType",
        )
        .edges(old_edges)
        .nodes(old_nodes)
        .encode_point_color("stale_node")
        .encode_point_size("type", categorical_mapping={"old": 2})
        .encode_edge_color("stale_edge")
        .encode_edge_size("edgeType", categorical_mapping={"old": 2})
    )
    graph._dataset_id = None
    graph._url = "old-url"
    graph._nodes_file_id = "old-node-file"
    graph._edges_file_id = "old-edge-file"
    graph._name = "same name"
    graph._description = "same description"
    graph._privacy = "same privacy"
    graph._style = {"page": {"title": "same style"}}
    graph._height = 840
    graph._render = "url"
    graph._url_params = {"play": 0, "custom": "keep"}
    graph.search_index = object()

    fresh = type(graph)(pygraphistry=graph._pygraphistry)
    reset_fields = getattr(
        plotter_base, "_HYPERGRAPH_TOPOLOGY_RESET_FIELDS", _EXPECTED_HYPERGRAPH_RESET_FIELDS
    )
    dynamic_fields = getattr(
        plotter_base, "_HYPERGRAPH_DYNAMIC_STATE_FIELDS", _EXPECTED_HYPERGRAPH_DYNAMIC_FIELDS
    )
    assert reset_fields == _EXPECTED_HYPERGRAPH_RESET_FIELDS
    assert dynamic_fields == _EXPECTED_HYPERGRAPH_DYNAMIC_FIELDS
    for attribute in reset_fields:
        assert hasattr(fresh, attribute), attribute
        setattr(graph, attribute, object())
    for attribute in dynamic_fields:
        assert not hasattr(fresh, attribute), attribute
        setattr(graph, attribute, object())

    graph._gfql_search_any_categorical_columns = {
        "nodes": frozenset({"old-node"}), "edges": frozenset({"old-edge"})
    }
    graph._gfql_schema = object()
    graph._metric = "cosine"
    graph._n_neighbors = 21
    graph._min_dist = 0.25
    graph._spread = 1.5
    graph._n_components = 3
    graph._local_connectivity = 2
    graph._repulsion_strength = 2.0
    graph._negative_sample_rate = 7
    graph._suffix = "_custom"

    original_encodings = graph._complex_encodings
    original_nodes = graph._nodes
    original_edges = graph._edges
    original_session = graph.session
    original_auth = graph._pygraphistry
    events = pd.DataFrame({"kind": ["a"]})
    out = graph.hypergraph(events, entity_types=["kind"], verbose=False)

    assert out is not graph
    assert graph._nodes is original_nodes and graph._edges is original_edges
    assert graph._url == "old-url" and graph._nodes_file_id == "old-node-file"
    assert out.session is original_session and out._pygraphistry is original_auth
    assert out._name == "same name" and out._description == "same description"
    assert out._privacy == "same privacy" and out._style == {"page": {"title": "same style"}}
    assert out._height == 840 and out._render == "url"
    assert out._url_params == {"play": 0, "custom": "keep"}
    assert out._dataset_id is None
    assert out._url is None and out._nodes_file_id is None and out._edges_file_id is None
    assert out._point_label is None and out._point_color is None and out._point_size == "type"
    assert out._edge_color is None and out._edge_size == "edgeType"
    assert "search_index" not in vars(out) and "search_index" in vars(graph)
    assert out._complex_encodings is not original_encodings
    node_default = out._complex_encodings["node_encodings"]["default"]
    edge_default = out._complex_encodings["edge_encodings"]["default"]
    assert "pointColorEncoding" not in node_default
    assert node_default["pointSizeEncoding"]["attribute"] == "type"
    assert "edgeColorEncoding" not in edge_default
    assert edge_default["edgeSizeEncoding"]["attribute"] == "edgeType"
    fresh = type(out)(pygraphistry=out._pygraphistry)
    for attribute in reset_fields:
        assert getattr(out, attribute) == getattr(fresh, attribute), attribute
    for attribute in dynamic_fields:
        assert not hasattr(out, attribute), attribute
    assert out._gfql_search_any_categorical_columns == {"nodes": frozenset(), "edges": frozenset()}
    assert out._gfql_schema is graph._gfql_schema
    assert out._metric == "cosine" and out._n_neighbors == 21 and out._min_dist == 0.25
    assert out._spread == 1.5 and out._n_components == 3 and out._suffix == "_custom"
    assert out._local_connectivity == 2 and out._repulsion_strength == 2.0
    assert out._negative_sample_rate == 7

def test_hypergraph_all_return_keeps_other_shapes():
    out = graphistry.bind().hypergraph(
        pd.DataFrame({"kind": ["a"]}), entity_types=["kind"], verbose=False, return_as="all"
    )
    assert set(out) == {"entities", "events", "edges", "nodes", "graph"}
    assert isinstance(out["graph"]._nodes, pd.DataFrame)
    assert len(out["nodes"]) == len(out["graph"]._nodes)
