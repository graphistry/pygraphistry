# -*- coding: utf-8 -*-

import datetime as dt, logging, pandas as pd, pyarrow as pa
import pytest

import graphistry, graphistry.plotter
from graphistry.Engine import Engine
from graphistry.hyper_dask import df_coercion
from common import NoAuthTestCase

logger = logging.getLogger(__name__)

nid = graphistry.plotter.Plotter._defaultNodeId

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


@pytest.mark.parametrize("direct", [False, True])
def test_hypergraph_integer_column_names_match_string_names(direct):
    rows = [["a", "b"], ["c", "d"]]
    by_int = graphistry.hypergraph(pd.DataFrame(rows), direct=direct, verbose=False)
    by_str = graphistry.hypergraph(pd.DataFrame(rows, columns=["0", "1"]), direct=direct, verbose=False)
    for key, columns in (("nodes", ["nodeID", "type"]), ("edges", ["edgeType", "src", "dst"] if direct else ["edgeType", "attribID"])):
        pd.testing.assert_frame_equal(by_int[key][columns], by_str[key][columns])


@pytest.mark.parametrize("direct", [False, True])
def test_hypergraph_mixed_column_names_and_categories(direct):
    events = pd.DataFrame({0: ["a", "c"], "name": ["b", "d"]})
    out = graphistry.hypergraph(events, direct=direct, verbose=False, opts={"CATEGORIES": {"k": [0, "name"]}})
    assert {"k::a", "k::b", "k::c", "k::d"} <= set(out["nodes"]["nodeID"])


def test_hypergraph_integer_column_names_work_with_edges_option():
    events = pd.DataFrame([["a", "b", "c"]])
    out = graphistry.hypergraph(events, direct=True, verbose=False, opts={"EDGES": {0: [2]}})
    assert out["edges"][["src", "dst"]].values.tolist() == [["0::a", "2::c"]]


def test_hypergraph_rejects_column_names_that_collide_as_strings():
    with pytest.raises(ValueError, match="unique"):
        graphistry.hypergraph(pd.DataFrame({0: ["a"], "0": ["b"]}), verbose=False)


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("options", [
    {"entity_types": ["name", "city"]},
    {"opts": {"SKIP": [0]}},
    {"opts": {"EVENTID": "0"}},
    {"opts": {"EDGES": {0: ["name"]}}},
])
def test_hypergraph_integer_name_on_any_column_matches_string_names(options, direct):
    rows = [["e1", "a", "x"], ["e2", "b", "x"]]
    as_strings = {**options, "opts": {
        k: [str(c) for c in v] if k == "SKIP" else {str(c): d for c, d in v.items()} if k == "EDGES" else v
        for k, v in options.get("opts", {}).items()
    }}
    events = pd.DataFrame(rows, columns=[0, "name", "city"])
    by_int = graphistry.hypergraph(events, direct=direct, verbose=False, **options)["graph"]
    by_str = graphistry.hypergraph(pd.DataFrame(rows, columns=["0", "name", "city"]), direct=direct, verbose=False, **as_strings)["graph"]
    assert sorted(by_int._nodes["nodeID"]) == sorted(by_str._nodes["nodeID"])
    assert len(by_int._edges) == len(by_str._edges)
    assert list(events.columns) == [0, "name", "city"]


def test_hypergraph_multi_level_column_names():
    events = pd.DataFrame({("a", "x"): ["1"], ("b", "y"): ["2"]})
    nodes = graphistry.hypergraph(events, direct=True, verbose=False)["graph"]._nodes
    assert sorted(nodes["nodeID"]) == ["('a', 'x')::1", "('b', 'y')::2"]


def test_hypergraph_options_match_non_string_names_by_value():
    events = pd.DataFrame({2020.0: ["x"], "a": ["1"], "b": ["2"]})
    opts = {"SKIP": [2020]}
    g = graphistry.hypergraph(events, direct=True, verbose=False, opts=opts)["graph"]
    assert sorted(g._nodes["nodeID"]) == ["a::1", "b::2"]
    assert "2020.0" in g._edges.columns and 2020.0 not in g._edges.columns
    assert opts == {"SKIP": [2020]}


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("engine", ["polars", "polars-gpu", Engine.POLARS])
@pytest.mark.parametrize("to_input", [lambda df: df, pa.Table.from_pandas], ids=["pandas", "arrow"])
def test_hypergraph_polars_engine_raises_a_clear_error(to_input, engine, direct):
    """hypergraph() has no Polars implementation yet (#1775)."""
    events = to_input(pd.DataFrame({"a": ["x", "y"], "b": [1, 2]}))
    with pytest.raises(ValueError, match=r"hypergraph\(\) does not support engine='polars"):
        graphistry.hypergraph(events, engine=engine, direct=direct, verbose=False)


def test_df_coercion_raises_for_an_unsupported_engine():
    with pytest.raises(ValueError, match="Did not get a value Engine type"):
        df_coercion(pd.DataFrame({"a": [1]}), Engine.POLARS)


BINDING_NAMED_COLUMNS = [
    ["user", "src"], ["dst", "src"], ["src", "dst"], ["port", "src", "dst"],
    ["edgeType", "user"], ["src", "edgeType"], ["attribID", "user"], ["category", "user"],
]


@pytest.mark.parametrize("drop_edge_attrs", [False, True])
@pytest.mark.parametrize("direct", [True, False])
@pytest.mark.parametrize("columns", BINDING_NAMED_COLUMNS, ids=lambda columns: "-".join(columns))
def test_entity_column_named_like_an_edge_binding(columns, direct, drop_edge_attrs):
    """A column such as ``src`` is still an entity: every edge ends at a node made from its own value."""
    rows = pd.DataFrame({column: [f"{column}1", f"{column}2"] for column in columns})
    result = graphistry.hypergraph(rows, direct=direct, drop_edge_attrs=drop_edge_attrs, verbose=False)
    graph = result["graph"]
    ends = list(zip(graph._edges[graph._source], graph._edges[graph._destination]))
    entity = {column: [f"{column}::{value}" for value in rows[column]] for column in columns}
    if direct:
        expected = [pair for i, a in enumerate(columns) for b in columns[i + 1:] for pair in zip(entity[a], entity[b])]
    else:
        expected = [(f"{value}", f"EventID::{row}") for column in columns for row, value in enumerate(entity[column])]
    assert sorted(ends) == sorted(expected)
    assert set(sum(map(list, ends), [])) == set(graph._nodes[graph._node])


def test_entity_column_named_like_an_edge_binding_with_categories():
    rows = pd.DataFrame({"category": ["c1", "c2"], "src": ["10.0.0.1", "10.0.0.2"]})
    graph = graphistry.hypergraph(
        rows, direct=True, opts={"CATEGORIES": {"ip": ["src"]}}, verbose=False)["graph"]
    ends = zip(graph._edges[graph._source], graph._edges[graph._destination])
    assert sorted(ends) == [("category::c1", "ip::10.0.0.1"), ("category::c2", "ip::10.0.0.2")]


@pytest.mark.parametrize("opts", [{"SOURCE": "b"}, {"DESTINATION": "a"}, {"EDGETYPE": "a"}, {"SOURCE": 5}, {"EDGETYPE": 7}])
def test_edge_binding_named_by_an_option(opts):
    """An option can give an edge column the name of an entity column, or a name that is not a string."""
    rows = pd.DataFrame({"a": ["1", "2"], "b": ["x", "y"]})
    graph = graphistry.hypergraph(rows, direct=True, opts=opts, verbose=False)["graph"]
    ends = zip(graph._edges[graph._source], graph._edges[graph._destination])
    assert sorted(ends) == [("a::1", "b::x"), ("a::2", "b::y")]
