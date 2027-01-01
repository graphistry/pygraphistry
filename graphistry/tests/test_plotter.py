# -*- coding: utf-8 -*-
from graphistry.tests.gpu_lanes import CUDF_LANE

import copy, datetime as dt, graphistry, numpy as np, os, pandas as pd, pyarrow as pa, pytest

from unittest.mock import patch
from graphistry.tests.common import NoAuthTestCase
from graphistry.constants import NODE


maybe_cudf = None
if CUDF_LANE:
    import cudf

    maybe_cudf = cudf


triangleEdges = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
triangleNodes = pd.DataFrame(
    {"id": ["a", "b", "c"], "a1": [1, 2, 3], "a2": ["red", "blue", "green"]}
)
triangleNodesRich = pd.DataFrame(
    {
        "id": ["a", "b", "c"],
        "a1": [1, 2, 3],
        "a2": ["red", "blue", "green"],
        "a3": [True, False, False],
        "a4": [0.5, 1.5, 1000.3],
        "a5": [
            dt.datetime.fromtimestamp(x) for x in [1440643875, 1440644191, 1440645638]
        ],
        "a6": [u"æski ēˈmōjē", u"😋", "s"],
    }
)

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


class Fake_Response(object):
    def raise_for_status(self):
        pass

    def json(self):
        # Include all fields needed by different endpoints:
        # - 'token': for refresh endpoint
        # - 'data': for create_dataset endpoint (api=3)
        # - 'dataset', 'viztoken': for legacy compatibility
        return {
            "success": True,
            "token": "faketoken",
            "dataset": "fakedatasetname",
            "viztoken": "faketoken",
            "data": {"dataset_id": "fakedatasetname", "viztoken": "faketoken"}
        }

    status_code = 200
    text = '{"success": true}'  # Required for error handling in arrow_uploader

def assertFrameEqual(df1, df2, **kwds):
    """Assert that two dataframes are equal, ignoring ordering of columns"""

    from pandas.testing import assert_frame_equal

    return assert_frame_equal(
        df1.sort_index(axis=1), df2.sort_index(axis=1), check_names=True, **kwds
    )


class TestPlotterConversions(NoAuthTestCase):
    @pytest.mark.xfail(raises=ModuleNotFoundError)
    def test_igraph2pandas(self):
        import igraph

        ig = igraph.Graph.Tree(4, 2)
        ig.vs["vattrib"] = 0
        ig.es["eattrib"] = 1

        with pytest.warns(DeprecationWarning):
            (e, n) = graphistry.bind(source="src", destination="dst").igraph2pandas(ig)

        edges = pd.DataFrame(
            {
                "dst": {0: 1, 1: 2, 2: 3},
                "src": {0: 0, 1: 0, 2: 1},
                "eattrib": {0: 1, 1: 1, 2: 1},
            }
        )
        nodes = pd.DataFrame(
            {
                NODE: {0: 0, 1: 1, 2: 2, 3: 3},
                "vattrib": {0: 0, 1: 0, 2: 0, 3: 0},
            }
        )

        assertFrameEqual(e, edges)
        assertFrameEqual(n, nodes)

    @pytest.mark.xfail(raises=ModuleNotFoundError)
    def test_pandas2igraph(self):
        plotter = graphistry.bind(source="src", destination="dst", node="id")
        with pytest.warns(DeprecationWarning):
            ig = plotter.pandas2igraph(triangleEdges)
        with pytest.warns(DeprecationWarning):
            (e, n) = plotter.igraph2pandas(ig)
        assertFrameEqual(e, triangleEdges[["src", "dst"]])
        assertFrameEqual(n, triangleNodes[["id"]])

    @pytest.mark.xfail(raises=ModuleNotFoundError)
    @pytest.mark.xfail(raises=ImportError)
    def test_networkx2igraph(self):
        import networkx as nx

        ng = nx.complete_graph(3)
        vs = [int(x) for x in nx.__version__.split(".")]
        x = vs[0]
        if x == 1:
            nx.set_node_attributes(ng, "vattrib", 0)
            nx.set_edge_attributes(ng, "eattrib", 1)
        else:
            nx.set_node_attributes(ng, 0, "vattrib")
            nx.set_edge_attributes(ng, 1, "eattrib")
        (e, n) = graphistry.bind(source="src", destination="dst").networkx2pandas(ng)

        edges = pd.DataFrame(
            {
                "dst": {0: 1, 1: 2, 2: 2},
                "src": {0: 0, 1: 0, 2: 1},
                "eattrib": {0: 1, 1: 1, 2: 1},
            }
        )
        nodes = pd.DataFrame(
            {NODE: {0: 0, 1: 1, 2: 2}, "vattrib": {0: 0, 1: 0, 2: 0}}
        )

        assertFrameEqual(e, edges)
        assertFrameEqual(n, nodes)

    def test_from_networkx_keeps_clashing_attributes_as_properties(self):
        nx = pytest.importorskip("networkx")

        ng = nx.DiGraph()
        ng.add_node("a", n="other")
        ng.add_edge("a", "b", src="10.0.0.1", dst="10.0.0.2")
        g = graphistry.bind().from_networkx(ng)
        assert g._edges.to_dict("records") == [
            {"src": "a", "dst": "b", "src_property": "10.0.0.1", "dst_property": "10.0.0.2"}
        ]
        assert g._nodes["n"].tolist() == ["a", "b"]
        assert g._nodes["n_property"].tolist()[0] == "other"
        # The input graph is left as it was
        assert ng.edges["a", "b"] == {"src": "10.0.0.1", "dst": "10.0.0.2"}
        assert ng.nodes["a"] == {"n": "other"}

    def test_networkx_clashes_on_a_later_row_move_the_whole_attribute(self):
        nx = pytest.importorskip("networkx")

        ng = nx.MultiDiGraph()
        ng.add_node("a", n="a")
        ng.add_node("b", n="other")
        ng.add_edge("a", "b", src="a")
        ng.add_edge("a", "b", src="10.0.0.1")
        g = graphistry.bind().from_networkx(ng)
        assert g._edges[["src", "dst", "src_property"]].values.tolist() == [
            ["a", "b", "a"], ["a", "b", "10.0.0.1"]
        ]
        assert g._nodes[["n", "n_property"]].values.tolist() == [["a", "a"], ["b", "other"]]

    def test_from_networkx_undirected_clash_keeps_endpoints(self):
        nx = pytest.importorskip("networkx")

        ng = nx.Graph()
        ng.add_nodes_from(["a", "b", "c"])
        ng.add_edge("a", "b", src="b", dst="a")  # the same edge, written backwards
        ng.add_edge("b", "c", src="10.0.0.1")
        edges = graphistry.bind().from_networkx(ng)._edges
        assert edges[["src", "dst"]].values.tolist() == [["a", "b"], ["b", "c"]]
        assert edges[["src_property", "dst_property"]].fillna("-").values.tolist() == [
            ["b", "a"], ["10.0.0.1", "-"]
        ]

    def test_from_networkx_property_names_already_in_use(self):
        nx = pytest.importorskip("networkx")

        ng = nx.DiGraph()
        ng.add_edge("a", "b", src="x", src_property="y")
        ng.add_edge("b", "c", src_property_="z")
        edges = graphistry.bind().from_networkx(ng)._edges
        assert edges["src"].tolist() == ["a", "b"]
        first = edges.iloc[0]
        assert [first["src_property"], first["src_property__"]] == ["y", "x"]

        # A bound column name is not reused either
        ng = nx.DiGraph()
        ng.add_edge("a", "b", s="x")
        g = graphistry.bind(source="s", destination="s_property").from_networkx(ng)
        assert g._edges[["s", "s_property", "s_property_"]].values.tolist() == [["a", "b", "x"]]

    def test_from_networkx_keeps_clashing_missing_and_array_values(self):
        nx = pytest.importorskip("networkx")

        for value in [None, float("nan"), pd.NA, np.array(["x", "y"])]:
            ng = nx.DiGraph()
            ng.add_node("a", n=value)
            ng.add_edge("a", "b", src=value)
            g = graphistry.bind().from_networkx(ng)
            assert g._edges["src"].tolist() == ["a"]
            kept = g._edges["src_property"].iloc[0]
            assert kept is value if isinstance(value, np.ndarray) else pd.isna(kept)
            assert g._nodes["n"].tolist() == ["a", "b"]

    def test_networkx_attributes_that_rename_the_whole_graph(self):
        nx = pytest.importorskip("networkx")

        renamed = nx.DiGraph()
        renamed.add_node(0, n="a")
        renamed.add_node(1, n="b")
        renamed.add_edge(0, 1, src="a", dst="b")
        g = graphistry.bind().from_networkx(renamed)
        assert g._edges[["src", "dst", "src_property", "dst_property"]].values.tolist() == [[0, 1, "a", "b"]]
        assert g._nodes[["n", "n_property"]].values.tolist() == [[0, "a"], [1, "b"]]
        g = graphistry.bind(source="s", destination="d", node="id").from_networkx(renamed)
        assert g._edges[["s", "d", "src", "dst"]].values.tolist() == [[0, 1, "a", "b"]]
        with pytest.raises(ValueError, match="Edge attribute"):
            graphistry.bind(source="src", destination="dst").networkx_checkoverlap(renamed)
        with pytest.raises(ValueError, match="Vertex attribute"):
            graphistry.bind(node="n").networkx_checkoverlap(renamed)

    def test_from_networkx_attributes_that_do_not_conflict(self):
        nx = pytest.importorskip("networkx")

        # A node may be named like the node column
        ng = nx.DiGraph()
        ng.add_edge("n", "m")
        assert graphistry.bind().from_networkx(ng)._nodes["n"].tolist() == ["n", "m"]

        # Attributes repeating the endpoints are fine, in either order when undirected
        for ng in [nx.DiGraph(), nx.Graph()]:
            ng.add_nodes_from(["b", "a"] if not ng.is_directed() else ["a", "b"])
            ng.add_edge("a", "b", src="a", dst="b")
            g = graphistry.bind().from_networkx(ng)
            assert g._edges[["src", "dst"]].values.tolist() == [["a", "b"]]

        # Other column names keep the attribute next to the endpoints
        ng = nx.DiGraph()
        ng.add_edge("a", "b", src="10.0.0.1")
        g = graphistry.bind(source="from_id", destination="to_id").from_networkx(ng)
        assert g._edges[["from_id", "to_id", "src"]].values.tolist() == [["a", "b", "10.0.0.1"]]

    def test_cypher_unconfigured(self):
        with pytest.raises(ValueError):
            graphistry.bind().cypher("MATCH (a)-[b]-(c) RETURN a,b,c")


class TestPlotterNameBindings(NoAuthTestCase):
    def test_bind_name(self):
        plotter = graphistry.bind().name("n")
        assert plotter._name == "n"

    def test_bind_description(self):
        plotter = graphistry.bind().description("d")
        assert plotter._description == "d"


class TestPlotterLabelInference(NoAuthTestCase):
    def test_infer_labels_predefined_title(self):
        g = graphistry.nodes(pd.DataFrame({"x": [1, 2], "y": [1, 2]})).bind(
            point_title="y"
        )
        g2 = g.infer_labels()
        assert g2._point_title == "y"

    def test_infer_labels_predefined_label(self):
        g = graphistry.nodes(pd.DataFrame({"x": [1, 2], "y": [1, 2]})).bind(
            point_label="y"
        )
        g2 = g.infer_labels()
        assert g2._point_label == "y"

    def test_infer_labels_infer_name_exact(self):
        g = graphistry.nodes(pd.DataFrame({"x": [1, 2], "name": [1, 2]}))
        g2 = g.infer_labels()
        assert g2._point_title == "name"

    def test_infer_labels_infer_name_substr(self):
        g = graphistry.nodes(pd.DataFrame({"x": [1, 2], "thename": [1, 2]}))
        g2 = g.infer_labels()
        assert g2._point_title == "thename"

    def test_infer_labels_infer_name_id_fallback(self):
        g = graphistry.nodes(pd.DataFrame({"x": [1, 2], "y": [1, 2]}), "y")
        g2 = g.infer_labels()
        assert g2._point_title == "y"

    def test_infer_labels_exn_unknown(self):
        g = graphistry.nodes(pd.DataFrame({"x": [1, 2], "y": [1, 2]}))
        with pytest.raises(ValueError):
            g.infer_labels()


class TestPlotterPandasConversions(NoAuthTestCase):
    def test_table_to_pandas_from_none(self):
        plotter = graphistry.bind()
        with pytest.warns(DeprecationWarning, match="_table_to_pandas"):
            assert plotter._table_to_pandas(None) is None

    def test_table_to_pandas_from_pandas(self):
        plotter = graphistry.bind()
        df = pd.DataFrame({"x": []})
        with pytest.warns(DeprecationWarning, match="_table_to_pandas"):
            assert isinstance(plotter._table_to_pandas(df), pd.DataFrame)

    def test_table_to_pandas_from_arrow(self):
        plotter = graphistry.bind()
        df = pd.DataFrame({"x": []})
        arr = pa.Table.from_pandas(df)
        with pytest.warns(DeprecationWarning, match="_table_to_pandas"):
            assert isinstance(plotter._table_to_pandas(arr), pd.DataFrame)

    @pytest.mark.skipif(
        not (CUDF_LANE),
        reason="cudf tests need TEST_CUDF=1",
    )
    def test_table_to_pandas_from_cudf(self):
        import cudf

        plotter = graphistry.bind()
        df = pd.DataFrame({"x": [1, 2, 3]})
        gdf = cudf.from_pandas(df)
        with pytest.warns(DeprecationWarning, match="_table_to_pandas"):
            out = plotter._table_to_pandas(gdf)
        assert isinstance(out, pd.DataFrame)
        assertFrameEqual(out, df)

    @pytest.mark.skipif(
        not ("TEST_DASK" in os.environ and os.environ["TEST_DASK"] == "1"),
        reason="dask tests need TEST_DASK=1",
    )
    def test_table_to_pandas_from_dask(self):
        import dask, dask.dataframe
        from dask.distributed import Client

        with Client(processes=True):
            plotter = graphistry.bind()
            df = pd.DataFrame({"x": [1, 2, 3]})
            ddf = dask.dataframe.from_pandas(df, npartitions=2)
            with pytest.warns(DeprecationWarning, match="_table_to_pandas"):
                out = plotter._table_to_pandas(ddf)
            assert isinstance(out, pd.DataFrame)
            assertFrameEqual(out, df)

    @pytest.mark.skipif(
        not ("TEST_DASK_CUDF" in os.environ and os.environ["TEST_DASK_CUDF"] == "1"),
        reason="dask_cudf tests need TEST_DASK_CUDF=1",
    )
    def test_table_to_pandas_from_dask_cudf(self):
        import cudf, dask_cudf

        plotter = graphistry.bind()
        df = pd.DataFrame({"x": [1, 2, 3]})
        gdf = cudf.from_pandas(df)
        dgdf = dask_cudf.from_cudf(gdf, npartitions=2)
        with pytest.warns(DeprecationWarning, match="_table_to_pandas"):
            out = plotter._table_to_pandas(dgdf)
        assert isinstance(out, pd.DataFrame)
        assertFrameEqual(out, df)


class TestPlotterArrowConversions(NoAuthTestCase):
    @classmethod
    def setUpClass(cls):
        graphistry.pygraphistry.PyGraphistry._is_authenticated = True
        graphistry.pygraphistry.PyGraphistry.store_token_creds_in_memory(True)
        graphistry.pygraphistry.PyGraphistry.relogin = lambda: True
        graphistry.register(api=3)

    def test_table_to_arrow_from_none(self):
        plotter = graphistry.bind()
        assert plotter._table_to_arrow(None) is None

    def test_table_to_arrow_from_pandas(self):
        plotter = graphistry.bind()
        df = pd.DataFrame({"x": []})
        assert isinstance(plotter._table_to_arrow(df), pa.Table)

    def test_table_to_arrow_from_arrow(self):
        plotter = graphistry.bind()
        df = pd.DataFrame({"x": []})
        arr = pa.Table.from_pandas(df)
        assert isinstance(plotter._table_to_arrow(arr), pa.Table)

    def test_plot_dispatch_arrow_deprecated_shim(self):
        g = graphistry.bind(source="s", destination="d")
        edges = pd.DataFrame({"s": [0], "d": [1]})
        with pytest.warns(DeprecationWarning, match="_plot_dispatch_arrow"):
            uploader = g._plot_dispatch_arrow(edges, None, "n", "d")
        assert isinstance(uploader.edges, pa.Table)

    def test_api3_plot_from_pandas(self):
        g = graphistry.edges(pd.DataFrame({"s": [0], "d": [0]})).bind(
            source="s", destination="d"
        )
        ds = g.plot(skip_upload=True)
        assert isinstance(ds.edges, pa.Table)

    @pytest.mark.xfail(raises=ModuleNotFoundError)
    def test_api3_plot_from_igraph(self):
        g = graphistry.bind(source="src", destination="dst", node="id")
        with pytest.warns(DeprecationWarning):
            ig = g.pandas2igraph(triangleEdges)
        with pytest.warns(DeprecationWarning):
            (e, n) = g.igraph2pandas(ig)
        g = g.edges(e).nodes(n)
        ds = g.plot(skip_upload=True)
        assert isinstance(ds.edges, pa.Table)
        assert isinstance(ds.nodes, pa.Table)

    def test_api3_plot_from_arrow(self):
        g = graphistry.edges(
            pa.Table.from_pandas(pd.DataFrame({"s": [0], "d": [0]}))
        ).bind(source="s", destination="d")
        ds = g.plot(skip_upload=True)
        assert isinstance(ds.edges, pa.Table)

    def test_api3_pdf_to_arrow_memoization(self):
        plotter = graphistry.bind()
        df = pd.DataFrame({"x": [1]})
        arr1 = plotter._table_to_arrow(df)
        arr2 = plotter._table_to_arrow(df)
        assert isinstance(arr1, pa.Table)
        assert arr1 is arr2

        arr3 = plotter._table_to_arrow(pd.DataFrame({"x": [1]}))
        assert arr1 is arr3

    def test_api3_pdf_to_renamed_arrow_memoization(self):
        plotter = graphistry.bind()
        df = pd.DataFrame({'x': [1]})
        arr1 = plotter._table_to_arrow(df)
        arr2 = plotter._table_to_arrow(df)
        assert isinstance(arr1, pa.Table)
        assert arr1 is arr2

        df2 = df.rename(columns={'x': 'y'})
        arr3 = plotter._table_to_arrow(df2)
        assert not (arr1 is arr3)

    def test_arrow_cache_respects_validate_mode(self):
        from graphistry.exceptions import ArrowConversionError

        plotter = graphistry.bind()
        df = pd.DataFrame({"v": [1, "x"]})
        fixed = plotter._table_to_arrow(df, validate_mode="autofix", emit_warnings=False)
        assert fixed.column("v").to_pylist() == ["1", "x"]
        for mode in ("strict", "strict-fast"):
            with pytest.raises(ArrowConversionError) as exc:
                plotter._table_to_arrow(df.copy(), validate_mode=mode, emit_warnings=False)
            assert exc.value.columns == ["v"]

    def test_arrow_cache_respects_dtype(self):
        plotter = graphistry.bind()
        for dtype in ("int8", "bool", "int64", "uint64"):
            df = pd.DataFrame({"v": pd.Series([0, 1], dtype=dtype)})
            expected = plotter._table_to_arrow(df, memoize=False)
            actual = plotter._table_to_arrow(df)
            assert actual.equals(expected)
            assert plotter._table_to_arrow(df.copy()) is actual

    def test_arrow_cache_respects_categories(self):
        plotter = graphistry.bind()
        values = ["a", "b"]
        for column in (
            pd.Categorical(values),
            pd.Categorical(values, categories=["b", "a"]),
            pd.Categorical(values, categories=["b", "a", "unused"]),
            pd.Categorical(values, categories=["b", "a", "unused"], ordered=True),
            values,
        ):
            df = pd.DataFrame({"v": column})
            assert plotter._table_to_arrow(df).equals(plotter._table_to_arrow(df, memoize=False))

    def test_arrow_cache_respects_object_types(self):
        from graphistry.exceptions import ArrowConversionError

        plotter = graphistry.bind()
        strings = pd.DataFrame({"v": ["1", "x"]}, dtype=object)
        mixed = pd.DataFrame({"v": [1, "x"]}, dtype=object)
        plotter._table_to_arrow(strings, validate_mode="strict")
        with pytest.raises(ArrowConversionError):
            plotter._table_to_arrow(mixed, validate_mode="strict")

    def test_arrow_cache_respects_all_column_names(self):
        plotter = graphistry.bind()
        df = pd.DataFrame(np.zeros((2, 101)), columns=[f"c{i}" for i in range(101)])
        renamed = df.rename(columns={"c50": "renamed"})
        with pd.option_context("display.max_seq_items", 100):
            plotter._table_to_arrow(df)
            assert plotter._table_to_arrow(renamed).column_names == list(renamed.columns)

    def test_arrow_cache_respects_empty_frame_schema(self):
        plotter = graphistry.bind()
        for dtype in ("int64", "float64"):
            df = pd.DataFrame({"v": pd.Series([], dtype=dtype)})
            assert plotter._table_to_arrow(df).equals(plotter._table_to_arrow(df, memoize=False))

    def test_arrow_cache_respects_precision_and_time_units(self):
        plotter = graphistry.bind()
        for integer, unit in (("int64", "ms"), ("uint64", "ms"), ("uint64", "ns")):
            df = pd.DataFrame({
                "v": np.array([2**53 + 1, 0], dtype=integer),
                "ts": np.array([0, 1], dtype=f"datetime64[{unit}]"),
                "n": [np.nan, 1.0],
            })
            assert plotter._table_to_arrow(df).equals(plotter._table_to_arrow(df, memoize=False))

    def test_arrow_cache_ignores_discarded_index(self):
        plotter = graphistry.bind()
        df = pd.DataFrame({"v": [1, 2]})
        cached = plotter._table_to_arrow(df)
        assert plotter._table_to_arrow(df.set_axis(["a", "b"])) is cached
        empty = df.drop(columns="v")
        assert plotter._table_to_arrow(empty).equals(plotter._table_to_arrow(empty, memoize=False))

    def test_api3_pdf_to_arrow_memoization_forgets(self):
        plotter = graphistry.bind()
        df = pd.DataFrame({"x": [0]})
        arr1 = plotter._table_to_arrow(df)
        for i in range(1, 110):
            plotter._table_to_arrow(pd.DataFrame({"x": [i]}))

        assert not (arr1 is plotter._table_to_arrow(df))

    # ==========================================================================
    # Auto-coerce mixed-type columns tests (Issue #867)
    # ==========================================================================

    def test_table_to_arrow_mixed_types_coerced(self):
        """Mixed-type columns (bytes/float/str) are auto-coerced to string with warning."""
        plotter = graphistry.bind()
        df = pd.DataFrame({'x': [1, 2, 3], 'amount': [b'bytes', 1.5, 'str']})
        with pytest.warns(RuntimeWarning, match='Coerced mixed-type columns'):
            arr = plotter._table_to_arrow(df, memoize=False)
        assert isinstance(arr, pa.Table)
        assert pa.types.is_string(arr.schema.field('amount').type) or pa.types.is_large_string(arr.schema.field('amount').type)

    def test_table_to_arrow_clean_data_no_warning(self):
        """Clean data does not emit warnings."""
        import warnings
        plotter = graphistry.bind()
        df = pd.DataFrame({'src': [1, 2, 3], 'dst': [2, 3, 1], 'weight': [1.0, 2.0, 3.0]})
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            arr = plotter._table_to_arrow(df)
        assert isinstance(arr, pa.Table)

    def test_to_arrow_public_method(self):
        """Public to_arrow() method works for debugging."""
        df = pd.DataFrame({'src': [1, 2, 3], 'dst': [2, 3, 1]})
        g = graphistry.edges(df, 'src', 'dst')
        assert isinstance(g.to_arrow(df), pa.Table)
        assert isinstance(g.to_arrow(), pa.Table)

    # ==========================================================================
    # Validate mode tests (Issue #867)
    # ==========================================================================

    def test_validate_strict_raises_on_mixed(self):
        """strict mode raises ArrowConversionError on mixed types."""
        from graphistry.exceptions import ArrowConversionError
        plotter = graphistry.bind()
        df = pd.DataFrame({'x': [1, 2, 3], 'mixed': [b'bytes', 1.5, 'str']})
        with pytest.raises(ArrowConversionError, match='Arrow conversion failed'):
            plotter._table_to_arrow(df, memoize=False, validate_mode='strict')

    def test_validate_strict_fast_raises_on_mixed(self):
        """strict-fast mode raises ArrowConversionError on mixed types."""
        from graphistry.exceptions import ArrowConversionError
        plotter = graphistry.bind()
        df = pd.DataFrame({'x': [1, 2, 3], 'mixed': [b'bytes', 1.5, 'str']})
        with pytest.raises(ArrowConversionError, match='Arrow conversion failed'):
            plotter._table_to_arrow(df, memoize=False, validate_mode='strict-fast')

    def test_validate_autofix_coerces_with_warning(self):
        """autofix mode coerces mixed types with warning."""
        plotter = graphistry.bind()
        df = pd.DataFrame({'x': [1, 2, 3], 'mixed': [b'bytes', 1.5, 'str']})
        with pytest.warns(RuntimeWarning, match='Coerced mixed-type columns'):
            arr = plotter._table_to_arrow(df, memoize=False, validate_mode='autofix')
        assert isinstance(arr, pa.Table)

    def test_validate_autofix_preserves_nulls_when_coercing(self):
        """pandas nullable string autofix keeps missing values as Arrow nulls."""
        plotter = graphistry.bind()
        df = pd.DataFrame({'x': [1, 2, 3], 'mixed': [b'bytes', None, 1.5]})
        with pytest.warns(RuntimeWarning, match='Coerced mixed-type columns'):
            arr = plotter._table_to_arrow(df, memoize=False, validate_mode='autofix')

        values = arr.column('mixed').to_pylist()
        assert values[1] is None
        assert isinstance(values[0], str)
        assert isinstance(values[2], str)

    def test_validate_autofix_only_coerces_bad_object_columns(self):
        """autofix probes object columns and leaves Arrow-compatible object columns alone."""
        plotter = graphistry.bind()
        df = pd.DataFrame({
            'ok_object': pd.Series(['a', 'b', None], dtype=object),
            'mixed_scalar': pd.Series([b'bytes', 1.5, None], dtype=object),
            'mixed_nested': pd.Series([{'x': 1}, ['y'], None], dtype=object),
        })

        fixed = plotter._coerce_mixed_type_columns(df, is_cudf=False, emit_warning=False)

        assert fixed['ok_object'].dtype == object
        if hasattr(pd, "StringDtype"):
            assert isinstance(fixed['mixed_scalar'].dtype, pd.StringDtype)
            assert isinstance(fixed['mixed_nested'].dtype, pd.StringDtype)
            assert pd.isna(fixed['mixed_scalar'].iloc[2])
        else:
            assert fixed['mixed_scalar'].dtype == object

    def test_table_to_arrow_mixed_categorical_coerced(self):
        plotter = graphistry.bind()
        df = pd.DataFrame({'mixed': pd.Categorical([1, 'x', None]), 'ok': pd.Categorical(['a', 'b', 'a'])})
        with pytest.warns(RuntimeWarning, match='Coerced mixed-type columns'):
            arr = plotter._table_to_arrow(df, memoize=False)
        assert arr.column('mixed').to_pylist() == ['1', 'x', None]
        assert pa.types.is_dictionary(arr.schema.field('ok').type)

    def test_validate_strict_names_mixed_categorical(self):
        from graphistry.exceptions import ArrowConversionError
        plotter = graphistry.bind()
        df = pd.DataFrame({'mixed': pd.Categorical([1, 'x'])})
        with pytest.raises(ArrowConversionError, match='mixed'):
            plotter._table_to_arrow(df, memoize=False, validate_mode='strict')

    def test_validate_autofix_cudf_dtype_keeps_existing_string_path(self):
        plotter = graphistry.bind()

        assert plotter._mixed_type_string_dtype(is_cudf=True) is str

    def test_validate_autofix_pandas_nullable_string_fallback(self):
        """Older pandas-compatible fallback uses str if nullable string coercion fails."""
        plotter = graphistry.bind()
        df = pd.DataFrame({'mixed': [b'bytes', 1.5, None]})
        original_astype = pd.DataFrame.astype
        calls = []

        def astype_with_nullable_failure(self, dtype, *args, **kwargs):
            calls.append(dtype)
            if len(calls) == 1:
                raise TypeError("nullable string unavailable")
            return original_astype(self, dtype, *args, **kwargs)

        with patch.object(pd.DataFrame, "astype", astype_with_nullable_failure):
            fixed = plotter._coerce_mixed_type_columns(df, is_cudf=False, emit_warning=False)

        assert calls[0] == {'mixed': 'string'}
        assert calls[1] == {'mixed': str}
        values = fixed['mixed'].tolist()
        assert values[:2] == ['bytes', '1.5']
        assert values[2] == 'None' or pd.isna(values[2])

    def test_validate_strict_allows_clean_data(self):
        """strict mode allows clean data through."""
        plotter = graphistry.bind()
        df = pd.DataFrame({'x': [1, 2, 3], 'weight': [1.1, 2.2, 3.3]})
        arr = plotter._table_to_arrow(df, memoize=False, validate_mode='strict')
        assert isinstance(arr, pa.Table)

    # ==========================================================================
    # plot() entrypoint validation tests (Issue #867)
    # ==========================================================================

    def test_plot_strict_mixed_raises(self):
        """plot(validate='strict') raises on mixed types."""
        from graphistry.exceptions import ArrowConversionError
        # Use unique data to avoid memoization from other tests
        g = graphistry.edges(pd.DataFrame({
            'src': [10, 20, 30], 'dst': [20, 30, 10], 'mixed': [b'strict1', 1.1, 'test']
        }), 'src', 'dst')
        with pytest.raises(ArrowConversionError):
            g.plot(skip_upload=True, validate='strict')

    def test_plot_validate_true_raises(self):
        """plot(validate=True) maps to strict and raises."""
        from graphistry.exceptions import ArrowConversionError
        # Use unique data to avoid memoization from other tests
        g = graphistry.edges(pd.DataFrame({
            'src': [11, 21, 31], 'dst': [21, 31, 11], 'mixed': [b'strict2', 2.2, 'test']
        }), 'src', 'dst')
        with pytest.raises(ArrowConversionError):
            g.plot(skip_upload=True, validate=True)

    def test_plot_autofix_warn_true_warns(self):
        """plot(validate='autofix', warn=True) coerces WITH warning."""
        # Use unique data to avoid memoization from other tests
        g = graphistry.edges(pd.DataFrame({
            'src': [12, 22, 32], 'dst': [22, 32, 12], 'mixed': [b'warn1', 3.3, 'test']
        }), 'src', 'dst')
        with pytest.warns(RuntimeWarning, match='Coerced mixed-type columns'):
            result = g.plot(skip_upload=True, validate='autofix', warn=True)
        assert result is not None

    def test_plot_autofix_warn_false_silent(self):
        """plot(validate='autofix', warn=False) coerces WITHOUT warning."""
        import warnings
        # Use unique data to avoid memoization from other tests
        g = graphistry.edges(pd.DataFrame({
            'src': [13, 23, 33], 'dst': [23, 33, 13], 'mixed': [b'silent1', 4.4, 'test']
        }), 'src', 'dst')
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = g.plot(skip_upload=True, validate='autofix', warn=False)
            coerce_warnings = [x for x in w if 'Coerced' in str(x.message)]
            assert len(coerce_warnings) == 0, f"Expected no warnings with warn=False, got: {coerce_warnings}"
        assert result is not None

    def test_plot_validate_false_silent(self):
        """plot(validate=False) maps to autofix+warn=False, coerces silently."""
        import warnings
        # Use unique data to avoid memoization from other tests
        g = graphistry.edges(pd.DataFrame({
            'src': [14, 24, 34], 'dst': [24, 34, 14], 'mixed': [b'silent2', 5.5, 'test']
        }), 'src', 'dst')
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = g.plot(skip_upload=True, validate=False)
            coerce_warnings = [x for x in w if 'Coerced' in str(x.message)]
            assert len(coerce_warnings) == 0, f"Expected no warnings with validate=False, got: {coerce_warnings}"
        assert result is not None

    # ==========================================================================
    # Encoding validation tests (Issue #867)
    # ==========================================================================

    def test_encoding_validation_strict_raises(self):
        """Strict encoding validation raises on invalid attribute."""
        from graphistry.arrow_uploader import ArrowUploader
        uploader = ArrowUploader.__new__(ArrowUploader)
        uploader.nodes = pa.table({'n': [1, 2], 'col': ['a', 'b']})
        uploader.edges = pa.table({'s': [1, 2], 'd': [2, 1]})
        invalid_json = {
            "node_encodings": {"bindings": {"node": "n"}, "complex": {"default": {
                "pointColorEncoding": {"graphType": "point", "encodingType": "color",
                    "attribute": "nonexistent", "variation": "categorical",
                    "mapping": {"categorical": {"fixed": {"a": "red"}, "other": "blue"}}}}}},
            "edge_encodings": {"bindings": {"source": "s", "destination": "d"}}
        }
        with pytest.raises(ValueError):
            uploader.create_dataset(invalid_json, validate='strict', warn=True)

    def test_encoding_validation_warn_mode(self):
        """Non-strict encoding validation warns instead of raising."""
        from graphistry.arrow_uploader import ArrowUploader
        import warnings
        uploader = ArrowUploader.__new__(ArrowUploader)
        uploader.nodes = pa.table({'n': [1, 2], 'col': ['a', 'b']})
        uploader.edges = pa.table({'s': [1, 2], 'd': [2, 1]})
        invalid_json = {
            "node_encodings": {"bindings": {"node": "n"}, "complex": {"default": {
                "pointColorEncoding": {"graphType": "point", "encodingType": "color",
                    "attribute": "nonexistent", "variation": "categorical",
                    "mapping": {"categorical": {"fixed": {"a": "red"}, "other": "blue"}}}}}},
            "edge_encodings": {"bindings": {"source": "s", "destination": "d"}}
        }
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                uploader.create_dataset(invalid_json, validate='autofix', warn=True)
            except Exception:
                pass
            encoding_warnings = [x for x in w if 'Encoding validation warning' in str(x.message)]
            assert len(encoding_warnings) > 0, f"Expected encoding warning, got: {[str(x.message) for x in w]}"

    def test_encoding_validation_silent_mode(self):
        """Encoding validation with warn=False is silent."""
        from graphistry.arrow_uploader import ArrowUploader
        import warnings
        uploader = ArrowUploader.__new__(ArrowUploader)
        uploader.nodes = pa.table({'n': [1, 2], 'col': ['a', 'b']})
        uploader.edges = pa.table({'s': [1, 2], 'd': [2, 1]})
        invalid_json = {
            "node_encodings": {"bindings": {"node": "n"}, "complex": {"default": {
                "pointColorEncoding": {"graphType": "point", "encodingType": "color",
                    "attribute": "nonexistent", "variation": "categorical",
                    "mapping": {"categorical": {"fixed": {"a": "red"}, "other": "blue"}}}}}},
            "edge_encodings": {"bindings": {"source": "s", "destination": "d"}}
        }
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                uploader.create_dataset(invalid_json, validate='autofix', warn=False)
            except Exception:
                pass
            encoding_warnings = [x for x in w if 'Encoding validation warning' in str(x.message)]
            assert len(encoding_warnings) == 0, f"Expected no warnings with warn=False, got: {encoding_warnings}"

    def test_encoding_validation_rejects_label_complex_encoding(self):
        from graphistry.validate.validate_encodings import validate_encodings

        node_encodings = {
            "bindings": {"node": "n"},
            "complex": {"default": {"pointLabelEncoding": {
                "graphType": "point",
                "encodingType": "label",
                "attribute": "role",
                "variation": "categorical",
                "mapping": {"categorical": {"fixed": {"admin": "Admin"}, "other": "Other"}},
            }}},
        }

        with pytest.raises(ValueError) as exc_info:
            validate_encodings(
                node_encodings,
                {"bindings": {"source": "s", "destination": "d"}},
                node_attributes=["n", "role"],
                edge_attributes=["s", "d"],
            )
        assert "Axis|Color|Icon|Opacity|Size|Weight|Kepler" in str(exc_info.value)

    @pytest.mark.skipif(
        not (CUDF_LANE),
        reason="cudf tests need TEST_CUDF=1",
    )
    def test_api3_cudf_to_arrow_memoization(self):
        maybe_cudf = None
        try:
            import cudf

            maybe_cudf = cudf
        except ImportError:
            1
        if maybe_cudf is None:
            return

        plotter = graphistry.bind()
        df = maybe_cudf.DataFrame({"x": [1]})
        arr1 = plotter._table_to_arrow(df)
        arr2 = plotter._table_to_arrow(df)
        assert isinstance(arr1, pa.Table)
        assert arr1 is arr2

        arr3 = plotter._table_to_arrow(maybe_cudf.DataFrame({"x": [1]}))
        assert arr1 is arr3

    @pytest.mark.skipif(
        not (CUDF_LANE),
        reason="cudf tests need TEST_CUDF=1",
    )
    def test_api3_cudf_to_arrow_memoization_forgets(self):
        maybe_cudf = None
        try:
            import cudf

            maybe_cudf = cudf
        except ImportError:
            1
        if maybe_cudf is None:
            return

        plotter = graphistry.bind()
        df = maybe_cudf.DataFrame({"x": [0]})
        arr1 = plotter._table_to_arrow(df)
        for i in range(1, 110):
            plotter._table_to_arrow(maybe_cudf.DataFrame({"x": [i]}))

        assert not (arr1 is plotter._table_to_arrow(df))

    @pytest.mark.skipif(
        not ("TEST_DASK" in os.environ and os.environ["TEST_DASK"] == "1"),
        reason="dask tests need TEST_DASK=1",
    )
    def test_api3_dask_to_arrow_memoization(self):
        import dask, dask.dataframe
        from dask.distributed import Client

        with Client(processes=True):
            plotter = graphistry.bind()
            df = pd.DataFrame({"x": [1, 2]})
            ddf = dask.dataframe.from_pandas(df, npartitions=2)
            arr1 = plotter._table_to_arrow(ddf)
            arr2 = plotter._table_to_arrow(ddf)
            assert isinstance(arr1, pa.Table)
            assert arr1 is arr2

            arr3 = plotter._table_to_arrow(
                dask.dataframe.from_pandas(pd.DataFrame({"x": [1, 2]}), npartitions=2)
            )
            assert arr1 is arr3

    @pytest.mark.skipif(
        not ("TEST_DASK" in os.environ and os.environ["TEST_DASK"] == "1"),
        reason="dask tests need TEST_DASK=1",
    )
    def test_api3_dask_to_arrow_memoization_forgets(self):
        import dask, dask.dataframe
        from dask.distributed import Client

        with Client(processes=True):
            plotter = graphistry.bind()
            df = pd.DataFrame({"x": [0]})
            ddf = dask.dataframe.from_pandas(df, npartitions=2)
            arr1 = plotter._table_to_arrow(ddf)
            for i in range(1, 110):
                ddf_i = dask.dataframe.from_pandas(
                    pd.DataFrame({"x": [0, i]}), npartitions=2
                )
                plotter._table_to_arrow(ddf_i)
            assert not (arr1 is plotter._table_to_arrow(ddf))

    @pytest.mark.skipif(
        not ("TEST_DASK_CUDF" in os.environ and os.environ["TEST_DASK_CUDF"] == "1"),
        reason="dask_cudf tests need TEST_DASK_CUDF=1",
    )
    def test_api3_dask_cudf_to_arrow_memoization(self):
        import cudf, dask_cudf

        plotter = graphistry.bind()
        gdf = cudf.DataFrame({"x": [1, 2]})
        dgdf = dask_cudf.from_cudf(gdf, npartitions=2)
        arr1 = plotter._table_to_arrow(dgdf)
        arr2 = plotter._table_to_arrow(dgdf)
        assert isinstance(arr1, pa.Table)
        assert arr1 is arr2

        arr3 = plotter._table_to_arrow(
            dask_cudf.from_cudf(cudf.DataFrame({"x": [1, 2]}), npartitions=2)
        )
        assert arr1 is arr3

    @pytest.mark.skipif(
        not ("TEST_DASK_CUDF" in os.environ and os.environ["TEST_DASK_CUDF"] == "1"),
        reason="dask_cudf tests need TEST_DASK_CUDF=1",
    )
    def test_api3_dask_cudf_to_arrow_memoization_forgets(self):
        import cudf, dask_cudf

        plotter = graphistry.bind()
        gdf = cudf.DataFrame({"x": [1, 0]})
        dgdf = dask_cudf.from_cudf(gdf, npartitions=2)
        arr1 = plotter._table_to_arrow(dgdf)
        for i in range(1, 110):
            dgdf_i = dask_cudf.from_cudf(cudf.DataFrame({"x": [0, i]}), npartitions=2)
            plotter._table_to_arrow(dgdf_i)
        assert not (arr1 is plotter._table_to_arrow(dgdf))


class TestPlotterStylesArrow(NoAuthTestCase):
    @classmethod
    def setUpClass(cls):
        graphistry.pygraphistry.PyGraphistry._is_authenticated = True
        graphistry.pygraphistry.PyGraphistry.store_token_creds_in_memory(True)
        graphistry.pygraphistry.PyGraphistry.relogin = lambda: True
        graphistry.register(api=3)

    def test_init(self):
        g = graphistry.bind()
        assert g._style is None

    def test_style_good(self):
        g = graphistry.bind()

        bg = {"color": "red"}
        fg = {"blendMode": 1}
        logo = {"url": "zzz"}
        page = {"title": "zzz"}

        assert g.style()._style == {}

        g.style(fg={"blendMode": "screen"})
        assert g.style()._style == {}

        assert g.style(bg=copy.deepcopy(bg))._style == {"bg": bg}
        assert g.style(bg={"color": "blue"}).style(bg=copy.deepcopy(bg))._style == {
            "bg": bg
        }
        assert g.style(bg={"image": {"url": "http://asdf.com/b.png"}}).style(
            bg=copy.deepcopy(bg)
        )._style == {"bg": bg}
        assert (
            g.style(
                bg=copy.deepcopy(bg),
                fg=copy.deepcopy(fg),
                logo=copy.deepcopy(logo),
                page=copy.deepcopy(page),
            )._style == {"bg": bg, "fg": fg, "logo": logo, "page": page}
        )
        assert g.style(
            bg=copy.deepcopy(bg),
            fg=copy.deepcopy(fg),
            logo=copy.deepcopy(logo),
            page=copy.deepcopy(page),
        ).style(bg={"color": "green"})._style == {
            "bg": {"color": "green"},
            "fg": fg,
            "logo": logo,
            "page": page,
        }

        g2 = graphistry.edges(pd.DataFrame({"s": [0], "d": [0]})).bind(
            source="s", destination="d"
        )
        ds = g2.style(
            bg=copy.deepcopy(bg),
            fg=copy.deepcopy(fg),
            page=copy.deepcopy(page),
            logo=copy.deepcopy(logo),
        ).plot(skip_upload=True)
        assert ds.metadata["bg"] == bg
        assert ds.metadata["fg"] == fg
        assert ds.metadata["logo"] == logo
        assert ds.metadata["page"] == page

    def test_addStyle_good(self):
        g = graphistry.bind()

        bg = {"color": "red"}
        fg = {"blendMode": 1}
        logo = {"url": "zzz"}
        page = {"title": "zzz"}

        assert g.addStyle()._style == {}

        g.addStyle(fg={"blendMode": "screen"})
        assert g.addStyle()._style == {}

        assert g.addStyle(bg=copy.deepcopy(bg))._style == {"bg": bg}
        assert g.addStyle(bg={"color": "blue"}).addStyle(
            bg=copy.deepcopy(bg)
        )._style == {"bg": bg}
        assert g.addStyle(bg={"image": {"url": "http://asdf.com/b.png"}}).addStyle(
            bg=copy.deepcopy(bg)
        )._style == {"bg": {**bg, "image": {"url": "http://asdf.com/b.png"}}}
        assert (
            g.addStyle(
                bg=copy.deepcopy(bg),
                fg=copy.deepcopy(fg),
                logo=copy.deepcopy(logo),
                page=copy.deepcopy(page),
            )._style == {"bg": bg, "fg": fg, "logo": logo, "page": page}
        )
        assert g.addStyle(
            bg=copy.deepcopy(bg),
            fg=copy.deepcopy(fg),
            logo=copy.deepcopy(logo),
            page=copy.deepcopy(page),
        ).addStyle(bg={"color": "green"})._style == {
            "bg": {"color": "green"},
            "fg": fg,
            "logo": logo,
            "page": page,
        }

        g2 = graphistry.edges(pd.DataFrame({"s": [0], "d": [0]})).bind(
            source="s", destination="d"
        )
        ds = g2.addStyle(
            bg=copy.deepcopy(bg),
            fg=copy.deepcopy(fg),
            page=copy.deepcopy(page),
            logo=copy.deepcopy(logo),
        ).plot(skip_upload=True)
        assert ds.metadata["bg"] == bg
        assert ds.metadata["fg"] == fg
        assert ds.metadata["logo"] == logo
        assert ds.metadata["page"] == page


class TestPlotterEncodings(NoAuthTestCase):

    COMPLEX_EMPTY = {
        "node_encodings": {"current": {}, "default": {}},
        "edge_encodings": {"current": {}, "default": {}},
    }

    @classmethod
    def setUpClass(cls):
        graphistry.pygraphistry.PyGraphistry._is_authenticated = True
        graphistry.pygraphistry.PyGraphistry.store_token_creds_in_memory(True)
        graphistry.pygraphistry.PyGraphistry.relogin = lambda: True
        graphistry.register(api=3)

    def test_init_mt(self):
        assert (
            graphistry.bind()._complex_encodings == TestPlotterEncodings.COMPLEX_EMPTY
        )

    def test_point_color(self):
        assert graphistry.bind().encode_point_color("z")._point_color == "z"
        assert graphistry.bind().encode_point_color(
            "z", ["red", "blue"], as_continuous=True
        )._complex_encodings == {
            **TestPlotterEncodings.COMPLEX_EMPTY,
            "node_encodings": {
                "default": {
                    "pointColorEncoding": {
                        "graphType": "point",
                        "encodingType": "color",
                        "attribute": "z",
                        "variation": "continuous",
                        "colors": ["red", "blue"],
                    }
                },
                "current": {},
            },
        }
        assert graphistry.bind().encode_point_color(
            "z", ["red", "blue"], as_categorical=True
        )._complex_encodings == {
            **TestPlotterEncodings.COMPLEX_EMPTY,
            "node_encodings": {
                "default": {
                    "pointColorEncoding": {
                        "graphType": "point",
                        "encodingType": "color",
                        "attribute": "z",
                        "variation": "categorical",
                        "colors": ["red", "blue"],
                    }
                },
                "current": {},
            },
        }
        assert graphistry.bind().encode_point_color(
            "z", categorical_mapping={"truck": "red"}
        )._complex_encodings == {
            **TestPlotterEncodings.COMPLEX_EMPTY,
            "node_encodings": {
                "default": {
                    "pointColorEncoding": {
                        "graphType": "point",
                        "encodingType": "color",
                        "attribute": "z",
                        "variation": "categorical",
                        "mapping": {"categorical": {"fixed": {"truck": "red"}}},
                    }
                },
                "current": {},
            },
        }
        assert graphistry.bind().encode_point_color(
            "z", categorical_mapping={"truck": "red"}, default_mapping="blue"
        )._complex_encodings == {
            **TestPlotterEncodings.COMPLEX_EMPTY,
            "node_encodings": {
                "default": {
                    "pointColorEncoding": {
                        "graphType": "point",
                        "encodingType": "color",
                        "attribute": "z",
                        "variation": "categorical",
                        "mapping": {
                            "categorical": {"fixed": {"truck": "red"}, "other": "blue"}
                        },
                    }
                },
                "current": {},
            },
        }

    def test_point_size(self):
        assert graphistry.bind().encode_point_size("z")._point_size == "z"

    def test_encode_parity_methods(self):
        numeric_cases = [
            ("encode_edge_size", "_edge_size", "edge_encodings", "edgeSizeEncoding", "size", 10, 1),
            ("encode_edge_weight", "_edge_weight", "edge_encodings", "edgeWeightEncoding", "weight", 0.8, 0.1),
            ("encode_point_opacity", "_point_opacity", "node_encodings", "pointOpacityEncoding", "opacity", 0.8, 0.1),
            ("encode_edge_opacity", "_edge_opacity", "edge_encodings", "edgeOpacityEncoding", "opacity", 0.8, 0.1),
        ]
        for method, bound_attr, scope, encoding_key, encoding_type, mapping_value, default_value in numeric_cases:
            assert getattr(graphistry.bind(), method)("z").__dict__[bound_attr] == "z"

            encoded = getattr(graphistry.bind(), method)(
                "z",
                categorical_mapping={"admin": mapping_value},
                default_mapping=default_value,
            )
            assert encoded._complex_encodings[scope]["default"][encoding_key] == {
                "graphType": "point" if scope == "node_encodings" else "edge",
                "encodingType": encoding_type,
                "attribute": "z",
                "variation": "categorical",
                "mapping": {"categorical": {"fixed": {"admin": mapping_value}, "other": default_value}},
            }

        text_cases = [
            ("encode_point_label", "_point_label"),
            ("encode_edge_label", "_edge_label"),
            ("encode_point_title", "_point_title"),
            ("encode_edge_title", "_edge_title"),
        ]
        for method, bound_attr in text_cases:
            encoded = getattr(graphistry.bind(), method)("z")
            assert encoded.__dict__[bound_attr] == "z"
            assert encoded._complex_encodings == {
                "node_encodings": {"default": {}, "current": {}},
                "edge_encodings": {"default": {}, "current": {}},
            }
            with pytest.raises(ValueError) as exc_info:
                getattr(graphistry.bind(), method)(
                    "z",
                    categorical_mapping={"admin": "Admin"},
                    default_mapping="Other",
                )
            assert str(exc_info.value) == (
                f"{method} supports raw column binding only; "
                "categorical_mapping/default_mapping would create label/title complex encodings "
                "that Graphistry upload rejects"
            )

    def test_module_encode_parity_methods(self):
        encoded = graphistry.encode_edge_size("z", categorical_mapping={"admin": 10}, default_mapping=1)
        assert encoded._complex_encodings["edge_encodings"]["default"]["edgeSizeEncoding"]["attribute"] == "z"
        assert graphistry.encode_point_label("z")._point_label == "z"

    def test_point_icon(self):
        assert graphistry.bind().encode_point_icon("z")._point_icon == "z"

        assert graphistry.bind().encode_point_icon(
            "z", categorical_mapping={}, as_text=True, blend_mode="color-dodge"
        )._complex_encodings["node_encodings"] == {
            "current": {},
            "default": {
                "pointIconEncoding": {
                    "graphType": "point",
                    "encodingType": "icon",
                    "attribute": "z",
                    "variation": "categorical",
                    "mapping": {"categorical": {"fixed": {}}},
                    "asText": True,
                    "blendMode": "color-dodge",
                }
            },
        }

        assert graphistry.bind().encode_point_icon(
            "z",
            continuous_binning=[],
            comparator="<=",
            as_text=True,
            blend_mode="color-dodge",
        )._complex_encodings["node_encodings"] == {
            "current": {},
            "default": {
                "pointIconEncoding": {
                    "graphType": "point",
                    "encodingType": "icon",
                    "attribute": "z",
                    "variation": "continuous",
                    "mapping": {"continuous": {"bins": [], "comparator": "<="}},
                    "asText": True,
                    "blendMode": "color-dodge",
                }
            },
        }

    def test_edge_icon(self):
        assert graphistry.bind().encode_edge_icon("z")._edge_icon == "z"

    def test_edge_color(self):
        assert graphistry.bind().encode_edge_color("z")._edge_color == "z"

    def test_apply_encodings_happy_path(self):
        g2 = graphistry.bind().apply_encodings({
            "encodePointColor": ["kind", "categorical", {"primary": "red"}],
            "encodePointIcons": ["kind", {"primary": "server"}],
            "encodePointSize": ["bucket", {"small": 5, "large": 30}, 1],
            "encodeEdgeWeight": ["weight_bucket", {"critical": 5}, 1],
            "encodePointLabel": ["role"],
            "encodeAxis": [{"r": 200, "label": "outer", "external": True}],
        })

        node_default = g2._complex_encodings["node_encodings"]["default"]
        edge_default = g2._complex_encodings["edge_encodings"]["default"]
        assert node_default["pointColorEncoding"]["attribute"] == "kind"
        assert node_default["pointColorEncoding"]["mapping"]["categorical"]["fixed"]["primary"] == "red"
        assert node_default["pointIconEncoding"]["mapping"]["categorical"]["fixed"]["primary"] == "server"
        assert node_default["pointSizeEncoding"]["mapping"]["categorical"]["fixed"]["small"] == 5
        assert node_default["pointSizeEncoding"]["mapping"]["categorical"]["other"] == 1
        assert g2._point_label == "role"
        assert edge_default["edgeWeightEncoding"]["mapping"]["categorical"]["fixed"]["critical"] == 5
        assert node_default["pointAxisEncoding"]["rows"][0]["label"] == "outer"

    def test_apply_encodings_rejects_text_mappings(self):
        with pytest.raises(ValueError) as exc_info:
            graphistry.bind().apply_encodings({
                "encodePointLabel": ["role", {"admin": "Admin"}, "Other"],
            })
        assert str(exc_info.value) == (
            "{'message': 'React text binding payload supports only [column]; "
            "label/title categorical mappings are not supported', "
            "'data': {'key': 'encodePointLabel', 'len': 3}}"
        )

    def test_apply_encodings_autofix_continues(self):
        g2 = graphistry.bind().apply_encodings(
            {
                "encodePointColor": "bad-shape",
                "encodePointSize": ["bucket", {"small": 5}],
            },
            validate="autofix",
            warn=False,
        )
        node_default = g2._complex_encodings["node_encodings"]["default"]
        assert "pointColorEncoding" not in node_default
        assert node_default["pointSizeEncoding"]["attribute"] == "bucket"

    def test_apply_encodings_strict_rejects_unsupported_react_key(self):
        with pytest.raises(ValueError):
            graphistry.bind().apply_encodings({"showInfo": True}, validate="strict")

    def test_apply_encodings_strict_rejects_bad_mapping_payloads(self):
        cases = [
            ([], "React mapping encoding payload must include at least"),
            (["bucket", {"small": 5}, 1, "extra"], "React mapping encoding payload supports at most 3 elements"),
            (["bucket", ["small", 5]], "React mapping payload mapping must be a dict"),
        ]
        for payload, message in cases:
            with pytest.raises(ValueError, match=message):
                graphistry.bind().apply_encodings({"encodeEdgeSize": payload}, validate="strict")

    def test_apply_encodings_strict_rejects_bad_text_payloads(self):
        cases = [
            ([], "React text binding payload must include"),
            (["role", {"admin": "Admin"}], "React text binding payload supports only"),
            (["role", ["admin", "Admin"]], "React text binding payload supports only"),
        ]
        for payload, message in cases:
            with pytest.raises(ValueError, match=message):
                graphistry.bind().apply_encodings({"encodePointLabel": payload}, validate="strict")

    def test_apply_encodings_module_export(self):
        g2 = graphistry.apply_encodings({"encodePointColor": ["kind", {"primary": "red"}]})
        node_default = g2._complex_encodings["node_encodings"]["default"]
        assert node_default["pointColorEncoding"]["mapping"]["categorical"]["fixed"]["primary"] == "red"

    def test_apply_encodings_singular_icon_aliases(self):
        g2 = graphistry.bind().apply_encodings({
            "encodePointIcon": ["kind", {"primary": "server"}],
            "encodeEdgeIcon": ["kind", {"primary": "arrow-right"}],
        })
        node_default = g2._complex_encodings["node_encodings"]["default"]
        edge_default = g2._complex_encodings["edge_encodings"]["default"]
        assert node_default["pointIconEncoding"]["mapping"]["categorical"]["fixed"]["primary"] == "server"
        assert edge_default["edgeIconEncoding"]["mapping"]["categorical"]["fixed"]["primary"] == "arrow-right"

    def test_badge(self):

        assert graphistry.bind().encode_point_badge(
            "z", position="Top"
        )._complex_encodings == {
            **TestPlotterEncodings.COMPLEX_EMPTY,
            "node_encodings": {
                "default": {
                    "pointBadgeTopEncoding": {
                        "graphType": "point",
                        "encodingType": "badgeTop",
                        "attribute": "z",
                        "variation": "categorical",
                    }
                },
                "current": {},
            },
        }

        assert graphistry.bind().encode_edge_badge(
            "z", position="Top"
        )._complex_encodings == {
            **TestPlotterEncodings.COMPLEX_EMPTY,
            "edge_encodings": {
                "default": {
                    "edgeBadgeTopEncoding": {
                        "graphType": "edge",
                        "encodingType": "badgeTop",
                        "attribute": "z",
                        "variation": "categorical",
                    }
                },
                "current": {},
            },
        }

        assert graphistry.bind().encode_point_badge(
            "z",
            position="Top",
            continuous_binning=[[None, "a"]],
            default_mapping="zz",
            comparator="<=",
            color="red",
            bg={"color": "green"},
            fg={"style": {"opacity": 0.5}},
            as_text=True,
            blend_mode="color-dodge",
            style={"opacity": 0.5},
            border={"width": 10, "color": "green", "stroke": "dotted"},
        )._complex_encodings == {
            **TestPlotterEncodings.COMPLEX_EMPTY,
            "node_encodings": {
                "default": {
                    "pointBadgeTopEncoding": {
                        "graphType": "point",
                        "encodingType": "badgeTop",
                        "attribute": "z",
                        "variation": "continuous",
                        "mapping": {
                            "continuous": {
                                "bins": [[None, "a"]],
                                "comparator": "<=",
                                "other": "zz",
                            }
                        },
                        "color": "red",
                        "bg": {"color": "green"},
                        "fg": {"style": {"opacity": 0.5}},
                        "asText": True,
                        "blendMode": "color-dodge",
                        "style": {"opacity": 0.5},
                        "border": {"width": 10, "color": "green", "stroke": "dotted"},
                    }
                },
                "current": {},
            },
        }

        assert graphistry.bind().encode_edge_badge(
            "z",
            position="Right",
            categorical_mapping={"a": "b"},
            for_default=False,
            for_current=True,
        )._complex_encodings == {
            **TestPlotterEncodings.COMPLEX_EMPTY,
            "edge_encodings": {
                "default": {},
                "current": {
                    "edgeBadgeRightEncoding": {
                        "graphType": "edge",
                        "encodingType": "badgeRight",
                        "attribute": "z",
                        "variation": "categorical",
                        "mapping": {"categorical": {"fixed": {"a": "b"}}},
                    }
                },
            },
        }

    def test_set_mode(self):
        assert graphistry.bind().encode_point_color(
            "z", categorical_mapping={"a": "b"}
        )._complex_encodings == {
            **TestPlotterEncodings.COMPLEX_EMPTY,
            "node_encodings": {
                "default": {
                    "pointColorEncoding": {
                        "graphType": "point",
                        "encodingType": "color",
                        "attribute": "z",
                        "variation": "categorical",
                        "mapping": {"categorical": {"fixed": {"a": "b"}}},
                    }
                },
                "current": {},
            },
        }

        assert graphistry.bind().encode_point_color(
            "z", categorical_mapping={"a": "b"}, for_default=False, for_current=False
        )._complex_encodings == {
            **TestPlotterEncodings.COMPLEX_EMPTY,
            "node_encodings": {"default": {}, "current": {}},
        }

        assert graphistry.bind().encode_point_color(
            "z", categorical_mapping={"a": "b"}, for_default=True, for_current=False
        )._complex_encodings == {
            **TestPlotterEncodings.COMPLEX_EMPTY,
            "node_encodings": {
                "default": {
                    "pointColorEncoding": {
                        "graphType": "point",
                        "encodingType": "color",
                        "attribute": "z",
                        "variation": "categorical",
                        "mapping": {"categorical": {"fixed": {"a": "b"}}},
                    }
                },
                "current": {},
            },
        }

        assert graphistry.bind().encode_point_color(
            "z", categorical_mapping={"a": "b"}, for_default=False, for_current=True
        )._complex_encodings == {
            **TestPlotterEncodings.COMPLEX_EMPTY,
            "node_encodings": {
                "default": {},
                "current": {
                    "pointColorEncoding": {
                        "graphType": "point",
                        "encodingType": "color",
                        "attribute": "z",
                        "variation": "categorical",
                        "mapping": {"categorical": {"fixed": {"a": "b"}}},
                    }
                },
            },
        }

        assert graphistry.bind().encode_point_color(
            "z", categorical_mapping={"a": "b"}, for_default=True, for_current=True
        )._complex_encodings == {
            **TestPlotterEncodings.COMPLEX_EMPTY,
            "node_encodings": {
                "default": {
                    "pointColorEncoding": {
                        "graphType": "point",
                        "encodingType": "color",
                        "attribute": "z",
                        "variation": "categorical",
                        "mapping": {"categorical": {"fixed": {"a": "b"}}},
                    }
                },
                "current": {
                    "pointColorEncoding": {
                        "graphType": "point",
                        "encodingType": "color",
                        "attribute": "z",
                        "variation": "categorical",
                        "mapping": {"categorical": {"fixed": {"a": "b"}}},
                    }
                },
            },
        }

    def test_composition(self):
        # chaining + overriding
        out = (
            graphistry.bind()
            .encode_point_size("z", categorical_mapping={"m": 2})
            .encode_point_color("z", categorical_mapping={"a": "b"}, for_current=True)
            .encode_point_color("z", categorical_mapping={"a": "b2"})
            .encode_edge_color("z", categorical_mapping={"x": "y"}, for_current=True)
            ._complex_encodings
        )
        assert out["edge_encodings"]["default"] == {
            "edgeColorEncoding": {
                "graphType": "edge",
                "encodingType": "color",
                "attribute": "z",
                "variation": "categorical",
                "mapping": {"categorical": {"fixed": {"x": "y"}}},
            }
        }
        assert out["edge_encodings"]["current"] == {
            "edgeColorEncoding": {
                "graphType": "edge",
                "encodingType": "color",
                "attribute": "z",
                "variation": "categorical",
                "mapping": {"categorical": {"fixed": {"x": "y"}}},
            }
        }
        assert out["node_encodings"]["default"] == {
            "pointSizeEncoding": {
                "graphType": "point",
                "encodingType": "size",
                "attribute": "z",
                "variation": "categorical",
                "mapping": {"categorical": {"fixed": {"m": 2}}},
            },
            "pointColorEncoding": {
                "graphType": "point",
                "encodingType": "color",
                "attribute": "z",
                "variation": "categorical",
                "mapping": {"categorical": {"fixed": {"a": "b2"}}},
            },
        }
        assert out["node_encodings"]["current"] == {
            "pointColorEncoding": {
                "graphType": "point",
                "encodingType": "color",
                "attribute": "z",
                "variation": "categorical",
                "mapping": {"categorical": {"fixed": {"a": "b"}}},
            }
        }


class TestPlotterMixins(NoAuthTestCase):
    @classmethod
    def setUpClass(cls):
        1

    def test_has_degree(self):
        g = graphistry.bind().edges(
            pd.DataFrame({"s": ["a", "b"], "d": ["b", "a"]}), "s", "d"
        )
        g2 = g.get_degrees()
        assert g2._nodes.to_dict(orient="records") == [
            {"id": "a", "degree_in": 1, "degree_out": 1, "degree": 2},
            {"id": "b", "degree_in": 1, "degree_out": 1, "degree": 2},
        ]


@pytest.mark.filterwarnings("error::FutureWarning")
class TestNodesEdgesExtraArgs:
    """nodes()/edges() with non-callable data must not silently drop extra arguments (#398)"""

    nodes_df = pd.DataFrame({'id': [0, 1, 2], 'c': ['a', 'b', 'c']})
    edges_df = pd.DataFrame({'s': [0, 1], 'd': [1, 2], 'w': [1, 2]})

    @pytest.mark.parametrize('make_nodes', [
        lambda df, *a, **kw: graphistry.nodes(df, *a, **kw),
        lambda df, *a, **kw: graphistry.bind().nodes(df, *a, **kw),
    ], ids=['module', 'plotter'])
    def test_nodes_warns_binding_kwarg(self, make_nodes):
        with pytest.warns(FutureWarning, match=r"nodes\(\) got unexpected keyword argument\(s\) 'point_title'.*\.bind\(point_title=\.\.\.\)"):
            result = make_nodes(self.nodes_df, 'id', point_title='c')
        assert result._nodes is self.nodes_df
        assert result._node == 'id'
        assert result._point_title is None

    @pytest.mark.parametrize('make_edges', [
        lambda df, *a, **kw: graphistry.edges(df, *a, **kw),
        lambda df, *a, **kw: graphistry.bind().edges(df, *a, **kw),
    ], ids=['module', 'plotter'])
    def test_edges_warns_binding_kwarg(self, make_edges):
        with pytest.warns(FutureWarning, match=r"edges\(\) got unexpected keyword argument\(s\) 'edge_title'.*\.bind\(edge_title=\.\.\.\)"):
            result = make_edges(self.edges_df, 's', 'd', edge_title='w')
        assert result._edges is self.edges_df
        assert (result._source, result._destination) == ('s', 'd')
        assert result._edge_title is None

    @pytest.mark.parametrize('module', [True, False], ids=['module', 'plotter'])
    def test_warns_unknown_kwarg_without_bind_hint(self, module):
        g = graphistry if module else graphistry.bind()
        with pytest.warns(FutureWarning, match=r"'src_renamed', 'dst_renamed'") as exc:
            g.edges(self.edges_df, 's', 'd', src_renamed='id', dst_renamed='id')
        assert 'bind(' not in str(exc[0].message)
        with pytest.warns(FutureWarning, match=r"'typo'"):
            g.nodes(self.nodes_df, 'id', typo=1)

    @pytest.mark.parametrize('module', [True, False], ids=['module', 'plotter'])
    def test_warns_extra_positional(self, module):
        g = graphistry if module else graphistry.bind()
        with pytest.warns(FutureWarning, match=r"nodes\(\) got 1 unexpected positional argument\(s\)") as nodes_exc:
            result = g.nodes(self.nodes_df, 'id', 'x')
        assert result._nodes is self.nodes_df and result._node == 'id'
        assert "'x'" not in str(nodes_exc[0].message)
        with pytest.warns(FutureWarning, match=r"edges\(\) got 1 unexpected positional argument\(s\)") as edges_exc:
            result = g.bind().edges(self.edges_df, 's', 'd', 'w', 'x')
        assert result._edges is self.edges_df and result._edge == 'w'
        assert "'x'" not in str(edges_exc[0].message)

    def test_warning_does_not_expose_or_materialize_positional_args(self):
        repr_calls = []

        class SecretRepr:
            def __repr__(self):
                repr_calls.append(self)
                return 'SECRET_REPR_MARKER'

        with pytest.warns(FutureWarning, match=r"nodes\(\) got 1 unexpected positional argument\(s\)") as nodes_exc:
            graphistry.nodes(self.nodes_df, 'id', SecretRepr())
        assert repr_calls == []
        assert 'SECRET_REPR_MARKER' not in str(nodes_exc[0].message)
        with pytest.warns(FutureWarning, match=r"edges\(\) got 1 unexpected positional argument\(s\)") as edges_exc:
            graphistry.edges(self.edges_df, 's', 'd', 'w', SecretRepr())
        assert repr_calls == []
        assert 'SECRET_REPR_MARKER' not in str(edges_exc[0].message)

    def test_valid_calls_unchanged(self):
        g = graphistry.nodes(self.nodes_df, 'id').edges(self.edges_df, 's', 'd', 'w')
        assert g._node == 'id' and g._source == 's' and g._destination == 'd' and g._edge == 'w'
        g2 = graphistry.bind().edges(self.edges_df, source='s', destination='d', edge='w')
        assert (g2._source, g2._destination, g2._edge) == ('s', 'd', 'w')

    def test_callable_still_forwards_args(self):
        def head(g, n):
            return g._nodes.head(n)

        def head_edges(g, n):
            return g._edges.head(n)

        g = graphistry.nodes(self.nodes_df, 'id').edges(self.edges_df, 's', 'd')
        assert len(g.nodes(head, n=2)._nodes) == 2
        assert len(g.nodes(head, None, 1)._nodes) == 1
        assert len(g.edges(head_edges, n=1)._edges) == 1
        assert len(graphistry.nodes(lambda g, n: self.nodes_df.head(n), n=2)._nodes) == 2

    def test_bind_unknown_kwarg_unchanged(self):
        with pytest.raises(TypeError, match='point_titel'):
            graphistry.bind(point_titel='c')


@pytest.mark.filterwarnings("error::FutureWarning")
class TestNodesEdgesExtraArgsCudf:
    """The public extra-argument contract must also hold for real cuDF frames."""

    @pytest.mark.skipif(
        not (CUDF_LANE),
        reason="cudf tests need TEST_CUDF=1",
    )
    def test_valid_and_callable_calls_unchanged(self):
        import cudf

        nodes_gdf = cudf.from_pandas(pd.DataFrame({'id': [0, 1], 'c': ['a', 'b']}))
        edges_gdf = cudf.from_pandas(pd.DataFrame({'s': [0, 1], 'd': [1, 2], 'w': [1, 2]}))

        g = graphistry.nodes(nodes_gdf, 'id').edges(edges_gdf, 's', 'd', 'w')
        assert g._node == 'id' and g._source == 's' and g._destination == 'd' and g._edge == 'w'

        def count_nodes(g, count):
            return g._nodes.head(count)

        def count_edges(g, n):
            return g._edges.head(n)

        assert len(g.nodes(count_nodes, None, 1)._nodes) == 1
        assert len(g.edges(count_edges, n=1)._edges) == 1

    @pytest.mark.skipif(
        not (CUDF_LANE),
        reason="cudf tests need TEST_CUDF=1",
    )
    def test_warns_extra_positional_without_materializing(self):
        import cudf

        class SecretRepr:
            def __repr__(self):
                return 'SECRET_REPR_MARKER'

        nodes_gdf = cudf.from_pandas(pd.DataFrame({'id': [0]}))
        edges_gdf = cudf.from_pandas(pd.DataFrame({'s': [0], 'd': [0], 'w': [0]}))
        marker = SecretRepr()

        with pytest.warns(FutureWarning, match=r"nodes\(\) got 1 unexpected positional argument\(s\)") as nodes_exc:
            result = graphistry.nodes(nodes_gdf, 'id', marker)
        assert result._nodes is nodes_gdf and result._node == 'id'
        assert 'SECRET_REPR_MARKER' not in str(nodes_exc[0].message)
        with pytest.warns(FutureWarning, match=r"edges\(\) got 1 unexpected positional argument\(s\)") as edges_exc:
            result = graphistry.bind().edges(edges_gdf, 's', 'd', 'w', marker)
        assert result._edges is edges_gdf and result._edge == 'w'
        assert 'SECRET_REPR_MARKER' not in str(edges_exc[0].message)
