# -*- coding: utf-8 -*-
from graphistry.tests.gpu_lanes import CUDF_LANE
import os, pandas as pd, pytest, sys, types, unittest
import graphistry

from graphistry.compute import ComputeMixin
from graphistry.plotter import PlotterBase
from graphistry.tests.common import NoAuthTestCase
from graphistry.umap_utils import UMAPMixin
from graphistry.feature_utils import FeatureMixin
from graphistry.layouts import LayoutsMixin


class CG(ComputeMixin):
    def __init__(self, *args, **kwargs):
        super().__init__()
        ComputeMixin.__init__(self, *args, **kwargs)


class CGFull(UMAPMixin, FeatureMixin, LayoutsMixin, ComputeMixin, PlotterBase, object):
    def __init__(self, *args, **kwargs):
        print("CGFull init")
        super(CGFull, self).__init__(*args, **kwargs)
        PlotterBase.__init__(self, *args, **kwargs)
        FeatureMixin.__init__(self, *args, **kwargs)
        UMAPMixin.__init__(self, *args, **kwargs)
        LayoutsMixin.__init__(self, *args, **kwargs)
        ComputeMixin.__init__(self, *args, **kwargs)


class TestComputeMixin(NoAuthTestCase):
    def test_materialize(self):
        cg = CGFull()
        g = cg.edges(
            pd.DataFrame({"s": ["a", "b", "c"], "d": ["b", "a", "d"]}), "s", "d"
        )
        g = g.materialize_nodes()
        assert g._nodes.to_dict(orient="records") == [
            {"id": "a"},
            {"id": "b"},
            {"id": "c"},
            {"id": "d"},
        ]
        assert g._node == "id"

    def test_materialize_reuse(self):
        cg = CGFull()
        g = cg.edges(
            pd.DataFrame({"s": ["a", "b", "c"], "d": ["b", "a", "d"]}), "s", "d"
        )
        g = g.nodes(pd.DataFrame({"id": ["a", "b", "c", "d"], "v": [2, 4, 6, 8]}), "id")
        g = g.materialize_nodes()
        assert g._nodes.to_dict(orient="records") == [
            {"id": "a", "v": 2},
            {"id": "b", "v": 4},
            {"id": "c", "v": 6},
            {"id": "d", "v": 8},
        ]
        assert g._node == "id"


    @pytest.mark.skipif(
        not (CUDF_LANE),
        reason="cudf tests need TEST_CUDF=1",
    )
    def test_materialize_nodes_cudf(self):

        import cudf

        cg = CGFull()
        g = cg.edges(
            cudf.from_pandas(pd.DataFrame({"s": ["a", "b", "c"], "d": ["b", "a", "d"]})),
            "s", "d"
        )
        g = g.materialize_nodes()
        assert g._nodes.to_pandas().to_dict(orient="records") == [
            {"id": "a"},
            {"id": "b"},
            {"id": "c"},
            {"id": "d"},
        ]
        assert g._node == "id"


    def test_materialize_empty_edges(self):
        """Test materialize_nodes() with empty edges DataFrame.

        Empty edge tables still establish the node-table invariant for downstream
        degree, GFQL, and layout code paths.
        """
        cg = CGFull()
        g = cg.edges(pd.DataFrame({"s": [], "d": []}), "s", "d")

        g2 = g.materialize_nodes()

        assert g2._node == "id"
        assert g2._nodes is not None
        assert g2._nodes.to_dict(orient="records") == []

    def test_get_degrees_empty_edges_materializes_empty_nodes(self):
        cg = CGFull()
        g = cg.edges(pd.DataFrame({"s": [], "d": []}), "s", "d")

        g2 = g.get_degrees()

        assert g2._node == "id"
        assert g2._nodes.to_dict(orient="records") == []
        assert list(g2._nodes.columns) == ["id", "degree_in", "degree_out", "degree"]

    def test_get_degrees_empty_edges_is_idempotent(self):
        cg = CGFull()
        g = cg.edges(pd.DataFrame({"s": [], "d": []}), "s", "d")

        g2 = g.get_degrees().get_degrees()

        assert g2._node == "id"
        assert g2._nodes.to_dict(orient="records") == []
        assert list(g2._nodes.columns) == ["id", "degree_in", "degree_out", "degree"]

    def test_materialize_reuse_preserves_bound_empty_nodes(self):
        cg = CGFull()
        g = (
            cg.edges(pd.DataFrame({"s": ["a"], "d": ["b"]}), "s", "d")
            .nodes(pd.DataFrame({"id": [], "kept": []}), "id")
        )

        g2 = g.materialize_nodes()

        assert g2._node == "id"
        assert list(g2._nodes.columns) == ["id", "kept"]
        assert g2._nodes.to_dict(orient="records") == []

    def test_degrees_in(self):
        cg = CGFull()
        g = cg.edges(
            pd.DataFrame({"s": ["a", "b", "c"], "d": ["b", "a", "d"]}), "s", "d"
        )
        g2 = g.get_indegrees()
        assert g2._nodes.to_dict(orient="records") == [
            {"id": "a", "degree_in": 1},
            {"id": "b", "degree_in": 1},
            {"id": "c", "degree_in": 0},
            {"id": "d", "degree_in": 1},
        ]
        assert g2._node == "id"

    def test_degrees_out(self):
        cg = CGFull()
        g = cg.edges(
            pd.DataFrame({"s": ["a", "b", "c"], "d": ["b", "a", "d"]}), "s", "d"
        )
        g2 = g.get_outdegrees()
        assert g2._nodes.to_dict(orient="records") == [
            {"id": "a", "degree_out": 1},
            {"id": "b", "degree_out": 1},
            {"id": "c", "degree_out": 1},
            {"id": "d", "degree_out": 0},
        ]
        assert g2._node == "id"

    def test_degrees(self):
        cg = CGFull()
        g = cg.edges(
            pd.DataFrame({"s": ["a", "b", "c"], "d": ["b", "a", "d"]}), "s", "d"
        )
        g2 = g.get_degrees()
        assert g2._nodes.to_dict(orient="records") == [
            {"id": "a", "degree_in": 1, "degree_out": 1, "degree": 2},
            {"id": "b", "degree_in": 1, "degree_out": 1, "degree": 2},
            {"id": "c", "degree_in": 0, "degree_out": 1, "degree": 1},
            {"id": "d", "degree_in": 1, "degree_out": 0, "degree": 1},
        ]
        assert g2._node == "id"

    def test_degrees_with_null_endpoint(self):
        cg = CGFull()
        g = cg.edges(
            pd.DataFrame({
                "s": ["a", "b", None, "c"],
                "d": ["b", "a", "b",  None],
            }),
            "s", "d",
        )
        in_by_id = {r["id"]: r["degree_in"] for r in g.get_indegrees()._nodes.to_dict(orient="records") if pd.notna(r["id"])}
        assert in_by_id == {"a": 1, "b": 2, "c": 0}

        out_by_id = {r["id"]: r["degree_out"] for r in g.get_outdegrees()._nodes.to_dict(orient="records") if pd.notna(r["id"])}
        assert out_by_id == {"a": 1, "b": 1, "c": 1}

    def test_get_indegrees_empty_edges_fresh_col(self):
        cg = CGFull()
        g = (
            cg.edges(pd.DataFrame({"s": [], "d": []}), "s", "d")
              .nodes(pd.DataFrame({"id": ["a", "b"]}), "id")
        )
        g2 = g.get_indegrees()
        assert g2._nodes.to_dict(orient="records") == [
            {"id": "a", "degree_in": 0},
            {"id": "b", "degree_in": 0},
        ]
        assert g2._nodes["degree_in"].dtype.name == "int32"

    def test_get_indegrees_empty_edges_preserves_existing_col(self):
        cg = CGFull()
        g = (
            cg.edges(pd.DataFrame({"s": [], "d": []}), "s", "d")
              .nodes(pd.DataFrame({"id": ["a", "b"], "degree_in": [5, 7]}), "id")
        )
        g2 = g.get_indegrees()
        assert g2._nodes.to_dict(orient="records") == [
            {"id": "a", "degree_in": 5},
            {"id": "b", "degree_in": 7},
        ]

    def test_get_outdegrees_empty_edges_fresh_col(self):
        cg = CGFull()
        g = (
            cg.edges(pd.DataFrame({"s": [], "d": []}), "s", "d")
              .nodes(pd.DataFrame({"id": ["a", "b"]}), "id")
        )
        g2 = g.get_outdegrees()
        assert g2._nodes.to_dict(orient="records") == [
            {"id": "a", "degree_out": 0},
            {"id": "b", "degree_out": 0},
        ]
        assert g2._nodes["degree_out"].dtype.name == "int32"

    def test_get_topological_levels_mt(self):
        cg = CGFull()
        g = cg.edges(
            pd.DataFrame({"s": [], "d": []}), "s", "d"
        ).get_topological_levels()
        assert g._edges is None or len(g._edges) == 0

    def test_get_topological_levels_1(self):
        cg = CGFull()
        g = cg.edges(
            pd.DataFrame({"s": ["a"], "d": ["b"]}), "s", "d"
        ).get_topological_levels()
        assert g._nodes.to_dict(orient="records") == [
            {"id": "a", "level": 0},
            {"id": "b", "level": 1},
        ]

    def test_get_topological_levels_1_aliasing(self):
        cg = CGFull()
        g = (
            cg.edges(pd.DataFrame({"s": ["a"], "d": ["b"]}), "s", "d")
            .nodes(pd.DataFrame({"n": ["a", "b"], "degree": ["x", "y"]}), "n")
            .get_topological_levels()
        )
        assert g._nodes.to_dict(orient="records") == [
            {"n": "a", "level": 0, "degree": "x"},
            {"n": "b", "level": 1, "degree": "y"},
        ]

    def test_get_topological_levels_cycle_exn(self):
        cg = CGFull()
        with pytest.raises(ValueError):
            cg.edges(
                pd.DataFrame({"s": ["a", "b"], "d": ["b", "a"]}), "s", "d"
            ).get_topological_levels(allow_cycles=False)

    def test_get_topological_levels_cycle_override(self):
        cg = CGFull()
        g = cg.edges(
            pd.DataFrame({"s": ["a", "b"], "d": ["b", "a"]}), "s", "d"
        ).get_topological_levels(allow_cycles=True)
        assert g._nodes.to_dict(orient="records") == [
            {"id": "a", "level": 0},
            {"id": "b", "level": 1},
        ]

    def test_drop_nodes(self):
        cg = CGFull()
        g = cg.edges(
            pd.DataFrame({"x": ["m", "m", "n", "m"], "y": ["a", "b", "c", "d"]}),
            "x",
            "y",
        )
        g2 = g.drop_nodes(["m"])
        assert g2._edges.to_dict(orient="records") == [{"x": "n", "y": "c"}]

    def test_keep_nodes(self):
        cg = CGFull()
        g = cg.edges(
            pd.DataFrame({"x": ["m", "m", "m", "n", "m"], "y": ["m", "a", "b", "c", "d"]}),
            "x",
            "y",
        )
        assert g.keep_nodes(["z"])._nodes.to_dict(orient="records") == []
        assert (
            g.keep_nodes(["m", "a"])._nodes
            .sort_values(by='id')
            .to_dict(orient="records") == [{"id": "a"}, {"id": "m"}]
        )
        assert (
            g.keep_nodes(["m", "a", "b"])._edges
            .sort_values(by='y')
            .to_dict(orient="records") == [
                {"x": "m", "y": "a"}, {"x": "m", "y": "b"}, {"x": "m", "y": "m"}
            ]
        )
        assert (
            g.keep_nodes(pd.Series(["m", "a", "b", "c"]))._nodes
            .sort_values(by='id')
            .to_dict(orient="records") == [
                {"id": "a"}, {"id": "b"}, {"id": "c"}, {"id": "m"}
            ]
        )

    def test_keep_nodes_collections(self):
        g = CGFull().edges(pd.DataFrame({"s": ["a", "b"], "d": ["b", "c"]}), "s", "d")
        for ids in [{"a", "b"}, frozenset(["a", "b"]), ("a", "b"), pd.Index(["a", "b"])]:
            g2 = g.keep_nodes(ids)
            assert g2._nodes["id"].tolist() == ["a", "b"]
            assert g2._edges.to_dict("records") == [{"s": "a", "d": "b"}]

    def test_keep_nodes_unsupported_type(self):
        g = CGFull().edges(pd.DataFrame({"s": ["a"], "d": ["b"]}), "s", "d")
        with pytest.raises(ValueError, match="Unexpected nodes type"):
            g.keep_nodes("a")

    def test_keep_nodes_dict(self):
        nodes = pd.DataFrame({"id": ["a", "b", "c"], "kept": [True, True, False], "n": [1, 2, 2]})
        edges = pd.DataFrame({"s": ["a", "a", "b"], "d": ["b", "c", "b"]})
        g = CGFull().nodes(nodes, "id").edges(edges, "s", "d")
        for keep, ids, kept_edges in [
            ({"kept": [True]}, ["a", "b"], [("a", "b"), ("b", "b")]),
            ({"kept": [True], "n": [2]}, ["b"], [("b", "b")]),
            ({"id": ["a", "c"], "kept": [True]}, ["a"], []),
        ]:
            g2 = g.keep_nodes(keep)
            assert g2._nodes["id"].tolist() == ids
            assert list(zip(g2._edges["s"], g2._edges["d"])) == kept_edges

    @pytest.mark.skipif(
        not (CUDF_LANE),
        reason="cudf tests need TEST_CUDF=1",
    )
    def test_keep_nodes_cudf(self):
        import cudf
        cg = CGFull()
        g = cg.edges(
            cudf.DataFrame({"x": ["m", "m", "m", "n", "m"], "y": ["m", "a", "b", "c", "d"]}),
            "x",
            "y",
        )
        assert g.keep_nodes(["z"])._nodes.to_pandas().to_dict(orient="records") == []
        assert (
            g.keep_nodes(["m", "a"])._nodes
            .sort_values(by='id')
            .to_pandas().to_dict(orient="records") == [{"id": "a"}, {"id": "m"}]
        )
        assert (
            g.keep_nodes(["m", "a", "b"])._edges
            .sort_values(by='y')
            .to_pandas().to_dict(orient="records") == [
                {"x": "m", "y": "a"}, {"x": "m", "y": "b"}, {"x": "m", "y": "m"}
            ]
        )
        assert (
            g.keep_nodes(cudf.Series(["m", "a", "b", "c"]))._nodes
            .sort_values(by='id')
            .to_pandas().to_dict(orient="records") == [
                {"id": "a"}, {"id": "b"}, {"id": "c"}, {"id": "m"}
            ]
        )
        g2 = g.materialize_nodes()
        g2 = g2.nodes(g2._nodes.assign(kept=g2._nodes["id"].isin(["m", "a"])))
        assert sorted(g2.keep_nodes({"kept": [True]})._nodes["id"].to_pandas()) == ["a", "m"]


if __name__ == "__main__":
    unittest.main()


class _HostPullSeries(pd.Series):
    """Stand-in cuDF Series: copying it to the host fails the test."""
    __module__ = "cudf"

    @property
    def _constructor(self):
        return _HostPullSeries

    @property
    def _constructor_expanddim(self):
        return _HostPullFrame

    def to_numpy(self, *args, **kwargs):
        raise AssertionError("cuDF column copied to the host")

    def to_pandas(self, *args, **kwargs):
        raise AssertionError("cuDF column copied to the host")


class _HostPullFrame(pd.DataFrame):
    __module__ = "cudf"

    @property
    def _constructor(self):
        return _HostPullFrame

    @property
    def _constructor_sliced(self):
        return _HostPullSeries


class _HostPullIds:
    """A cuDF id selection; unlike the stand-in above it is not a pandas Series, as a real one is not."""
    __module__ = "cudf"
    dtype = pd.Series([0]).dtype

    def __init__(self, values):
        self.values_list = values

    def dropna(self):
        return self

    def __iter__(self):
        return iter(self.values_list)

    def __len__(self):
        return len(self.values_list)

    def to_numpy(self, *args, **kwargs):
        raise AssertionError("cuDF column copied to the host")


@pytest.mark.parametrize("selection", ["list", "series", "dict"])
def test_keep_nodes_never_copies_cudf_columns_to_the_host(selection, monkeypatch):
    cudf = types.ModuleType("cudf")
    cudf.DataFrame, cudf.Series = _HostPullFrame, _HostPullSeries
    cudf.Index = _HostPullIds
    monkeypatch.setitem(sys.modules, "cudf", cudf)
    nodes = _HostPullFrame({"id": [1, 2, 3, 4], "kind": ["x", "y", "x", "x"]})
    edges = _HostPullFrame({"s": [1, 2, 3, 1], "d": [2, 3, 4, 3]})
    wanted = {
        "list": [1, 3, 4],
        "series": _HostPullIds([1, 3, 4]),
        "dict": {"id": _HostPullSeries([1, 2, 3, 4]), "kind": ["x"]},
    }[selection]

    out = graphistry.nodes(nodes, "id").edges(edges, "s", "d").keep_nodes(wanted)

    assert list(out._nodes["id"]) == [1, 3, 4]
    assert list(zip(out._edges["s"], out._edges["d"])) == [(3, 4), (1, 3)]


def test_keep_nodes_rejects_an_empty_column_mapping():
    edges = pd.DataFrame({"s": [1], "d": [2]})
    with pytest.raises(ValueError, match="at least one column"):
        graphistry.edges(edges, "s", "d").keep_nodes({})


class _DeviceOnlyIds:
    """A cuDF id selection as a host graph meets it: it converts, and like cuDF it cannot be iterated."""
    __module__ = "cudf"

    def __init__(self, values):
        self.values_list = values

    def __iter__(self):
        raise TypeError("cuDF objects are not iterable")

    def to_numpy(self):
        return pd.Series(self.values_list).to_numpy()


def test_keep_nodes_converts_a_cudf_selection_for_a_pandas_graph(monkeypatch):
    cudf = types.ModuleType("cudf")
    cudf.DataFrame, cudf.Series, cudf.Index = _HostPullFrame, _HostPullSeries, _DeviceOnlyIds
    monkeypatch.setitem(sys.modules, "cudf", cudf)
    edges = pd.DataFrame({"s": [1, 2, 3, 1], "d": [2, 3, 4, 3]})

    out = graphistry.edges(edges, "s", "d").keep_nodes(_DeviceOnlyIds([1, 3, 4]))

    assert list(zip(out._edges["s"], out._edges["d"])) == [(3, 4), (1, 3)]


def test_keep_nodes_does_not_match_a_numeric_null_on_cudf(monkeypatch):
    cudf = types.ModuleType("cudf")
    cudf.DataFrame, cudf.Series, cudf.Index = _HostPullFrame, _HostPullSeries, _HostPullIds
    monkeypatch.setitem(sys.modules, "cudf", cudf)
    nodes = _HostPullFrame({"id": [1.0, 2.0, None]})
    edges = _HostPullFrame({"s": [1.0, 1.0, None], "d": [2.0, None, 2.0]})

    out = graphistry.nodes(nodes, "id").edges(edges, "s", "d").keep_nodes({"id": _HostPullSeries([1.0, 2.0, None])})

    assert list(out._nodes["id"]) == [1.0, 2.0]
    assert list(zip(out._edges["s"], out._edges["d"])) == [(1.0, 2.0)]


@pytest.mark.skipif(not (CUDF_LANE), reason="cudf tests need TEST_CUDF=1")
@pytest.mark.parametrize("dtype", ["Int64", "float64", "boolean", "str"])
@pytest.mark.parametrize("form", ["series", "index", "dict"])
def test_keep_nodes_null_matching_on_cudf(dtype, form):
    import cudf

    values = [True, False, None] if dtype == "boolean" else [1, 2, None]
    if dtype == "str":
        values = ["a", "b", None]
    nodes = cudf.from_pandas(pd.DataFrame({"id": pd.Series(values, dtype=dtype)}))
    edges = cudf.from_pandas(pd.DataFrame({"s": pd.Series(values, dtype=dtype), "d": pd.Series(values[::-1], dtype=dtype)}))
    wanted = cudf.from_pandas(pd.Series(values, dtype=dtype))
    selection = {"series": wanted, "index": cudf.Index(wanted), "dict": {"id": wanted}}[form]

    out = graphistry.nodes(nodes, "id").edges(edges, "s", "d").keep_nodes(selection)

    # a string null has always matched a string null; numeric and bool nulls never have
    kept = (3, 3) if dtype == "str" else (2, 1)
    assert (len(out._nodes), len(out._edges)) == kept


@pytest.mark.skipif(not (CUDF_LANE), reason="cudf tests need TEST_CUDF=1")
def test_keep_nodes_takes_a_cudf_selection_on_a_pandas_graph():
    import cudf

    edges = pd.DataFrame({"s": [1, 2, 3, 1], "d": [2, 3, 4, 3]})
    for selection in (cudf.Series([1, 3, 4]), cudf.Index([1, 3, 4]), {"id": cudf.Series([1, 3, 4])}):
        out = graphistry.edges(edges, "s", "d").keep_nodes(selection)
        assert list(zip(out._edges["s"], out._edges["d"])) == [(3, 4), (1, 3)]

