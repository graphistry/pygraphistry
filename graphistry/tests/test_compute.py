# -*- coding: utf-8 -*-
from graphistry.tests.gpu_lanes import CUDF_LANE
import importlib
import numpy as np
import graphistry
import os, pandas as pd, pytest, unittest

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


def test_get_degrees_output_width_boundary():
    from graphistry.compute.ComputeMixin import _degree_output_dtype

    int32_max = 2**31 - 1
    assert _degree_output_dtype(int32_max // 2) == "int32"
    assert _degree_output_dtype(int32_max // 2 + 1) == "int64"


@pytest.mark.parametrize("use_index", [False, True], ids=["groupby", "resident-index"])
def test_get_degrees_total_overflow_widens_before_sum(monkeypatch, use_index):
    compute_mixin = importlib.import_module("graphistry.compute.ComputeMixin")
    indexed_degrees = importlib.import_module("graphistry.compute.gfql.index.degrees")
    graph = graphistry.edges(pd.DataFrame({"s": ["a"], "d": ["a"]}), "s", "d").nodes(pd.DataFrame({"id": ["a"]}), "id")
    if use_index:
        graph = graph.create_index("edge_out_adj", engine="pandas").create_index("edge_in_adj", engine="pandas")

    original_safe_len = compute_mixin._safe_len
    monkeypatch.setattr(
        compute_mixin, "_safe_len",
        lambda df: 2**30 if list(df.columns) == ["s", "d"] else original_safe_len(df))
    if use_index:
        monkeypatch.setattr(
            indexed_degrees, "degrees_from_index",
            lambda *args: (np.asarray([2**30], dtype=np.int64), np.asarray([2**30], dtype=np.int64)))
    else:
        monkeypatch.setattr(
            compute_mixin, "_degree_agg",
            lambda edges, key_col, out_name, node_id: pd.DataFrame({node_id: ["a"], out_name: [2**30]}))

    out = graph.get_degrees()._nodes
    assert [str(out[c].dtype) for c in ("degree_in", "degree_out", "degree")] == ["int64"] * 3
    assert out.loc[0, "degree"] == 2**31


def test_get_degrees_pandas_path_never_outer_merges_the_counts(monkeypatch):
    compute_mixin = importlib.import_module("graphistry.compute.ComputeMixin")
    original_merge, joins = compute_mixin.safe_merge, []

    def merge(left, right, **kwargs):
        joins.append(kwargs.get("how"))
        return original_merge(left, right, **kwargs)

    monkeypatch.setattr(compute_mixin, "safe_merge", merge)
    edges = pd.DataFrame({"s": ["a", "a", "b", "b"], "d": ["b", "b", "c", "b"]})
    nodes = pd.DataFrame({"id": ["c", "isolate", "b", "a"], "w": [1, 2, 3, 4]}, index=[9, 8, 7, 6])
    out = graphistry.edges(edges, "s", "d").nodes(nodes, "id").get_degrees()._nodes

    assert joins == ["left", "left"]
    pd.testing.assert_frame_equal(out, pd.DataFrame({
        "id": ["c", "isolate", "b", "a"], "w": [1, 2, 3, 4],
        "degree_in": np.array([1, 0, 3, 0], dtype="int32"),
        "degree_out": np.array([0, 0, 2, 2], dtype="int32"),
        "degree": np.array([1, 0, 5, 2], dtype="int32"),
    }))
