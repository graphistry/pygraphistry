import importlib.util
import io
import os
import tempfile
import xml.etree.ElementTree as ET
from numbers import Integral, Real
from unittest.mock import patch

import pandas as pd
import pytest

import graphistry
from common import NoAuthTestCase
from graphistry.io.metadata import (
    serialize_edge_bindings,
    serialize_node_bindings,
    serialize_plottable_metadata,
)
from graphistry.plugins.gexf import reader as gexf_reader


DATA_DIR = os.path.join("graphistry", "tests", "data", "gexf")


def _sorted_frame(df: pd.DataFrame, cols, sort_cols):
    return df[cols].sort_values(sort_cols).reset_index(drop=True)


def _build_roundtrip_plotter():
    nodes = pd.DataFrame(
        {
            "node_id": ["a", "b"],
            "label": ["Alpha", "Beta"],
            "viz_color": ["#112233", "#445566"],
            "viz_size": [2.5, 3.5],
            "viz_x": [1.0, 2.0],
            "viz_y": [3.0, 4.0],
            "viz_opacity": [0.2, 0.8],
            "group": ["g1", "g2"],
        }
    )
    edges = pd.DataFrame(
        {
            "source": ["a"],
            "target": ["b"],
            "label": ["connects"],
            "viz_color": ["#AABBCC"],
            "viz_thickness": [1.5],
            "viz_opacity": [0.6],
            "weight": [2.5],
            "relation": ["r1"],
        }
    )
    return (
        graphistry.edges(edges, "source", "target")
        .nodes(nodes, "node_id")
        .bind(
            point_title="label",
            point_color="viz_color",
            point_size="viz_size",
            point_x="viz_x",
            point_y="viz_y",
            point_opacity="viz_opacity",
            edge_title="label",
            edge_color="viz_color",
            edge_size="viz_thickness",
            edge_opacity="viz_opacity",
            edge_weight="weight",
        )
    )


def _assert_roundtrip_payload(g2):
    assert set(g2._nodes["group"]) == {"g1", "g2"}
    assert g2._edges["relation"].iloc[0] == "r1"
    assert g2._nodes["viz_color"].iloc[0] == "#112233"
    assert g2._edges["viz_color"].iloc[0] == "#AABBCC"
    assert g2._edges["viz_thickness"].iloc[0] == pytest.approx(1.5)
    assert g2._edges["weight"].iloc[0] == pytest.approx(2.5)


def _read_gexf_bytes(filename: str) -> bytes:
    with open(os.path.join(DATA_DIR, filename), "rb") as f:
        return f.read()


class TestGEXF(NoAuthTestCase):
    def test_gexf_url_fetch_uses_default_timeout(self):
        payload = _read_gexf_bytes("sample-1.1draft-basic.gexf")

        class _FakeHTTPResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self):
                return payload

        with patch.object(gexf_reader, "urlopen") as mocked_urlopen:
            mocked_urlopen.return_value = _FakeHTTPResponse()
            g = graphistry.gexf("https://example.com/sample.gexf", parse_engine="stdlib")

        mocked_urlopen.assert_called_once_with("https://example.com/sample.gexf", timeout=10.0)
        self.assertEqual(len(g._nodes), 3)

    def test_gexf_11draft_basic(self):
        path = os.path.join(DATA_DIR, "sample-1.1draft-basic.gexf")
        g = graphistry.gexf(path)

        node_bindings = serialize_node_bindings(g)
        edge_bindings = serialize_edge_bindings(g)
        metadata = serialize_plottable_metadata(g)

        self.assertEqual(node_bindings.get("node"), "node_id")
        self.assertEqual(edge_bindings.get("source"), "source")
        self.assertEqual(edge_bindings.get("destination"), "target")
        self.assertEqual(len(g._nodes), 3)
        self.assertEqual(len(g._edges), 2)
        self.assertEqual(node_bindings.get("node_title"), "label")
        self.assertEqual(edge_bindings.get("edge_title"), "label")
        self.assertEqual(metadata.get("metadata", {}).get("description"), "Sample 1.1draft")
        self.assertNotIn("node_color", node_bindings)
        self.assertNotIn("edge_color", edge_bindings)
        self.assertNotIn("node_size", node_bindings)
        self.assertNotIn("edge_size", edge_bindings)
        self.assertNotIn("node_x", node_bindings)
        self.assertNotIn("node_y", node_bindings)
        self.assertIsNone(g._url_params.get("play"))

        node_n2 = g._nodes[g._nodes["node_id"] == "n2"].iloc[0]
        assert node_n2["role"] == "member"

        node_n0 = g._nodes[g._nodes["node_id"] == "n0"].iloc[0]
        assert node_n0["score"] == pytest.approx(1.5)

        edge_e1 = g._edges[g._edges["edge_id"] == "e1"].iloc[0]
        assert edge_e1["weight_attr"] == pytest.approx(0.75)

    def test_gexf_namespace_alias(self):
        path = os.path.join(DATA_DIR, "sample-1.1draft-basic.gexf")
        with open(path, "rb") as f:
            data = f.read()
        data = data.replace(
            b"http://www.gephi.org/gexf/1.1draft",
            b"http://gexf.net/1.1draft",
        )
        g = graphistry.gexf(data)
        self.assertEqual(len(g._nodes), 3)

    def test_gexf_12draft_viz(self):
        path = os.path.join(DATA_DIR, "sample-1.2draft-viz.gexf")
        g = graphistry.gexf(path)

        node_bindings = serialize_node_bindings(g)
        edge_bindings = serialize_edge_bindings(g)

        self.assertEqual(node_bindings.get("node_color"), "viz_color")
        self.assertEqual(node_bindings.get("node_size"), "viz_size")
        self.assertEqual(node_bindings.get("node_x"), "viz_x")
        self.assertEqual(node_bindings.get("node_y"), "viz_y")
        self.assertEqual(node_bindings.get("node_opacity"), "viz_opacity")
        self.assertEqual(edge_bindings.get("edge_color"), "viz_color")
        self.assertEqual(edge_bindings.get("edge_size"), "viz_thickness")
        self.assertEqual(edge_bindings.get("edge_opacity"), "viz_opacity")
        self.assertEqual(edge_bindings.get("edge_weight"), "weight")
        self.assertEqual(g._url_params.get("play"), 0)
        self.assertEqual(node_bindings.get("node_icon"), "viz_shape_icon")

        node_n10 = g._nodes[g._nodes["node_id"] == "n10"].iloc[0]
        assert node_n10["viz_color"] == "#EFAD42"
        assert node_n10["viz_opacity"] == pytest.approx(0.5)
        assert node_n10["viz_x"] == pytest.approx(10.0)
        assert node_n10["viz_y"] == pytest.approx(20.5)
        assert node_n10["viz_size"] == pytest.approx(2.5)
        assert node_n10["viz_shape_icon"] == "circle"

        edge_e10 = g._edges[g._edges["edge_id"] == "e10"].iloc[0]
        assert edge_e10["viz_color"] == "#9DD54E"
        assert edge_e10["viz_opacity"] == pytest.approx(0.8)
        assert edge_e10["viz_thickness"] == pytest.approx(3.5)
        assert edge_e10["weight"] == pytest.approx(2.0)

        node_n11 = g._nodes[g._nodes["node_id"] == "n11"].iloc[0]
        assert node_n11["viz_shape_icon"] == "square"

    def test_gexf_13_viz_hex(self):
        path = os.path.join(DATA_DIR, "sample-1.3-viz.gexf")
        g = graphistry.gexf(path)

        node_u0 = g._nodes[g._nodes["node_id"] == "u0"].iloc[0]
        assert node_u0["viz_color"] == "#FF7700"
        assert node_u0["viz_opacity"] == pytest.approx(0.5)

        edge_e20 = g._edges[g._edges["edge_id"] == "e20"].iloc[0]
        assert edge_e20["viz_color"] == "#112233"
        assert edge_e20["viz_opacity"] == pytest.approx(0.6)

    def test_gexf_in_memory_bytes_and_stream(self):
        payload = _read_gexf_bytes("sample-1.2draft-viz.gexf")
        g_bytes = graphistry.gexf(payload, parse_engine="stdlib")
        g_stream = graphistry.gexf(io.BytesIO(payload), parse_engine="stdlib")

        node_cols = ["node_id", "label", "viz_color", "viz_size", "viz_x", "viz_y", "viz_opacity", "viz_shape_icon"]
        edge_cols = ["source", "target", "label", "viz_color", "viz_thickness", "viz_opacity", "weight"]

        pd.testing.assert_frame_equal(
            _sorted_frame(g_bytes._nodes, node_cols, "node_id"),
            _sorted_frame(g_stream._nodes, node_cols, "node_id"),
        )
        pd.testing.assert_frame_equal(
            _sorted_frame(g_bytes._edges, edge_cols, ["source", "target"]),
            _sorted_frame(g_stream._edges, edge_cols, ["source", "target"]),
        )

    def test_gexf_node_viz_only(self):
        path = os.path.join(DATA_DIR, "sample-1.2draft-node-viz-only.gexf")
        g = graphistry.gexf(path)

        node_bindings = serialize_node_bindings(g)
        edge_bindings = serialize_edge_bindings(g)

        self.assertEqual(node_bindings.get("node_color"), "viz_color")
        self.assertEqual(node_bindings.get("node_size"), "viz_size")
        self.assertEqual(node_bindings.get("node_x"), "viz_x")
        self.assertEqual(node_bindings.get("node_y"), "viz_y")
        self.assertEqual(node_bindings.get("node_opacity"), "viz_opacity")
        self.assertNotIn("edge_color", edge_bindings)
        self.assertNotIn("edge_size", edge_bindings)
        self.assertNotIn("edge_opacity", edge_bindings)
        self.assertEqual(g._url_params.get("play"), 0)

        node_n0 = g._nodes[g._nodes["node_id"] == "n0"].iloc[0]
        assert node_n0["viz_color"] == "#FF0000"
        assert node_n0["viz_opacity"] == pytest.approx(0.7)
        assert node_n0["viz_size"] == pytest.approx(3.0)

    def test_gexf_edge_viz_only(self):
        path = os.path.join(DATA_DIR, "sample-1.2draft-edge-viz-only.gexf")
        g = graphistry.gexf(path)

        node_bindings = serialize_node_bindings(g)
        edge_bindings = serialize_edge_bindings(g)

        self.assertEqual(edge_bindings.get("edge_color"), "viz_color")
        self.assertEqual(edge_bindings.get("edge_size"), "viz_thickness")
        self.assertEqual(edge_bindings.get("edge_opacity"), "viz_opacity")
        self.assertNotIn("node_color", node_bindings)
        self.assertNotIn("node_size", node_bindings)
        self.assertNotIn("node_opacity", node_bindings)
        self.assertIsNone(g._url_params.get("play"))

        edge_e0 = g._edges[g._edges["edge_id"] == "e0"].iloc[0]
        assert edge_e0["viz_color"] == "#0080FF"
        assert edge_e0["viz_opacity"] == pytest.approx(0.6)
        assert edge_e0["viz_thickness"] == pytest.approx(2.5)

    def test_gexf_viz_binding_options(self):
        path = os.path.join(DATA_DIR, "sample-1.2draft-viz.gexf")
        g = graphistry.gexf(path, bind_node_viz=["position"], bind_edge_viz=[])

        node_bindings = serialize_node_bindings(g)
        edge_bindings = serialize_edge_bindings(g)

        self.assertNotIn("node_color", node_bindings)
        self.assertNotIn("node_size", node_bindings)
        self.assertNotIn("node_opacity", node_bindings)
        self.assertNotIn("node_icon", node_bindings)
        self.assertEqual(node_bindings.get("node_x"), "viz_x")
        self.assertEqual(node_bindings.get("node_y"), "viz_y")
        self.assertNotIn("edge_color", edge_bindings)
        self.assertNotIn("edge_size", edge_bindings)
        self.assertNotIn("edge_opacity", edge_bindings)
        self.assertEqual(g._url_params.get("play"), 0)

    def test_gexf_viz_binding_invalid(self):
        path = os.path.join(DATA_DIR, "sample-1.2draft-viz.gexf")
        with pytest.raises(ValueError, match="Unsupported node viz bindings"):
            graphistry.gexf(path, bind_node_viz=["color", "not-a-viz-field"])
        with pytest.raises(ValueError, match="Unsupported edge viz bindings"):
            graphistry.gexf(path, bind_edge_viz=["opacity", "not-a-viz-field"])

    def test_gexf_parse_engine_stdlib(self):
        path = os.path.join(DATA_DIR, "sample-1.1draft-basic.gexf")
        g = graphistry.gexf(path, parse_engine="stdlib")
        node_bindings = serialize_node_bindings(g)
        self.assertEqual(node_bindings.get("node"), "node_id")

    def test_gexf_parse_engine_defused(self):
        if importlib.util.find_spec("defusedxml") is None:
            pytest.skip("defusedxml not installed")
        path = os.path.join(DATA_DIR, "sample-1.1draft-basic.gexf")
        g = graphistry.gexf(path, parse_engine="defused")
        node_bindings = serialize_node_bindings(g)
        self.assertEqual(node_bindings.get("node"), "node_id")

    def test_gexf_parse_engine_invalid(self):
        path = os.path.join(DATA_DIR, "sample-1.1draft-basic.gexf")
        with pytest.raises(ValueError, match="Unsupported parse_engine"):
            graphistry.gexf(path, parse_engine="bogus")

    def test_gexf_type_handling_roundtrip(self):
        path = os.path.join(DATA_DIR, "sample-1.2draft-types.gexf")
        g = graphistry.gexf(path)

        node_n0 = g._nodes[g._nodes["node_id"] == "n0"].iloc[0]
        node_n1 = g._nodes[g._nodes["node_id"] == "n1"].iloc[0]
        edge_e0 = g._edges.iloc[0]

        assert isinstance(node_n0["count"], Integral) and not isinstance(node_n0["count"], bool)
        assert pd.api.types.is_bool_dtype(g._nodes["active"])
        assert isinstance(node_n0["ratio"], Real) and not isinstance(node_n0["ratio"], bool)
        assert node_n0["count"] == 3
        assert bool(node_n0["active"]) is False
        assert node_n0["ratio"] == pytest.approx(1.5)

        assert bool(node_n1["active"]) is True
        assert node_n1["count"] == 7
        assert node_n1["ratio"] == pytest.approx(2.0)

        assert edge_e0["weight_int"] == 4
        assert bool(edge_e0["flagged"]) is True

        xml_str = g.to_gexf(version="1.2draft")
        g2 = graphistry.gexf(xml_str.encode("utf-8"))

        node_cols = ["node_id", "count", "active", "ratio"]
        edge_cols = ["source", "target", "weight_int", "flagged"]
        pd.testing.assert_frame_equal(
            _sorted_frame(g._nodes, node_cols, "node_id"),
            _sorted_frame(g2._nodes, node_cols, "node_id"),
        )
        pd.testing.assert_frame_equal(
            _sorted_frame(g._edges, edge_cols, ["source", "target"]),
            _sorted_frame(g2._edges, edge_cols, ["source", "target"]),
        )

    def test_gexf_viz_roundtrip_from_file(self):
        path = os.path.join(DATA_DIR, "sample-1.2draft-viz.gexf")
        g = graphistry.gexf(path)

        xml_str = g.to_gexf(version="1.2draft")
        g2 = graphistry.gexf(xml_str.encode("utf-8"))

        node_cols = [
            "node_id",
            "label",
            "viz_color",
            "viz_size",
            "viz_x",
            "viz_y",
            "viz_opacity",
            "viz_shape",
        ]
        edge_cols = [
            "source",
            "target",
            "label",
            "viz_color",
            "viz_thickness",
            "viz_opacity",
            "weight",
            "relation",
        ]

        pd.testing.assert_frame_equal(
            _sorted_frame(g._nodes, node_cols, "node_id"),
            _sorted_frame(g2._nodes, node_cols, "node_id"),
        )
        pd.testing.assert_frame_equal(
            _sorted_frame(g._edges, edge_cols, ["source", "target"]),
            _sorted_frame(g2._edges, edge_cols, ["source", "target"]),
        )

    def test_gexf_missing_node_id(self):
        path = os.path.join(DATA_DIR, "invalid-missing-node-id.gexf")
        with pytest.raises(ValueError, match="node missing id"):
            graphistry.gexf(path)

    def test_gexf_missing_edge_node(self):
        path = os.path.join(DATA_DIR, "invalid-edge-missing-node.gexf")
        with pytest.raises(ValueError, match="missing node ids"):
            graphistry.gexf(path)

    def test_gexf_edge_endpoint_attribute_collision(self):
        ns = "http://gexf.net/1.2draft"
        edges, nodes, _meta = gexf_reader.gexf_to_dfs(f"""<gexf xmlns="{ns}" version="1.2draft">
          <graph mode="static">
            <nodes><node id="a"/><node id="b"/></nodes>
            <edges><edge source="a" target="b">
              <attvalues><attvalue for="src" value="kept_src"/><attvalue for="dst" value="kept_dst"/></attvalues>
            </edge></edges>
            <attributes class="edge">
              <attribute id="src" title="source" type="string"/>
              <attribute id="dst" title="target" type="string"/>
            </attributes>
          </graph></gexf>""".encode("utf-8"))

        assert edges.loc[0, ["__gexf_source_1__", "__gexf_target_1__"]].tolist() == ["a", "b"]
        assert edges.loc[0, ["source", "target"]].tolist() == ["kept_src", "kept_dst"]
        assert list(nodes["node_id"]) == ["a", "b"]

    def test_gexf_edge_custom_bindings_do_not_rename_matching_title(self):
        ns = "http://gexf.net/1.2draft"
        payload = f"""<gexf xmlns="{ns}" version="1.2draft">
          <graph mode="static">
            <nodes><node id="a"/><node id="b"/></nodes>
            <edges><edge source="a" target="b">
              <attvalues><attvalue for="src" value="kept_src"/></attvalues>
            </edge></edges>
            <attributes class="edge"><attribute id="src" title="source" type="string"/></attributes>
          </graph></gexf>""".encode("utf-8")

        edges, _nodes, _meta = gexf_reader.gexf_to_dfs(
            payload, source_col="edge_source", destination_col="edge_target"
        )

        assert edges.loc[0, ["edge_source", "edge_target", "source"]].tolist() == ["a", "b", "kept_src"]

    def test_gexf_generated_attribute_titles_remain_unique(self):
        ns = "http://gexf.net/1.2draft"
        payload = f"""<gexf xmlns="{ns}" version="1.2draft">
          <graph mode="static">
            <nodes><node id="a"/><node id="b"/></nodes>
            <edges><edge source="a" target="b">
              <attvalues><attvalue for="src" value="kept"/><attvalue for="1" value="generated"/></attvalues>
            </edge></edges>
            <attributes class="edge">
              <attribute id="src" title="source" type="string"/>
              <attribute id="1" title="__attr_source_2__" type="string"/>
            </attributes>
          </graph></gexf>""".encode("utf-8")

        edges, _nodes, _meta = gexf_reader.gexf_to_dfs(payload)

        assert edges.loc[0, ["__gexf_source_1__", "__gexf_target_1__", "source", "__attr_source_2__"]].tolist() == [
            "a", "b", "kept", "generated"
        ]

    def test_gexf_custom_edge_id_binding_survives_endpoint_collision(self):
        ns = "http://gexf.net/1.2draft"
        payload = f"""<gexf xmlns="{ns}" version="1.2draft">
          <graph mode="static">
            <nodes><node id="a"/><node id="b"/></nodes>
            <edges><edge id="e0" source="a" target="b">
              <attvalues><attvalue for="src" value="kept_src"/></attvalues>
            </edge></edges>
            <attributes class="edge"><attribute id="src" title="source" type="string"/></attributes>
          </graph></gexf>""".encode("utf-8")

        edges, _nodes, meta = gexf_reader.gexf_to_dfs(
            payload, edge_id_col="__gexf_source_1__"
        )

        assert meta["source_col"] == "__gexf_source_2__"
        assert edges.loc[0, ["__gexf_source_2__", "__gexf_target_1__"]].tolist() == ["a", "b"]
        assert edges.loc[0, ["__gexf_source_1__", "source"]].tolist() == ["e0", "kept_src"]

    def test_gexf_exported_custom_endpoint_binding_roundtrip(self):
        edges = pd.DataFrame(
            {"edge_source": ["a"], "edge_target": ["b"], "source": ["left"], "target": ["right"]}
        )
        g = graphistry.edges(edges, "edge_source", "edge_target")
        xml_str = g.to_gexf(version="1.2draft")
        imported = graphistry.gexf(xml_str.encode("utf-8"))

        assert imported._source == "__gexf_source_1__"
        assert imported._destination == "__gexf_target_1__"
        assert list(imported._edges["__gexf_source_1__"]) == ["a"]
        assert list(imported._edges["__gexf_target_1__"]) == ["b"]
        assert list(imported._edges["source"]) == ["left"]
        assert list(imported._edges["target"]) == ["right"]

    def test_gexf_node_id_attribute_collision(self):
        ns = "http://gexf.net/1.2draft"
        payload = f"""<gexf xmlns="{ns}" version="1.2draft">
          <graph mode="static">
            <nodes>
              <node id="a"><attvalues><attvalue for="nid" value="dup_attr"/></attvalues></node>
              <node id="b"><attvalues><attvalue for="nid" value="dup_attr"/></attvalues></node>
            </nodes>
            <edges><edge source="a" target="b"/></edges>
            <attributes class="node">
              <attribute id="nid" title="node_id" type="string"/>
            </attributes>
          </graph></gexf>""".encode("utf-8")

        edges, nodes, meta = gexf_reader.gexf_to_dfs(payload)

        assert meta["node_col"] == "__gexf_node_id_1__"
        assert list(nodes["__gexf_node_id_1__"]) == ["a", "b"]
        assert list(nodes["node_id"]) == ["dup_attr", "dup_attr"]
        assert edges.loc[0, ["source", "target"]].tolist() == ["a", "b"]

    def test_gexf_node_custom_binding_does_not_rename_matching_title(self):
        ns = "http://gexf.net/1.2draft"
        payload = f"""<gexf xmlns="{ns}" version="1.2draft">
          <graph mode="static">
            <nodes>
              <node id="a"><attvalues><attvalue for="nid" value="kept_a"/></attvalues></node>
              <node id="b"><attvalues><attvalue for="nid" value="kept_b"/></attvalues></node>
            </nodes>
            <edges><edge source="a" target="b"/></edges>
            <attributes class="node">
              <attribute id="nid" title="node_id" type="string"/>
            </attributes>
          </graph></gexf>""".encode("utf-8")

        _edges, nodes, meta = gexf_reader.gexf_to_dfs(payload, node_col="custom_node")

        assert "node_col" not in meta
        assert list(nodes["custom_node"]) == ["a", "b"]
        assert list(nodes["node_id"]) == ["kept_a", "kept_b"]

    def test_gexf_edge_id_attribute_collision(self):
        ns = "http://gexf.net/1.2draft"
        payload = f"""<gexf xmlns="{ns}" version="1.2draft">
          <graph mode="static">
            <nodes><node id="a"/><node id="b"/></nodes>
            <edges><edge id="e0" source="a" target="b">
              <attvalues><attvalue for="eid" value="kept_edge_attr"/></attvalues>
            </edge></edges>
            <attributes class="edge">
              <attribute id="eid" title="edge_id" type="string"/>
            </attributes>
          </graph></gexf>""".encode("utf-8")

        edges, _nodes, meta = gexf_reader.gexf_to_dfs(payload)

        assert meta["edge_id_col"] == "__gexf_edge_id_1__"
        assert edges.loc[0, ["__gexf_edge_id_1__", "edge_id"]].tolist() == ["e0", "kept_edge_attr"]

    def test_gexf_exported_custom_node_binding_roundtrip(self):
        nodes = pd.DataFrame({"id": ["a", "b"], "node_id": ["ext_1", "ext_1"]})
        edges = pd.DataFrame({"source": ["a"], "target": ["b"]})
        g = graphistry.edges(edges, "source", "target").nodes(nodes, "id")
        xml_str = g.to_gexf(version="1.2draft")
        imported = graphistry.gexf(xml_str.encode("utf-8"))

        assert imported._node == "__gexf_node_id_1__"
        assert list(imported._nodes["__gexf_node_id_1__"]) == ["a", "b"]
        assert list(imported._nodes["node_id"]) == ["ext_1", "ext_1"]

    def test_gexf_duplicate_node_ids_rejected(self):
        ns = "http://gexf.net/1.2draft"
        payload = f"""<gexf xmlns="{ns}" version="1.2draft">
          <graph mode="static">
            <nodes><node id="a"/><node id="a"/></nodes>
            <edges><edge source="a" target="a"/></edges>
          </graph></gexf>""".encode("utf-8")

        with pytest.raises(ValueError, match="duplicate node ids"):
            gexf_reader.gexf_to_dfs(payload)

    def test_to_gexf_roundtrip(self):
        g = _build_roundtrip_plotter()
        xml_str = g.to_gexf(version="1.2draft")
        _assert_roundtrip_payload(graphistry.gexf(xml_str.encode("utf-8")))

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = os.path.join(tmpdir, "out.gexf")
            g.to_gexf(out_path, version="1.2draft")
            assert os.path.exists(out_path)
            _assert_roundtrip_payload(graphistry.gexf(out_path, parse_engine="stdlib"))

    def test_to_gexf_roundtrip_all_supported_versions(self):
        g = _build_roundtrip_plotter()
        for version in ("1.1draft", "1.2draft", "1.3"):
            with self.subTest(version=version):
                xml_str = g.to_gexf(version=version)
                _assert_roundtrip_payload(graphistry.gexf(xml_str.encode("utf-8"), parse_engine="stdlib"))

    def test_to_gexf_keeps_integer_values_next_to_float_columns(self):
        nodes = pd.DataFrame({"id": [1, 2, 3], "count": [7, 8, 9], "score": [0.5, 1.5, 2.5]})
        edges = pd.DataFrame({"s": [1, 2], "d": [2, 3], "w": [0.1, 0.2], "k": [4, 5]})
        g = graphistry.edges(edges, "s", "d").nodes(nodes, "id")

        root = ET.fromstring(g.to_gexf(version="1.2draft"))
        ns = {"g": "http://www.gexf.net/1.2draft"}
        assert [n.get("id") for n in root.iterfind(".//g:node", ns)] == ["1", "2", "3"]
        assert [(e.get("source"), e.get("target")) for e in root.iterfind(".//g:edge", ns)] == [("1", "2"), ("2", "3")]
        count_values = [
            v.get("value")
            for n in root.iterfind(".//g:node", ns)
            for v in n.iterfind(".//g:attvalue[@for='0']", ns)
        ]
        assert count_values == ["7", "8", "9"]
        k_values = [
            v.get("value")
            for e in root.iterfind(".//g:edge", ns)
            for v in e.iterfind(".//g:attvalue[@for='1']", ns)
        ]
        assert k_values == ["4", "5"]

    def test_to_gexf_keeps_integer_values_next_to_missing_values(self):
        nodes = pd.DataFrame(
            {
                "id": [1, 2, 3],
                "count": [7, 8, 9],
                "score": [0.5, float("nan"), 2.5],
                "rank": pd.array([1, None, 3], dtype="Int64"),
            }
        )
        edges = pd.DataFrame({"s": [1, 2], "d": [2, 3]})
        g = graphistry.edges(edges, "s", "d").nodes(nodes, "id")

        root = ET.fromstring(g.to_gexf(version="1.2draft"))
        ns = {"g": "http://www.gexf.net/1.2draft"}
        assert [n.get("id") for n in root.iterfind(".//g:node", ns)] == ["1", "2", "3"]
        node_values = [
            {v.get("for"): v.get("value") for v in n.iterfind(".//g:attvalue", ns)}
            for n in root.iterfind(".//g:node", ns)
        ]
        assert node_values == [
            {"0": "7", "1": "0.5", "2": "1"},
            {"0": "8"},
            {"0": "9", "1": "2.5", "2": "3"},
        ]


def test_to_gexf_removes_characters_xml_cannot_store():
    nodes = pd.DataFrame({"id": ["a", "b"], "note": ["x\x00\x0by\x1b\ufffe", "kept\t\né 😀"]})
    edges = pd.DataFrame({"s": ["a"], "d": ["b"]})
    g = graphistry.edges(edges, "s", "d").nodes(nodes, "id")

    with pytest.warns(UserWarning, match="removed 4 character"):
        xml = g.to_gexf()

    notes = graphistry.from_gexf(io.BytesIO(xml.encode("utf-8")))._nodes["note"].tolist()
    assert notes == ["xy", "kept\t\né 😀"]


def test_to_gexf_rejects_node_ids_that_collide_after_removal():
    nodes = pd.DataFrame({"id": ["a", "a\x01"]})
    edges = pd.DataFrame({"s": ["a"], "d": ["a\x01"]})

    with pytest.raises(ValueError, match="no longer unique"):
        graphistry.edges(edges, "s", "d").nodes(nodes, "id").to_gexf()


@pytest.mark.parametrize("nodes,edges", [
    ({"id": ["a", "b"]}, {"s": ["b"], "d": ["a\x01"]}),
    ({"id": ["a", "b"], "x": ["1", "1"], "x\x01": ["2", "2"]}, {"s": ["b"], "d": ["a"]}),
])
def test_to_gexf_rejects_endpoints_and_columns_that_collide_after_removal(nodes, edges):
    with pytest.raises(ValueError, match="no longer unique"):
        graphistry.edges(pd.DataFrame(edges), "s", "d").nodes(pd.DataFrame(nodes), "id").to_gexf()


def test_to_gexf_cleans_a_node_id_and_its_edges_alike():
    g = graphistry.edges(pd.DataFrame({"s": ["a\x01"], "d": ["b"]}), "s", "d").nodes(pd.DataFrame({"id": ["a\x01", "b"]}), "id")
    with pytest.warns(UserWarning, match="GEXF export removed"):
        xml = g.to_gexf()
    out = graphistry.from_gexf(io.BytesIO(xml.encode("utf-8")))
    assert out._nodes[out._node].tolist() == ["a", "b"]
    assert out._edges[out._source].tolist() == ["a"]


def _exported_edges(g):
    root = ET.fromstring(g.to_gexf(version="1.2draft"))
    return [(e.attrib["id"], e.attrib["source"], e.attrib["target"]) for e in root.findall(".//{*}edge")]


@pytest.mark.parametrize("index,expected_ids", [
    ([5, 5], ["0", "1"]),
    ([1, "1"], ["0", "1"]),
    ([0, 1], ["0", "1"]),
    ([7, 3], ["7", "3"]),
])
def test_to_gexf_unbound_edge_ids_stay_unique(index, expected_ids):
    nodes = pd.DataFrame({"id": ["a", "b"]})
    edges = pd.DataFrame({"s": ["a", "b"], "d": ["b", "a"], "w": [1, 2]}, index=index)
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")

    assert _exported_edges(g) == [(expected_ids[0], "a", "b"), (expected_ids[1], "b", "a")]
    back = graphistry.gexf(g.to_gexf().encode("utf-8"))
    assert back._edges[[back._source, back._destination, "w", "edge_id"]].values.tolist() == [
        ["a", "b", 1, expected_ids[0]],
        ["b", "a", 2, expected_ids[1]],
    ]


def test_to_gexf_bound_edge_ids_ignore_repeated_index():
    nodes = pd.DataFrame({"id": ["a", "b"]})
    edges = pd.DataFrame({"s": ["a", "b"], "d": ["b", "a"], "eid": ["e10", "e11"]}, index=[5, 5])
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d").bind(edge="eid")
    assert _exported_edges(g) == [("e10", "a", "b"), ("e11", "b", "a")]


@pytest.mark.parametrize("edges_xml", ["", "<edges/>", "<edges></edges>"])
def test_gexf_without_edges_reads_endpoint_columns(edges_xml):
    payload = (
        '<gexf xmlns="http://gexf.net/1.2draft" version="1.2draft"><graph mode="static">'
        '<nodes><node id="a"/><node id="b"/></nodes>' + edges_xml + '</graph></gexf>'
    ).encode("utf-8")
    edges, nodes, _meta = gexf_reader.gexf_to_dfs(payload)
    assert list(edges.columns) == ["source", "target"]
    assert len(edges) == 0
    assert nodes["node_id"].tolist() == ["a", "b"]


def test_gexf_node_only_export_reads_back_and_exports_again():
    nodes = pd.DataFrame({"id": ["a", "b"]})
    g = graphistry.nodes(nodes, "id").edges(pd.DataFrame(columns=["s", "d"]), "s", "d")

    back = graphistry.gexf(g.to_gexf(version="1.2draft").encode("utf-8"))
    assert back._nodes[back._node].tolist() == ["a", "b"]
    assert len(back._edges) == 0
    again = graphistry.gexf(back.to_gexf(version="1.2draft").encode("utf-8"))
    assert again._nodes[again._node].tolist() == ["a", "b"]
    assert len(again._edges) == 0


@pytest.mark.parametrize("node_ids", [[1, "1"], [b"a", "b'a'"], [1, True]])
def test_to_gexf_rejects_node_ids_that_collide_when_serialized(tmp_path, node_ids):
    nodes = pd.DataFrame({"id": node_ids})
    edges = pd.DataFrame({"s": [node_ids[0]], "d": [node_ids[1]]})
    path = tmp_path / "graph.gexf"
    path.write_text("original", encoding="utf-8")

    with pytest.raises(ValueError, match="unique node ids"):
        graphistry.edges(edges, "s", "d").nodes(nodes, "id").to_gexf(str(path))

    assert path.read_text(encoding="utf-8") == "original"


@pytest.mark.parametrize(
    "node_ids, emitted_ids",
    [([b"a", "a"], ["b'a'", "a"]), ([1, "2"], ["1", "2"])],
)
def test_to_gexf_keeps_node_ids_whose_emitted_text_differs(node_ids, emitted_ids):
    nodes = pd.DataFrame({"id": node_ids})
    edges = pd.DataFrame({"s": [node_ids[0]], "d": [node_ids[1]]})

    xml = graphistry.edges(edges, "s", "d").nodes(nodes, "id").to_gexf()
    out = graphistry.from_gexf(io.BytesIO(xml.encode("utf-8")))

    assert out._nodes[out._node].tolist() == emitted_ids
    assert out._edges[out._source].tolist() == [emitted_ids[0]]
    assert out._edges[out._destination].tolist() == [emitted_ids[1]]


def test_gexf_fallback_ids_unique_after_xml_cleanup():
    nodes = pd.DataFrame({"id": ["a", "b"]})
    edges = pd.DataFrame({"s": ["a", "b"], "d": ["b", "a"]}, index=["x", "x\x01"])
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    assert _exported_edges(g) == [("0", "a", "b"), ("1", "b", "a")]


def test_gexf_bound_edge_ids_skip_index_conversion():
    class OpaqueLabel:
        def __str__(self) -> str:
            raise AssertionError("the bound edge id supplies the XML id")

    nodes = pd.DataFrame({"id": ["a", "b"]})
    edges = pd.DataFrame({"s": ["a"], "d": ["b"], "eid": ["e7"]}, index=[OpaqueLabel()])
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d", edge="eid")
    assert _exported_edges(g) == [("e7", "a", "b")]


def _read_gexf_body(body: str):
    xml = (
        '<gexf xmlns="http://gexf.net/1.2draft" version="1.2draft">'
        '<graph mode="static"><nodes><node id="a"/><node id="b"/></nodes>'
        + body + '</graph></gexf>'
    )
    return graphistry.gexf(xml.encode("utf-8"))


def test_gexf_edge_id_binding_roundtrip():
    g = _read_gexf_body(
        '<attributes class="edge"><attribute id="n" title="note" type="string"/></attributes>'
        '<edges>'
        '<edge id="e10" source="a" target="b" label="ab"><attvalues><attvalue for="n" value="first"/></attvalues></edge>'
        '<edge id="e11" source="b" target="a"><attvalues><attvalue for="n" value="second"/></attvalues></edge>'
        '</edges>'
    )

    assert g._edge == "edge_id"
    assert serialize_edge_bindings(g).get("edge") == "edge_id"
    assert _exported_edges(g) == [("e10", "a", "b"), ("e11", "b", "a")]

    back = graphistry.gexf(g.to_gexf(version="1.2draft").encode("utf-8"))
    assert back._edge == "edge_id"
    assert back._edges[[back._edge, back._source, back._destination, "note"]].values.tolist() == [
        ["e10", "a", "b", "first"],
        ["e11", "b", "a", "second"],
    ]
    assert back._edges["label"].iloc[0] == "ab"


def test_gexf_edge_id_collision_binds_structural_column_and_roundtrips():
    g = _read_gexf_body(
        '<attributes class="edge"><attribute id="eid" title="edge_id" type="string"/></attributes>'
        '<edges><edge id="e10" source="a" target="b">'
        '<attvalues><attvalue for="eid" value="attr_val"/></attvalues>'
        '</edge></edges>'
    )

    assert g._edge == "__gexf_edge_id_1__"
    assert g._edges[["__gexf_edge_id_1__", "edge_id", "source", "target"]].values.tolist() == [
        ["e10", "attr_val", "a", "b"]
    ]
    xml = g.to_gexf(version="1.2draft")
    assert _exported_edges(g) == [("e10", "a", "b")]

    back = graphistry.gexf(xml.encode("utf-8"))
    assert back._edge == "__gexf_edge_id_1__"
    assert back._edges[["__gexf_edge_id_1__", "edge_id", "source", "target"]].values.tolist() == [
        ["e10", "attr_val", "a", "b"]
    ]


def test_gexf_partial_edge_ids_not_bound():
    g = _read_gexf_body(
        '<edges>'
        '<edge id="e10" source="a" target="b"/>'
        '<edge source="b" target="a"/>'
        '</edges>'
    )

    assert g._edge is None
    assert g._edges[[g._source, g._destination]].values.tolist() == [["a", "b"], ["b", "a"]]
    assert g._edges["edge_id"].iloc[0] == "e10"
    assert pd.isna(g._edges["edge_id"].iloc[1])


def test_gexf_edge_weight_attribute_collision_preserves_both():
    h = _read_gexf_body(
        '<attributes class="edge"><attribute id="w" title="weight" type="double"/></attributes>'
        '<edges><edge id="e" source="a" target="b" weight="4">'
        '<attvalues><attvalue for="w" value="9"/></attvalues></edge></edges>'
    )
    assert h._edge == "edge_id"
    assert h._edge_weight == "__gexf_weight_1__"
    assert h._edges[[h._edge, h._source, h._destination, h._edge_weight, "weight"]].values.tolist() == [
        ["e", "a", "b", 4.0, 9.0]
    ]

    xml = h.to_gexf(version="1.2draft")
    root = ET.fromstring(xml)
    edge_elem = root.find(".//{*}edge")
    assert edge_elem is not None
    assert (edge_elem.attrib["id"], edge_elem.attrib["source"], edge_elem.attrib["target"], edge_elem.attrib["weight"]) == (
        "e", "a", "b", "4.0"
    )
    weight_attr = root.find(".//{*}attributes[@class='edge']/{*}attribute[@title='weight']")
    assert weight_attr is not None
    attvalue = edge_elem.find(f".//{{*}}attvalue[@for='{weight_attr.attrib['id']}']")
    assert attvalue is not None and float(attvalue.attrib["value"]) == pytest.approx(9.0)

    back = graphistry.gexf(xml.encode("utf-8"))
    assert back._edge_weight == "__gexf_weight_1__"
    assert back._edges[[back._edge, back._source, back._destination, back._edge_weight, "weight"]].values.tolist() == [
        ["e", "a", "b", 4.0, 9.0]
    ]

    ctrl = _read_gexf_body(
        '<attributes class="edge"><attribute id="w" title="myweight" type="double"/></attributes>'
        '<edges><edge id="e" source="a" target="b" weight="4">'
        '<attvalues><attvalue for="w" value="9"/></attvalues></edge></edges>'
    )
    assert ctrl._edge_weight == "weight"
    assert ctrl._edges[[ctrl._edge, ctrl._source, ctrl._destination, "weight", "myweight"]].values.tolist() == [
        ["e", "a", "b", 4.0, 9.0]
    ]


def test_gexf_edge_weight_attribute_without_structural_weight_keeps_column():
    body = (
        '<attributes class="edge"><attribute id="w" title="weight" type="double"/></attributes>'
        '<edges><edge id="e" source="a" target="b">'
        '<attvalues><attvalue for="w" value="9"/></attvalues></edge></edges>'
    )
    payload = (
        '<gexf xmlns="http://gexf.net/1.2draft" version="1.2draft">'
        '<graph mode="static"><nodes><node id="a"/><node id="b"/></nodes>'
        + body + '</graph></gexf>'
    ).encode("utf-8")

    edges, _nodes, meta = gexf_reader.gexf_to_dfs(payload)
    assert "weight_col" not in meta
    assert edges["weight"].tolist() == [9.0]

    h = graphistry.gexf(payload)
    assert h._edge_weight == "weight"
    assert h._edges["weight"].tolist() == [9.0]


def test_gexf_edge_weight_collision_with_default_and_generated_title():
    payload = (
        '<gexf xmlns="http://gexf.net/1.2draft" version="1.2draft">'
        '<graph mode="static"><nodes><node id="a"/><node id="b"/></nodes>'
        '<attributes class="edge">'
        '<attribute id="w" title="weight" type="double"><default>5</default></attribute>'
        '<attribute id="g" title="__gexf_weight_1__" type="string"/>'
        '</attributes>'
        '<edges>'
        '<edge id="e1" source="a" target="b" weight="4">'
        '<attvalues><attvalue for="g" value="user1"/></attvalues></edge>'
        '<edge id="e2" source="b" target="a">'
        '<attvalues><attvalue for="w" value="9"/><attvalue for="g" value="user2"/></attvalues></edge>'
        '</edges>'
        '</graph></gexf>'
    ).encode("utf-8")

    edges, _nodes, meta = gexf_reader.gexf_to_dfs(payload)
    assert meta["weight_col"] == "__gexf_weight_2__"
    assert edges["__gexf_weight_2__"].iloc[0] == pytest.approx(4.0)
    assert pd.isna(edges["__gexf_weight_2__"].iloc[1])
    assert edges["weight"].tolist() == [5.0, 9.0]
    assert edges["__gexf_weight_1__"].tolist() == ["user1", "user2"]

    h = graphistry.gexf(payload)
    assert h._edge == "edge_id"
    assert h._edge_weight == "__gexf_weight_2__"


@pytest.mark.parametrize("first_id", ["", ' id="keep"'])
def test_gexf_reimport_drops_stale_edge_bindings(first_id: str) -> None:
    first = _read_gexf_body(
        '<edges><edge source="a" target="b" id="old" weight="5"/></edges>'
    )
    second = (
        '<gexf xmlns="http://gexf.net/1.2draft" version="1.2draft">'
        '<graph mode="static"><nodes><node id="a"/><node id="b"/></nodes>'
        f'<edges><edge source="a" target="b"{first_id}/>'
        '<edge source="b" target="a"/></edges></graph></gexf>'
    ).encode()
    result = first.from_gexf(second)
    assert result._edge is None
    assert result._edge_weight is None
    assert _exported_edges(result) == [("0", "a", "b"), ("1", "b", "a")]
    assert first._edge == "edge_id"
    assert first._edge_weight == "weight"
    assert _exported_edges(first) == [("old", "a", "b")]


def test_gexf_reimport_preserves_explicit_edge_bindings() -> None:
    xml = (
        '<gexf xmlns="http://gexf.net/1.2draft" version="1.2draft">'
        '<graph mode="static"><nodes><node id="a"/><node id="b"/></nodes>'
        '<attributes class="edge">'
        '<attribute id="r" title="ref" type="string"/>'
        '<attribute id="c" title="cost" type="double"/></attributes>'
        '<edges><edge source="a" target="b"><attvalues>'
        '<attvalue for="r" value="u0"/><attvalue for="c" value="7"/>'
        '</attvalues></edge></edges></graph></gexf>'
    ).encode()
    first = _read_gexf_body('<edges><edge id="old" source="a" target="b" weight="5"/></edges>')
    for base in (graphistry.bind(edge="ref", edge_weight="cost"), first.bind(edge="ref", edge_weight="cost")):
        result = base.from_gexf(xml).from_gexf(xml)
        assert result._edge == "ref"
        assert result._edge_weight == "cost"
        exported = graphistry.gexf(result.to_gexf(version="1.2draft").encode())
        assert exported._edges[exported._edge].tolist() == ["u0"]
        assert exported._edges[exported._edge_weight].tolist() == [7.0]
