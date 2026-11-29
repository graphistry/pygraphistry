"""igraph and cuGraph methods on Polars-bound graphs (#2025).

They run on pandas (igraph) or cuDF (cuGraph) and return Polars frames whose rows,
values and identifier dtypes match the same call on a pandas-bound graph.
"""
import os
import importlib
from typing import Any

import pandas as pd
import pytest

import graphistry

pl = pytest.importorskip("polars")

try:
    import igraph  # noqa: F401
    has_igraph = True
except ImportError:
    has_igraph = False

test_cugraph = os.environ.get("TEST_CUGRAPH") == "1"

EDGES = pd.DataFrame({"s": ["a", "b", "c", "a", "d"], "d": ["b", "c", "a", "c", "a"], "w": [1.0, 2.0, 3.0, 4.0, 5.0]})
NODES = pd.DataFrame({"id": ["a", "b", "c", "d"], "kind": ["x", "y", "x", "y"]})


def _graphs(lazy: bool) -> Any:
    g_pd = graphistry.edges(EDGES, "s", "d").nodes(NODES, "id")
    n, e = pl.from_pandas(NODES), pl.from_pandas(EDGES)
    if lazy:
        n, e = n.lazy(), e.lazy()
    return g_pd, graphistry.edges(e, "s", "d").nodes(n, "id")


def _assert_matches_pandas(out_pl: Any, out_ref: Any) -> None:
    assert isinstance(out_pl._nodes, pl.DataFrame) and isinstance(out_pl._edges, pl.DataFrame)
    ref_nodes = out_ref._nodes.to_pandas() if hasattr(out_ref._nodes, "to_pandas") else out_ref._nodes
    ref_edges = out_ref._edges.to_pandas() if hasattr(out_ref._edges, "to_pandas") else out_ref._edges
    pd.testing.assert_frame_equal(out_pl._nodes.to_pandas(), ref_nodes.reset_index(drop=True), check_dtype=False)
    pd.testing.assert_frame_equal(out_pl._edges.to_pandas(), ref_edges.reset_index(drop=True), check_dtype=False)
    assert out_pl._nodes.schema["id"] == pl.String
    assert out_pl._edges.schema["s"] == pl.String and out_pl._edges.schema["d"] == pl.String


@pytest.mark.skipif(not has_igraph, reason="Requires igraph")
@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
@pytest.mark.parametrize("alg", ["pagerank", "community_multilevel", "k_core"])
def test_compute_igraph_on_polars_matches_pandas(lazy: bool, alg: str) -> None:
    g_pd, g_pl = _graphs(lazy)
    directed = False if alg == "community_multilevel" else None
    _assert_matches_pandas(g_pl.compute_igraph(alg, directed=directed), g_pd.compute_igraph(alg, directed=directed))


@pytest.mark.skipif(not has_igraph, reason="Requires igraph")
@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_layout_igraph_on_polars_matches_pandas(lazy: bool, monkeypatch: Any) -> None:
    g_pd, g_pl = _graphs(lazy)
    from graphistry.Engine import Engine
    from graphistry import graph_bridge
    original_graph_frames_to_engine = graph_bridge.graph_frames_to_engine
    def forbid_pandas_bridge(frame: Any, engine: Engine, **kwargs: Any) -> Any:
        if engine == Engine.PANDAS:
            pytest.fail("native igraph layout bridged full Polars frames to pandas")
        return original_graph_frames_to_engine(frame, engine, **kwargs)
    monkeypatch.setattr(graph_bridge, "graph_frames_to_engine", forbid_pandas_bridge)
    out = g_pl.layout_igraph("circle")
    _assert_matches_pandas(out, g_pd.layout_igraph("circle"))
    assert out._point_x == "x" and out._point_y == "y"


@pytest.mark.skipif(not has_igraph, reason="Requires igraph")
def test_compute_igraph_integer_ids_keep_polars_dtype() -> None:
    e = pl.DataFrame({"s": [0, 1, 2], "d": [1, 2, 0]}, schema={"s": pl.Int32, "d": pl.Int32})
    n = pl.DataFrame({"id": [0, 1, 2]}, schema={"id": pl.Int32})
    out = graphistry.edges(e, "s", "d").nodes(n, "id").compute_igraph("pagerank")
    assert out._nodes.schema["id"] == pl.Int32
    assert out._edges.schema["s"] == pl.Int32 and out._edges.schema["d"] == pl.Int32
    assert out._nodes["id"].to_list() == [0, 1, 2]


@pytest.mark.skipif(not has_igraph, reason="Requires igraph")
@pytest.mark.parametrize("materialized", [True, False], ids=["bound-nodes", "edges-only"])
def test_compute_igraph_keeps_polars_inputs_native(materialized: bool, monkeypatch: Any) -> None:
    from graphistry.Engine import Engine
    from graphistry import graph_bridge
    from graphistry.Plottable import Plottable

    graph = graphistry.edges(pl.DataFrame({"s": ["a", "b", "c"], "d": ["b", "c", "a"]}), "s", "d")
    if materialized:
        graph = graph.nodes(pl.DataFrame({"id": ["a", "b", "c"]}), "id")

    compute_mixin = importlib.import_module("graphistry.compute.ComputeMixin")
    original_df_to_engine = compute_mixin.df_to_engine

    def forbid_crossing(frame: Any, engine: Any, *args: Any, **kwargs: Any) -> Any:
        source_is_polars = "polars" in type(frame).__module__
        if source_is_polars and engine == Engine.PANDAS:
            pytest.fail("igraph preparation converted a Polars frame to pandas")
        if not source_is_polars and engine == Engine.POLARS:
            pytest.fail("igraph preparation converted a pandas frame to Polars")
        return original_df_to_engine(frame, engine, *args, **kwargs)

    monkeypatch.setattr(compute_mixin, "df_to_engine", forbid_crossing)

    original_frames_to_engine = graph_bridge.graph_frames_to_engine

    def forbid_result_crossing(frame: Any, engine: Engine, **kwargs: Any) -> Any:
        graph_frames = frame if isinstance(frame, Plottable) else None
        if graph_frames is not None:
            for candidate in (graph_frames._nodes, graph_frames._edges):
                if candidate is None:
                    continue
                is_polars = "polars" in type(candidate).__module__
                if is_polars and engine == Engine.PANDAS:
                    pytest.fail("igraph result attachment converted a Polars frame to pandas")
                if not is_polars and engine == Engine.POLARS:
                    pytest.fail("igraph result attachment converted a pandas frame to Polars")
        return original_frames_to_engine(frame, engine, **kwargs)

    monkeypatch.setattr(graph_bridge, "graph_frames_to_engine", forbid_result_crossing)

    igraph_module = importlib.import_module("graphistry.plugins.igraph")
    original_prepare = igraph_module._igraph_graph_for_algorithm
    prepared_types = []

    def record_prepared(*args: Any, **kwargs: Any) -> Any:
        result = original_prepare(*args, **kwargs)
        working = result[1]
        prepared_types.append((type(working._nodes).__module__, type(working._edges).__module__))
        return result

    monkeypatch.setattr(igraph_module, "_igraph_graph_for_algorithm", record_prepared)

    out = graph.compute_igraph("pagerank")

    assert prepared_types
    assert all("polars" in nodes_type and "polars" in edges_type for nodes_type, edges_type in prepared_types)
    assert "polars" in type(out._nodes).__module__
    assert "polars" in type(out._edges).__module__


@pytest.mark.skipif(not has_igraph, reason="Requires igraph")
@pytest.mark.parametrize("materialized", [True, False], ids=["bound-nodes", "edges-only"])
def test_compute_pagerank_keeps_polars_inputs_native(materialized: bool, monkeypatch: Any) -> None:
    from graphistry.Engine import Engine
    from graphistry import graph_bridge
    from graphistry.Plottable import Plottable

    graph = graphistry.edges(pl.DataFrame({"s": ["a", "b", "c"], "d": ["b", "c", "a"]}), "s", "d")
    if materialized:
        graph = graph.nodes(pl.DataFrame({"id": ["a", "b", "c"]}), "id")

    compute_mixin = importlib.import_module("graphistry.compute.ComputeMixin")
    original_df_to_engine = compute_mixin.df_to_engine

    def forbid_crossing(frame: Any, engine: Any, *args: Any, **kwargs: Any) -> Any:
        source_is_polars = "polars" in type(frame).__module__
        if source_is_polars and engine == Engine.PANDAS:
            pytest.fail("PageRank preparation converted a Polars frame to pandas")
        if not source_is_polars and engine == Engine.POLARS:
            pytest.fail("PageRank preparation converted a pandas frame to Polars")
        return original_df_to_engine(frame, engine, *args, **kwargs)

    monkeypatch.setattr(compute_mixin, "df_to_engine", forbid_crossing)

    original_frames_to_engine = graph_bridge.graph_frames_to_engine

    def forbid_result_crossing(frame: Any, engine: Engine, **kwargs: Any) -> Any:
        graph_frames = frame if isinstance(frame, Plottable) else None
        if graph_frames is not None:
            for candidate in (graph_frames._nodes, graph_frames._edges):
                if candidate is None:
                    continue
                is_polars = "polars" in type(candidate).__module__
                if is_polars and engine == Engine.PANDAS:
                    pytest.fail("PageRank result attachment converted a Polars frame to pandas")
                if not is_polars and engine == Engine.POLARS:
                    pytest.fail("PageRank result attachment converted a pandas frame to Polars")
        return original_frames_to_engine(frame, engine, **kwargs)

    monkeypatch.setattr(graph_bridge, "graph_frames_to_engine", forbid_result_crossing)

    igraph_module = importlib.import_module("graphistry.plugins.igraph")
    original_prepare = igraph_module._igraph_graph_for_algorithm
    prepared_types = []

    def record_prepared(*args: Any, **kwargs: Any) -> Any:
        result = original_prepare(*args, **kwargs)
        working = result[1]
        prepared_types.append((type(working._nodes).__module__, type(working._edges).__module__))
        return result

    monkeypatch.setattr(igraph_module, "_igraph_graph_for_algorithm", record_prepared)

    pytest.importorskip("scipy")
    out = graph.compute_pagerank(backend="scipy")

    assert prepared_types
    assert all("polars" in nodes_type and "polars" in edges_type for nodes_type, edges_type in prepared_types)
    assert "polars" in type(out._nodes).__module__
    assert "polars" in type(out._edges).__module__


@pytest.mark.skipif(not has_igraph, reason="Requires igraph")
@pytest.mark.parametrize("dtype,big", [(pl.Int64, 2**53 + 1), (pl.UInt64, 2**63 + 1)])
def test_compute_igraph_nullable_large_edge_ids_are_exact(dtype: Any, big: int) -> None:
    nodes = pl.DataFrame({"id": [1, 2], "value": pl.Series("value", [big, None], dtype=dtype)})
    edges = pl.DataFrame({
        "s": [1, 2], "d": [2, 1],
        "eid": pl.Series("eid", [big, None], dtype=dtype),
    })
    out = graphistry.nodes(nodes, "id").edges(edges, "s", "d", edge="eid").compute_igraph("pagerank")
    assert out._edges.schema["eid"] == dtype
    assert out._edges["eid"].to_list() == [big, None]
    assert out._nodes.schema["value"] == dtype
    assert out._nodes["value"].to_list() == [big, None]


@pytest.mark.skipif(not has_igraph, reason="Requires igraph")
def test_compute_igraph_preserves_edge_collision_on_polars() -> None:
    edges = pl.DataFrame({"s": ["a", "b", "c"], "d": ["b", "c", "a"], "source": ["a", "b", "c"]})
    nodes = pl.DataFrame({"id": ["a", "b", "c"]})
    base = graphistry.edges(edges, "s", "d").nodes(nodes, "id")

    out = base.compute_igraph("pagerank").compute_igraph("articulation_points")
    assert isinstance(out._edges, pl.DataFrame)
    assert out._edges.columns == ["s", "d", "source"]
    assert out._edges["source"].to_list() == ["a", "b", "c"]
    assert out._edges["s"].to_list() == ["a", "b", "c"]


@pytest.mark.skipif(not has_igraph, reason="Requires igraph")
def test_compute_igraph_keeps_node_name_column_and_edge_collisions_on_polars() -> None:
    nodes = pl.DataFrame({"id": ["a", "b", "c"], "name": ["A", "B", "C"], "__attr_name_2__": [1, 2, 3]})
    edges = pl.DataFrame({"s": ["a", "b"], "d": ["b", "c"], "source": ["sa", "sb"], "target": ["ta", "tb"]})

    out = graphistry.edges(edges, "s", "d").nodes(nodes, "id").compute_igraph("pagerank")
    assert isinstance(out._nodes, pl.DataFrame) and isinstance(out._edges, pl.DataFrame)
    assert out._nodes.columns == ["id", "name", "__attr_name_2__", "pagerank"]
    assert out._nodes.drop("pagerank").equals(nodes)
    assert out._edges.equals(edges)


@pytest.mark.skipif(not has_igraph, reason="Requires igraph")
@pytest.mark.parametrize("id_dtype", [pl.String, pl.Int64])
def test_compute_igraph_empty_graph_with_node_name_column_on_polars(id_dtype: Any) -> None:
    nodes = pl.DataFrame({
        "id": pl.Series([], dtype=id_dtype), "name": pl.Series([], dtype=pl.String), "k": pl.Series([], dtype=pl.Int64),
    })
    edges = pl.DataFrame({"s": pl.Series([], dtype=id_dtype), "d": pl.Series([], dtype=id_dtype)})

    out = graphistry.edges(edges, "s", "d").nodes(nodes, "id").compute_igraph("pagerank")
    assert isinstance(out._nodes, pl.DataFrame) and isinstance(out._edges, pl.DataFrame)
    assert out._nodes.drop("pagerank").schema == nodes.schema
    assert out._edges.schema == edges.schema
    assert len(out._nodes) == 0 and len(out._edges) == 0


@pytest.mark.skipif(not has_igraph, reason="Requires igraph")
@pytest.mark.parametrize("name", ["source", "target"])
def test_compute_igraph_does_not_confuse_vertex_attribute_with_edge_collision_name(name: str) -> None:
    big = 2**53 + 1
    similar = f"__attr_{name}_2__"
    nodes = pl.DataFrame({
        "id": [1, 2],
        name: pl.Series(name, [big, None], dtype=pl.Int64),
        similar: ["keep", None],
    })
    edges = pl.DataFrame({"s": [1], "d": [2]})
    out = graphistry.nodes(nodes, "id").edges(edges, "s", "d").compute_igraph("pagerank")
    assert out._nodes[name].to_list() == [big, None]
    assert out._nodes[similar].to_list() == ["keep", None]


@pytest.mark.skipif(not has_igraph, reason="Requires igraph")
@pytest.mark.parametrize("polars_frame", ["nodes", "edges"])
@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_compute_igraph_mixed_polars_pandas_frames(polars_frame: str, lazy: bool) -> None:
    nodes: Any = NODES
    edges: Any = EDGES
    if polars_frame == "nodes":
        nodes = pl.from_pandas(NODES)
        if lazy:
            nodes = nodes.lazy()
    else:
        edges = pl.from_pandas(EDGES)
        if lazy:
            edges = edges.lazy()
    out = graphistry.nodes(nodes, "id").edges(edges, "s", "d").compute_igraph("pagerank")
    assert isinstance(out._nodes, pl.DataFrame)
    assert isinstance(out._edges, pl.DataFrame)
    assert out._nodes["id"].to_list() == NODES["id"].tolist()
    assert out._edges["s"].to_list() == EDGES["s"].tolist()


@pytest.mark.skipif(not has_igraph, reason="Requires igraph")
@pytest.mark.parametrize("null_location", ["node", "endpoint"])
def test_compute_igraph_rejects_null_structural_ids(null_location: str) -> None:
    big = 2**53 + 1
    nodes = pl.DataFrame({"id": pl.Series("id", [big, None] if null_location == "node" else [big, big + 1], dtype=pl.Int64)})
    edges = pl.DataFrame({"s": [big], "d": [None if null_location == "endpoint" else big]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    with pytest.raises(ValueError, match="igraph cannot preserve null (node|edge endpoint) IDs"):
        graph.compute_igraph("pagerank")


@pytest.mark.skipif(not has_igraph, reason="Requires igraph")
def test_compute_igraph_vector_result_skips_from_igraph(monkeypatch: Any) -> None:
    from graphistry.Engine import Engine
    from graphistry import graph_bridge

    nodes = pl.DataFrame({"id": ["a", "b", "c"], "keep": [4, 5, 6]})
    edges = pl.DataFrame({"s": ["a", "b", "c"], "d": ["b", "c", "a"], "extra": [7, 8, 9]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    monkeypatch.setattr(graph, "from_igraph", lambda *a, **k: pytest.fail("vector result exported igraph"))
    original_graph_frames_to_engine = graph_bridge.graph_frames_to_engine
    def forbid_pandas_bridge(frame: Any, engine: Engine, **kwargs: Any) -> Any:
        if engine == Engine.PANDAS:
            pytest.fail("native igraph result bridged full Polars frames to pandas")
        return original_graph_frames_to_engine(frame, engine, **kwargs)
    monkeypatch.setattr(graph_bridge, "graph_frames_to_engine", forbid_pandas_bridge)

    out = graph.compute_igraph("pagerank")

    assert isinstance(out._nodes, pl.DataFrame) and isinstance(out._edges, pl.DataFrame)
    assert out._nodes.drop("pagerank").equals(nodes)
    assert out._edges.equals(edges)


@pytest.mark.skipif(not has_igraph, reason="Requires igraph")
def test_compute_igraph_rejects_duplicate_node_ids_and_unknown_endpoints() -> None:
    duplicate_nodes = pl.DataFrame({"id": ["a", "a"]})
    duplicate_graph = graphistry.nodes(duplicate_nodes, "id").edges(pl.DataFrame({"s": ["a"], "d": ["a"]}), "s", "d")
    with pytest.raises(ValueError, match="duplicate node IDs"):
        duplicate_graph.compute_igraph("pagerank")

    unknown_graph = graphistry.nodes(pl.DataFrame({"id": ["a", "b"]}), "id").edges(
        pl.DataFrame({"s": ["a"], "d": ["missing"]}), "s", "d"
    )
    with pytest.raises(ValueError, match="unknown endpoint IDs"):
        unknown_graph.compute_igraph("pagerank")


@pytest.mark.skipif(not has_igraph, reason="Requires igraph")
def test_compute_igraph_use_vids_attaches_results_in_node_row_order() -> None:
    nodes = pl.DataFrame({"id": [2, 0, 1]})
    edges = pl.DataFrame({"s": [0, 1], "d": [1, 2]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")

    out = graph.compute_igraph("articulation_points", directed=False, use_vids=True)

    assert out._nodes["id"].to_list() == [2, 0, 1]
    assert out._nodes["articulation_points"].to_list() == [0, 0, 1]


@pytest.mark.skipif(not has_igraph, reason="Requires igraph")
@pytest.mark.parametrize("directed", [True, False])
def test_compute_igraph_scipy_pagerank_matches_igraph(directed: bool) -> None:
    pytest.importorskip("scipy")
    from graphistry.plugins.igraph import _igraph_graph_for_algorithm, _scipy_pagerank

    nodes = pl.DataFrame({"id": ["a", "b", "c", "d"]})
    edges = pl.DataFrame({"s": ["a", "a", "b", "c", "c"], "d": ["b", "b", "c", "a", "c"], "w": [1.0, 2.0, 1.0, 1.5, 2.0]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    ig = graph.to_igraph(directed=directed)
    expected = dict(zip(ig.vs["name"], ig.pagerank(directed=True, weights="w")))

    _, working, row_vids, pairs, weights = _igraph_graph_for_algorithm(
        graph, directed=directed, use_vids=False, params={"weights": "w"}, build_graph=False
    )
    values = _scipy_pagerank(pairs, weights, len(row_vids), {"weights": "w"}, graph_directed=directed)
    assert values is not None
    got = dict(zip(working._nodes["id"].to_list(), [values[int(vid)] for vid in row_vids]))
    assert got.keys() == expected.keys()
    for node, value in expected.items():
        assert got[node] == pytest.approx(value, abs=1e-6)


@pytest.mark.skipif(not has_igraph, reason="Requires igraph")
@pytest.mark.parametrize("backend", ["auto", "scipy", "igraph"])
@pytest.mark.parametrize("directed", [True, False])
def test_compute_pagerank_backends_match_igraph(backend: str, directed: bool) -> None:
    if backend == "scipy":
        pytest.importorskip("scipy")
    nodes = pl.DataFrame({"id": ["a", "b", "c", "d"]})
    edges = pl.DataFrame({"s": ["a", "a", "b", "c", "c"], "d": ["b", "b", "c", "a", "c"], "w": [1.0, 2.0, 1.0, 1.5, 2.0]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")

    expected = graph.compute_igraph(
        "pagerank", directed=directed, params={"weights": "w"}
    )._nodes.to_pandas().set_index("id")["pagerank"].to_dict()
    out = graph.compute_pagerank(backend=backend, directed=directed, weights="w")

    assert isinstance(out._nodes, pl.DataFrame)
    got = out._nodes.to_pandas().set_index("id")["pagerank"].to_dict()
    assert got == pytest.approx(expected, abs=1e-6)


@pytest.mark.skipif(not has_igraph, reason="Requires igraph")
def test_compute_igraph_pagerank_falls_back_when_scipy_is_unavailable(monkeypatch: Any) -> None:
    import builtins
    import sys
    import numpy as np
    from graphistry.plugins.igraph import _scipy_pagerank

    original_import = builtins.__import__
    def no_scipy(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "scipy.sparse":
            raise ImportError("SciPy disabled for optional-dependency check")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_scipy)
    monkeypatch.setitem(sys.modules, "scipy", None)
    assert _scipy_pagerank(np.asarray([[0, 1]], dtype=np.int64), None, 2, {}, True) is None
    graph = graphistry.nodes(pl.DataFrame({"id": [0, 1, 2]}), "id").edges(
        pl.DataFrame({"s": [0, 1, 2], "d": [1, 2, 0]}), "s", "d"
    )

    out = graph.compute_igraph("pagerank")

    assert out._nodes["pagerank"].to_list() == pytest.approx([1 / 3, 1 / 3, 1 / 3])

    auto_out = graph.compute_pagerank()
    assert auto_out._nodes["pagerank"].to_list() == pytest.approx([1 / 3, 1 / 3, 1 / 3])
    with pytest.raises(ImportError, match="backend='scipy' requires SciPy"):
        graph.compute_pagerank(backend="scipy")


@pytest.mark.skipif(not test_cugraph, reason="Requires TEST_CUGRAPH=1")
@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
@pytest.mark.parametrize("method, arg", [("compute_cugraph", "pagerank"), ("layout_cugraph", "force_atlas2")])
def test_cugraph_on_polars_matches_pandas(lazy: bool, method: str, arg: str) -> None:
    g_pd, g_pl = _graphs(lazy)
    out_pl = getattr(g_pl, method)(arg)
    out_ref = getattr(g_pd, method)(arg)  # pandas input returns cuDF frames today
    assert isinstance(out_pl._nodes, pl.DataFrame)
    ref_nodes = out_ref._nodes.to_pandas().sort_values("id").reset_index(drop=True)
    got_nodes = out_pl._nodes.to_pandas().sort_values("id").reset_index(drop=True)
    assert list(got_nodes.columns) == list(ref_nodes.columns)
    assert got_nodes["id"].tolist() == ref_nodes["id"].tolist()
    if method == "compute_cugraph":
        pd.testing.assert_series_equal(got_nodes["pagerank"], ref_nodes["pagerank"], check_dtype=False, atol=1e-6)
