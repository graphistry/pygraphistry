"""Tests for singleton BFS/SSSP and isolated string/integer IDs in compute_cugraph (#3159)."""
from __future__ import annotations

import sys
import types
from typing import Any, List

import numpy as np
import pandas as pd
import pytest

import graphistry


class _FakeCudfSeries(pd.Series):
    __module__ = "cudf"

    def to_pandas(self) -> pd.Series:
        return pd.Series(self.array, index=self.index, name=self.name)


class _FakeCudfFrame(pd.DataFrame):
    __module__ = "cudf"

    @property
    def _constructor(self):  # type: ignore[override]
        return _FakeCudfFrame

    @property
    def _constructor_sliced(self):  # type: ignore[override]
        return _FakeCudfSeries

    def to_pandas(self) -> pd.DataFrame:
        return pd.DataFrame(self)


def _strict_concat(objs: Any, **kwargs: Any) -> Any:
    """Mimic cuDF concat strictness: columns must have matching dtypes and aligned order."""
    parts = list(objs)
    if len(parts) > 1 and isinstance(parts[0], pd.DataFrame):
        ref_cols = list(parts[0].columns)
        for part in parts[1:]:
            if list(part.columns) != ref_cols:
                raise ValueError("All columns must be the same type")
            for col in ref_cols:
                if parts[0][col].dtype != part[col].dtype:
                    raise ValueError("All columns must be the same type")
    joined = pd.concat(parts, **kwargs)
    return _FakeCudfSeries(joined) if isinstance(joined, pd.Series) else _FakeCudfFrame(joined)


def _fake_cudf() -> types.ModuleType:
    module = types.ModuleType("cudf")
    module.Series = _FakeCudfSeries  # type: ignore[attr-defined]
    module.DataFrame = _FakeCudfFrame  # type: ignore[attr-defined]
    module.from_pandas = lambda frame, **kwargs: _FakeCudfFrame(frame)  # type: ignore[attr-defined]
    module.concat = _strict_concat  # type: ignore[attr-defined]
    module.__version__ = "26.10.02"
    api = types.ModuleType("cudf.api")
    api_types = types.ModuleType("cudf.api.types")
    api_types.is_numeric_dtype = lambda s: bool(pd.api.types.is_numeric_dtype(s.dtype))  # type: ignore[attr-defined]
    module.api = api  # type: ignore[attr-defined]
    api.types = api_types  # type: ignore[attr-defined]
    return module


def _fake_cugraph(cudf: types.ModuleType, calls: List[str]) -> types.ModuleType:
    module = types.ModuleType("cugraph")

    class Graph:
        def __init__(self, directed: bool = True) -> None:
            self.directed = bool(directed)
            self.src: list = []
            self.dst: list = []
            self.weights: list = []
            self.vertices: list = []

        def from_cudf_edgelist(
            self, df: Any, source: str = "source", destination: str = "target", edge_attr: str | None = None, **kwargs: Any
        ) -> None:
            self.src = list(df[source].tolist())
            self.dst = list(df[destination].tolist())
            if edge_attr is not None and edge_attr in df.columns:
                self.weights = list(df[edge_attr].tolist())

        def from_pandas_edgelist(
            self, df: Any, source: str = "source", destination: str = "target", edge_attr: str | None = None, **kwargs: Any
        ) -> None:
            self.from_cudf_edgelist(df, source=source, destination=destination, edge_attr=edge_attr)

        def add_nodes_from(self, values: Any) -> None:
            self.vertices = list(values)

        def is_multi_gpu(self) -> bool:
            return False

    def bfs(graph: Graph, start: Any = None, **kwargs: Any) -> Any:
        calls.append("bfs")
        edge_verts = set(graph.src) | set(graph.dst)
        if not edge_verts:
            raise ValueError("vertex type mismatch on empty graph")
        if start not in edge_verts:
            raise ValueError(f"start vertex {start!r} not in graph")
        adj: dict = {}
        for s, d in zip(graph.src, graph.dst):
            adj.setdefault(s, []).append(d)
            if not graph.directed:
                adj.setdefault(d, []).append(s)
        dist = {start: 0}
        pred: dict = {start: -1 if isinstance(start, (int, np.integer)) else None}
        queue = [start]
        while queue:
            u = queue.pop(0)
            for v in adj.get(u, []):
                if v not in dist:
                    dist[v] = dist[u] + 1
                    pred[v] = u
                    queue.append(v)
        verts = list(dist.keys())
        return cudf.DataFrame({
            "vertex": verts,
            "distance": np.asarray([dist[v] for v in verts], dtype=np.int32),
            "predecessor": [pred[v] for v in verts],
        })

    def sssp(graph: Graph, source: Any = None, **kwargs: Any) -> Any:
        calls.append("sssp")
        edge_verts = set(graph.src) | set(graph.dst)
        if source not in edge_verts:
            raise ValueError(f"source vertex {source!r} is absent from graph")
        adj: dict = {}
        weights = graph.weights if graph.weights else [1.0] * len(graph.src)
        for s, d, w in zip(graph.src, graph.dst, weights):
            adj.setdefault(s, []).append((d, float(w)))
            if not graph.directed:
                adj.setdefault(d, []).append((s, float(w)))
        dist = {source: 0.0}
        pred: dict = {source: -1 if isinstance(source, (int, np.integer)) else None}
        queue = [source]
        while queue:
            u = queue.pop(0)
            for v, w in adj.get(u, []):
                nd = dist[u] + w
                if v not in dist or nd < dist[v]:
                    dist[v] = nd
                    pred[v] = u
                    queue.append(v)
        verts = list(dist.keys())
        return cudf.DataFrame({
            "vertex": verts,
            "distance": np.asarray([dist[v] for v in verts], dtype=np.float64),
            "predecessor": [pred[v] for v in verts],
        })

    def connected_components(graph: Graph, **kwargs: Any) -> Any:
        calls.append("connected_components")
        if graph.directed:
            raise ValueError("input graph must be undirected")
        verts = sorted(set(graph.src) | set(graph.dst))
        if not verts:
            return cudf.DataFrame({
                "labels": np.asarray([], dtype=np.int32),
                "vertex": np.asarray([], dtype=np.int32),
            })
        parent = {v: v for v in verts}

        def find(x: Any) -> Any:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for s, d in zip(graph.src, graph.dst):
            rs, rd = find(s), find(d)
            if rs != rd:
                parent[rd] = rs
        roots = {r: idx for idx, r in enumerate(sorted({find(v) for v in verts}))}
        # Real cuGraph returns ['labels', 'vertex'] with object-dtype string vertices.
        return cudf.DataFrame({
            "labels": np.asarray([roots[find(v)] for v in verts], dtype=np.int32),
            "vertex": pd.Series(verts, dtype=object if isinstance(verts[0], str) else np.int64),
        })

    def strongly_connected_components(graph: Graph, **kwargs: Any) -> Any:
        calls.append("strongly_connected_components")
        verts = sorted(set(graph.src) | set(graph.dst))
        if not verts:
            return cudf.DataFrame({
                "labels": np.asarray([], dtype=np.int32),
                "vertex": np.asarray([], dtype=np.int32),
            })
        return cudf.DataFrame({
            "labels": np.asarray(list(range(len(verts))), dtype=np.int32),
            "vertex": pd.Series(verts, dtype=object if isinstance(verts[0], str) else np.int64),
        })

    def bfs_edges(graph: Graph, source: Any) -> Any:
        return bfs(graph, start=source)

    module.Graph = Graph  # type: ignore[attr-defined]
    module.bfs = bfs  # type: ignore[attr-defined]
    module.bfs_edges = bfs_edges  # type: ignore[attr-defined]
    module.sssp = sssp  # type: ignore[attr-defined]
    module.shortest_path = sssp  # type: ignore[attr-defined]
    module.shortest_path_length = sssp  # type: ignore[attr-defined]
    module.connected_components = connected_components  # type: ignore[attr-defined]
    module.strongly_connected_components = strongly_connected_components  # type: ignore[attr-defined]
    return module


@pytest.fixture
def fake_rapids(monkeypatch: pytest.MonkeyPatch):
    calls: List[str] = []
    cudf = _fake_cudf()
    cugraph = _fake_cugraph(cudf, calls)
    monkeypatch.setitem(sys.modules, "cudf", cudf)
    monkeypatch.setitem(sys.modules, "cudf.api", cudf.api)
    monkeypatch.setitem(sys.modules, "cudf.api.types", cudf.api.types)
    monkeypatch.setitem(sys.modules, "cugraph", cugraph)
    return calls


def _graph(ids: list, edges: list, id_dtype: str = "str"):
    df = pd.DataFrame(edges, columns=["s", "d", "w"]).astype({"s": id_dtype, "d": id_dtype, "w": "float64"})
    nodes = pd.DataFrame({"id": pd.Series(ids, dtype=id_dtype)})
    return graphistry.nodes(nodes, "id").edges(df, "s", "d")


@pytest.mark.parametrize("id_dtype,start_id", [("str", "a"), ("int64", 1), ("uint64", 1)])
def test_singleton_bfs_and_sssp(fake_rapids, id_dtype, start_id):
    g = _graph([start_id], [], id_dtype=id_dtype)

    res_bfs = g.compute_cugraph("bfs", out_col="answer", directed=True, params={"start": start_id})
    bfs_nodes = res_bfs._nodes.to_pandas()
    assert len(bfs_nodes) == 1
    assert bfs_nodes["id"].tolist() == [start_id]
    assert bfs_nodes["answer"].tolist() == [0]

    res_sssp = g.bind(edge_weight="w").compute_cugraph("sssp", out_col="answer", directed=True, params={"source": start_id})
    sssp_nodes = res_sssp._nodes.to_pandas()
    assert len(sssp_nodes) == 1
    assert sssp_nodes["id"].tolist() == [start_id]
    assert sssp_nodes["answer"].tolist() == [0.0]


@pytest.mark.parametrize("id_dtype,ids,edges,lonely", [
    ("str", ["a", "lonely", "b"], [("a", "b", 2.0)], "lonely"),
    ("int64", [1, 99, 2], [(1, 2, 2.0)], 99),
])
def test_isolate_beside_connected_bfs_and_sssp(fake_rapids, id_dtype, ids, edges, lonely):
    g = _graph(ids, edges, id_dtype=id_dtype)

    res_bfs = g.compute_cugraph("bfs", out_col="answer", directed=True, params={"start": lonely})
    bfs_nodes = res_bfs._nodes.to_pandas().set_index("id")
    assert list(bfs_nodes.index) == ids
    assert bfs_nodes.loc[lonely, "answer"] == 0
    assert pd.isna(bfs_nodes.loc[ids[0], "answer"])
    assert pd.isna(bfs_nodes.loc[ids[2], "answer"])

    res_sssp = g.bind(edge_weight="w").compute_cugraph("sssp", out_col="answer", directed=True, params={"source": lonely})
    sssp_nodes = res_sssp._nodes.to_pandas().set_index("id")
    assert list(sssp_nodes.index) == ids
    assert sssp_nodes.loc[lonely, "answer"] == 0.0
    assert pd.isna(sssp_nodes.loc[ids[0], "answer"])


@pytest.mark.parametrize("alg,param_key", [("bfs", "start"), ("sssp", "source")])
def test_missing_source_still_raises(fake_rapids, alg, param_key):
    singleton = _graph(["a"], [], id_dtype="str").bind(edge_weight="w")
    with pytest.raises(ValueError, match="not in the graph"):
        singleton.compute_cugraph(alg, out_col="answer", directed=True, params={param_key: "missing"})

    connected = _graph(["a", "b"], [("a", "b", 2.0)], id_dtype="str").bind(edge_weight="w")
    with pytest.raises(ValueError):
        connected.compute_cugraph(alg, out_col="answer", directed=True, params={param_key: "missing"})


def test_ordinary_connected_path_uses_cugraph(fake_rapids):
    g = _graph(["a", "b"], [("a", "b", 2.0)], id_dtype="str").bind(edge_weight="w")

    res_bfs = g.compute_cugraph("bfs", out_col="answer", directed=True, params={"start": "a"})
    bfs_map = dict(zip(res_bfs._nodes["id"].tolist(), res_bfs._nodes["answer"].tolist()))
    assert bfs_map == {"a": 0, "b": 1}

    res_sssp = g.compute_cugraph("sssp", out_col="answer", directed=True, params={"source": "a"})
    sssp_map = dict(zip(res_sssp._nodes["id"].tolist(), res_sssp._nodes["answer"].tolist()))
    assert sssp_map == {"a": 0.0, "b": 2.0}
    assert fake_rapids == ["bfs", "sssp"]


@pytest.mark.parametrize("alg,directed", [("connected_components", False), ("strongly_connected_components", True)])
def test_components_isolated_string_ids_and_singleton(fake_rapids, alg, directed):
    g = _graph(["a", "lonely", "b"], [("a", "b", 2.0)], id_dtype="str")
    res = g.compute_cugraph(alg, out_col="answer", directed=directed)
    nodes = res._nodes.to_pandas()
    assert nodes["id"].tolist() == ["a", "lonely", "b"]
    labels = dict(zip(nodes["id"].tolist(), nodes["answer"].tolist()))
    if alg == "connected_components":
        assert labels["a"] == labels["b"]
        assert labels["lonely"] != labels["a"]
    else:
        assert len(set(labels.values())) == 3

    singleton = _graph(["a"], [], id_dtype="str")
    res_single = singleton.compute_cugraph(alg, out_col="answer", directed=directed)
    single_nodes = res_single._nodes.to_pandas()
    assert single_nodes["id"].tolist() == ["a"]
    assert len(single_nodes) == 1
    assert pd.notna(single_nodes["answer"].iloc[0])

    empty = _graph([], [], id_dtype="str")
    res_empty = empty.compute_cugraph(alg, out_col="answer", directed=directed)
    empty_nodes = res_empty._nodes.to_pandas()
    assert len(empty_nodes) == 0
    assert "answer" in empty_nodes.columns


@pytest.mark.parametrize("alg,param_key,expected_dist", [
    ("bfs_edges", "source", 0),
    ("shortest_path", "source", 0.0),
    ("shortest_path_length", "source", 0.0),
])
def test_singleton_traversal_aliases(fake_rapids, alg, param_key, expected_dist):
    g = _graph(["a"], [], id_dtype="str").bind(edge_weight="w")
    res = g.compute_cugraph(alg, out_col="answer", directed=True, params={param_key: "a"})
    nodes = res._nodes.to_pandas()
    assert nodes["id"].tolist() == ["a"]
    assert nodes["answer"].tolist() == [expected_dist]


def test_isolated_traversal_carries_cugraph_reuse(fake_rapids, monkeypatch):
    import graphistry.plugins.cugraph as cugraph_mod

    builds = 0
    orig_to_cugraph = cugraph_mod.to_cugraph

    def counting_to_cugraph(*args: Any, **kwargs: Any) -> Any:
        nonlocal builds
        builds += 1
        return orig_to_cugraph(*args, **kwargs)

    monkeypatch.setattr(cugraph_mod, "to_cugraph", counting_to_cugraph)
    g = _graph(["a", "lonely", "b"], [("a", "b", 2.0)], id_dtype="str").bind(edge_weight="w")
    with graphistry.cugraph_reuse():
        g1 = g.compute_cugraph("bfs", out_col="bfs_a", directed=True, params={"start": "a"})
        g2 = g1.compute_cugraph("bfs", out_col="bfs_lonely", directed=True, params={"start": "lonely"})
        g3 = g2.compute_cugraph("sssp", out_col="sssp_a", directed=True, params={"source": "a"})
    assert builds == 1
    nodes = g3._nodes.to_pandas().set_index("id")
    assert nodes.loc["lonely", "bfs_lonely"] == 0
    assert nodes.loc["b", "sssp_a"] == 2.0


def test_isolated_traversal_edge_cases(fake_rapids, monkeypatch):
    import graphistry.plugins.cugraph as cugraph_mod

    # 1. Negative start against uint64 singleton raises ValueError without unsigned underflow
    g_uint = _graph([1], [], id_dtype="uint64")
    with pytest.raises(ValueError, match="not in the graph"):
        g_uint.compute_cugraph("bfs", out_col="answer", directed=True, params={"start": -1})

    # 2. Categorical node IDs are unwrapped in _series_contains_vertex
    cat_nodes = pd.DataFrame({"id": pd.Categorical(["a", "b"])})
    cat_edges = pd.DataFrame({"s": pd.Series([], dtype="object"), "d": pd.Series([], dtype="object")})
    g_cat = graphistry.edges(cat_edges, "s", "d").nodes(cat_nodes, "id")
    res_cat = g_cat.compute_cugraph("bfs", out_col="answer", directed=True, params={"start": "a"})
    cat_out = res_cat._nodes.to_pandas().set_index("id")
    assert cat_out.loc["a", "answer"] == 0
    assert pd.isna(cat_out.loc["b", "answer"])

    # 3. shortest_path_length with target does not take the isolated-source shortcut
    assert cugraph_mod._isolated_source_traversal_result(
        g_uint, "shortest_path_length", "answer", {"source": 1, "target": 2}
    ) is None

    # 4. Isolated numeric vertex in graph with edges does not trigger numeric-retry coercion
    retries = 0
    orig_retry = cugraph_mod._coerce_and_retry_cugraph

    def counting_retry(*args: Any, **kwargs: Any) -> Any:
        nonlocal retries
        retries += 1
        return orig_retry(*args, **kwargs)

    monkeypatch.setattr(cugraph_mod, "_coerce_and_retry_cugraph", counting_retry)
    g_num = _graph([1, 2, 99], [(1, 2, 1.0)], id_dtype="int64").bind(edge_weight="w")
    res_num = g_num.compute_cugraph("bfs", out_col="answer", directed=True, params={"start": 99})
    assert retries == 0
    num_out = res_num._nodes.to_pandas().set_index("id")
    assert num_out.loc[99, "answer"] == 0
    assert num_out.loc[99, "predecessor"] == -1


def test_dask_cudf_edges_not_evaluated_with_len(fake_rapids, monkeypatch):
    import graphistry.plugins.cugraph as cugraph_mod

    dask_mod = types.ModuleType("dask_cudf")
    monkeypatch.setitem(sys.modules, "dask_cudf", dask_mod)

    class _FakeDaskCudfEdges:
        __module__ = "dask_cudf"

        def __len__(self) -> int:
            raise AssertionError("len() must not be called on dask_cudf edges")

    g = _graph(["a", "b"], [("a", "b", 2.0)], id_dtype="str")
    g._edges = _FakeDaskCudfEdges()

    cugraph = sys.modules["cugraph"]

    def fake_build_or_reuse(*args: Any, **kwargs: Any) -> Any:
        G = cugraph.Graph(directed=kwargs.get("directed", args[3] if len(args) > 3 else True))
        G.src = ["a"]
        G.dst = ["b"]
        return G

    monkeypatch.setattr(cugraph_mod, "_build_or_reuse", fake_build_or_reuse)

    res_cc = g.compute_cugraph("connected_components", out_col="answer", directed=False)
    assert res_cc._nodes["id"].tolist() == ["a", "b"]

    res_bfs = g.compute_cugraph("bfs", out_col="answer", directed=True, params={"start": "a"})
    bfs_map = dict(zip(res_bfs._nodes["id"].tolist(), res_bfs._nodes["answer"].tolist()))
    assert bfs_map == {"a": 0, "b": 1}


def test_bfs_edges_source_with_connected_and_isolated_vertices(fake_rapids):
    graph = _graph(["a", "b", "c"], [("a", "b", 2.0)], id_dtype="str")
    for source in ("a", "c"):
        result = graph.compute_cugraph("bfs_edges", out_col="answer", params={"source": source})
        distances = result._nodes.to_pandas().set_index("id")["answer"]
        assert distances[source] == 0
        if source == "a":
            assert distances["b"] == 1
