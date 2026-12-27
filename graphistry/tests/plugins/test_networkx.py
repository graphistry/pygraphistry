from graphistry.tests.gpu_lanes import CUDF_LANE
import math
import os
import sys
from importlib import metadata

import pandas as pd
import pytest

import graphistry
from graphistry import e_forward, n
from graphistry.compute.exceptions import GFQLValidationError
from graphistry.compute.gfql.cypher.procedures.networkx import (
    NETWORKX_PROCEDURES,
    _networkx_pagerank_scores as _gfql_pagerank_scores,
)
from graphistry.plugins.networkx import compute_algs
from graphistry.plugins.networkx.compute import (
    _networkx_pagerank_scores as _plugin_pagerank_scores,
)


nx = pytest.importorskip("networkx")


def _graph(edges: pd.DataFrame):
    return graphistry.edges(edges, "s", "d").materialize_nodes()


def _node_values(g, col):
    return dict(zip(g._nodes[g._node], g._nodes[col]))


def test_compute_networkx_degree_centrality_out_col():
    g = _graph(pd.DataFrame({"s": ["a", "b", "c"], "d": ["b", "c", "a"]}))

    g2 = g.compute_networkx("degree_centrality", out_col="degree_score", directed=False)

    assert "degree_score" in g2._nodes.columns
    assert _node_values(g2, "degree_score") == {"a": 1.0, "b": 1.0, "c": 1.0}


def test_compute_networkx_connected_components_labels():
    g = _graph(pd.DataFrame({"s": ["a", "c"], "d": ["b", "d"]}))

    g2 = g.compute_networkx("connected_components", directed=False)

    assert "labels" in g2._nodes.columns
    labels = _node_values(g2, "labels")
    assert labels["a"] == labels["b"]
    assert labels["c"] == labels["d"]
    assert labels["a"] != labels["c"]


def test_compute_networkx_node_algorithm_surface():
    g = _graph(pd.DataFrame({"s": ["a", "b", "c", "c"], "d": ["b", "c", "a", "d"]}))

    node_algorithms = [
        ("pagerank", "pagerank", {}),
        ("betweenness_centrality", "betweenness_centrality", {}),
        ("closeness_centrality", "closeness_centrality", {}),
        ("core_number", "core_number", {}),
        ("eigenvector_centrality", "eigenvector_centrality", {"max_iter": 200}),
        ("katz_centrality", "katz_centrality", {"alpha": 0.05, "max_iter": 200}),
    ]

    for alg, col, params in node_algorithms:
        g2 = g.compute_networkx(alg, params=params, directed=False)
        values = _node_values(g2, col)
        assert set(values) == {"a", "b", "c", "d"}
        assert all(pd.notna(value) for value in values.values())


def test_compute_networkx_hits_outputs_hubs_and_authorities():
    try:
        metadata.version("scipy")
    except metadata.PackageNotFoundError:
        pytest.skip("SciPy distribution is not installed")
    # NOT a pure cycle: a directed cycle's adjacency is a permutation matrix
    # (all singular values equal), so networkx HITS (via scipy ``svds(k=1)``)
    # returns an ARBITRARY vector from the degenerate singular space -- whose
    # components can sum to ~0, making its ``h /= h.sum()`` normalization blow
    # up to inf/nan. Which vector svds returns is backend/version dependent, so
    # a cycle graph makes this test flaky across scipy versions. A graph with a
    # well-defined hub/authority structure has a unique (Perron-Frobenius)
    # dominant singular vector -> stable, version-independent scores.
    g = _graph(pd.DataFrame({"s": ["a", "a", "b"], "d": ["b", "c", "c"]}))

    g2 = g.compute_networkx("hits", params={"max_iter": 200})

    hubs = _node_values(g2, "hubs")
    authorities = _node_values(g2, "authorities")
    assert set(hubs) == {"a", "b", "c"}
    assert set(authorities) == {"a", "b", "c"}
    assert math.isclose(sum(hubs.values()), 1.0)
    assert math.isclose(sum(authorities.values()), 1.0)


def test_compute_networkx_directed_component_algorithms():
    g = _graph(pd.DataFrame({"s": ["a", "b", "b", "c"], "d": ["b", "a", "c", "d"]}))

    weak = _node_values(g.compute_networkx("connected_components", directed=True), "labels")
    strong = _node_values(g.compute_networkx("strongly_connected_components", directed=True), "labels")

    assert weak["a"] == weak["b"] == weak["c"] == weak["d"]
    assert strong["a"] == strong["b"]
    assert strong["c"] != strong["d"]


def test_compute_networkx_edge_betweenness_out_col_preserves_edges():
    g = _graph(pd.DataFrame({"s": ["a", "b"], "d": ["b", "c"], "edge_attr": [10, 20]}))

    g2 = g.compute_networkx("edge_betweenness_centrality", out_col="edge_bc", directed=False)

    assert "edge_bc" in g2._edges.columns
    assert "edge_attr" in g2._edges.columns
    assert len(g2._edges) == 2
    assert set(g2._edges["edge_bc"]) == {2.0 / 3.0}


# Repeated pairs, a reverse edge and a self-loop, each with its own payload.
_PARALLEL_EDGES = pd.DataFrame(
    {
        "s": [1, 1, 2, 1, 3, 1],
        "d": [2, 2, 3, 2, 3, 3],
        "eid": [7, 5, 3, 9, 4, 6],
        "payload": ["a", "b", "c", "d", "e", "f"],
    }
)
_REVERSE_EDGE = pd.DataFrame({"s": [2], "d": [1], "eid": [8], "payload": ["g"]})


@pytest.mark.parametrize("edge_id", ["eid", None])
@pytest.mark.parametrize("directed", [True, False])
def test_compute_networkx_edge_scores_keep_each_edge_once(edge_id, directed):
    edges = pd.concat([_PARALLEL_EDGES, _REVERSE_EDGE], ignore_index=True)
    nodes = pd.DataFrame({"id": [1, 2, 3, 4]})
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d", edge_id)

    out = g.compute_networkx("edge_betweenness_centrality", out_col="score", directed=directed)
    out_edges = out._edges

    expected = pd.concat([_PARALLEL_EDGES, _REVERSE_EDGE], ignore_index=True)
    assert out_edges[["s", "d", "eid", "payload"]].to_dict("records") == expected.to_dict("records")
    scores = nx.edge_betweenness_centrality(_graph_of(expected, directed))
    assert out_edges["score"].tolist() == [_edge_score(scores, s, d, directed) for s, d in zip(expected["s"], expected["d"])]

    if directed:
        call = g.gfql(
            "CALL graphistry.nx.edge_betweenness_centrality.write({out_col: 'score'})",
            engine="pandas",
        )
        assert call._edges[["eid", "payload", "score"]].to_dict("records") == out_edges[
            ["eid", "payload", "score"]
        ].to_dict("records")


def test_compute_networkx_edge_scores_follow_position_on_an_unordered_index():
    edges = pd.concat([_PARALLEL_EDGES, _REVERSE_EDGE], ignore_index=True)
    expected = edges.copy()
    edges.index = [10, 3, 3, 7, 0, 3, 42]
    edges["score"] = -1.0
    g = graphistry.nodes(pd.DataFrame({"id": [1, 2, 3, 4]}), "id").edges(edges, "s", "d", "eid")

    out_edges = g.compute_networkx("edge_betweenness_centrality", out_col="score", directed=True)._edges

    assert out_edges.index.tolist() == edges.index.tolist()
    assert out_edges["payload"].tolist() == edges["payload"].tolist()
    scores = nx.edge_betweenness_centrality(_graph_of(expected, True))
    assert out_edges["score"].tolist() == [scores[(s, d)] for s, d in zip(expected["s"], expected["d"])]


_WRITE_BACKS = {
    "api": lambda g, alg, out_col: g.compute_networkx(alg, out_col=out_col),
    "call": lambda g, alg, out_col: g.gfql(
        f"CALL graphistry.nx.{alg}.write({'' if out_col is None else f'{{out_col: {out_col!r}}}'})"
    ),
}


def _framed(df: pd.DataFrame, engine: str):
    return pytest.importorskip("polars").from_pandas(df) if engine == "polars" else df


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("write_back", sorted(_WRITE_BACKS))
@pytest.mark.parametrize(
    "alg,node,src,dst,edge_id,out_col,role",
    [
        ("edge_betweenness_centrality", "id", "s", "d", "eid", "s", "edge source"),
        ("edge_betweenness_centrality", "id", "s", "d", "eid", "d", "edge destination"),
        ("edge_betweenness_centrality", "id", "s", "d", "eid", "eid", "edge ID"),
        ("edge_betweenness_centrality", "id", "edge_betweenness_centrality", "d", None, None, "edge source"),
        ("edge_betweenness_centrality", "id", "s", "edge_betweenness_centrality", None, None, "edge destination"),
        ("edge_betweenness_centrality", "id", "s", "d", "edge_betweenness_centrality", None, "edge ID"),
        ("pagerank", "id", "s", "d", "eid", "id", "node ID"),
        ("pagerank", "pagerank", "s", "d", "eid", None, "node ID"),
        ("hits", "authorities", "s", "d", "eid", None, "node ID"),
    ],
)
def test_networkx_write_back_refuses_to_overwrite_a_bound_column(
    engine, write_back, alg, node, src, dst, edge_id, out_col, role
):
    nodes = _framed(pd.DataFrame({node: [1, 2, 3]}), engine)
    edges = _framed(pd.DataFrame({src: [1, 2], dst: [2, 3], edge_id or "eid": [7, 8]}), engine)
    g = graphistry.nodes(nodes, node).edges(edges, src, dst, edge_id)

    with pytest.raises((ValueError, GFQLValidationError), match=f"would overwrite the bound {role} column"):
        _WRITE_BACKS[write_back](g, alg, out_col)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("write_back", sorted(_WRITE_BACKS))
@pytest.mark.parametrize("out_col", ["score", "eid"])
def test_networkx_edge_write_back_replaces_an_ordinary_column(engine, write_back, out_col):
    edges = pd.concat([_PARALLEL_EDGES, _REVERSE_EDGE], ignore_index=True).assign(score=-1.0)
    frame = edges.copy()
    frame.index = [10, 3, 3, 7, 0, 3, 42]
    g = graphistry.nodes(_framed(pd.DataFrame({"id": [1, 2, 3, 4]}), engine), "id").edges(_framed(frame, engine), "s", "d")

    out_edges = _WRITE_BACKS[write_back](g, "edge_betweenness_centrality", out_col)._edges

    kept = [col for col in edges.columns if col != out_col]
    assert {col: out_edges[col].to_list() for col in kept} == edges[kept].to_dict("list")
    scores = nx.edge_betweenness_centrality(_graph_of(edges, True))
    assert out_edges[out_col].to_list() == [scores[(s, d)] for s, d in zip(edges["s"], edges["d"])]


def _graph_of(edges: pd.DataFrame, directed: bool):
    graph = nx.DiGraph() if directed else nx.Graph()
    graph.add_nodes_from([1, 2, 3, 4])
    graph.add_edges_from(zip(edges["s"], edges["d"]))
    return graph


def _edge_score(scores, s, d, directed):
    return scores[(s, d)] if directed else scores.get((s, d), scores.get((d, s)))


def test_compute_networkx_k_core_projects_graph_and_preserves_attrs():
    g = _graph(
        pd.DataFrame(
            {
                "s": ["a", "b", "c", "c"],
                "d": ["b", "c", "a", "d"],
                "edge_attr": [10, 20, 30, 40],
            }
        )
    )

    g2 = g.compute_networkx("k_core", params={"k": 2}, directed=False)

    assert set(g2._nodes[g2._node]) == {"a", "b", "c"}
    assert set(g2._edges["edge_attr"]) == {10, 20, 30}


@pytest.mark.skipif(not CUDF_LANE, reason="cudf tests need TEST_CUDF=1")
def test_compute_networkx_cudf_input_restores_cudf_engine():
    cudf = pytest.importorskip("cudf")
    g = graphistry.edges(cudf.DataFrame({"s": ["a", "b", "c"], "d": ["b", "c", "a"]}), "s", "d").materialize_nodes()

    g2 = g.compute_networkx("degree_centrality", out_col="degree_score", directed=False)

    assert isinstance(g2._nodes, cudf.DataFrame)
    assert isinstance(g2._edges, cudf.DataFrame)
    assert set(g2._nodes["degree_score"].to_arrow().to_pylist()) == {1.0}


def test_compute_networkx_rejects_unknown_algorithm():
    g = _graph(pd.DataFrame({"s": ["a"], "d": ["b"]}))

    with pytest.raises(ValueError, match="Unsupported NetworkX algorithm"):
        g.compute_networkx("not_an_algorithm")


def test_compute_networkx_rejects_unsupported_params_for_no_param_algorithm():
    g = _graph(pd.DataFrame({"s": ["a"], "d": ["b"]}))

    with pytest.raises(ValueError, match="unsupported algorithm parameters"):
        g.compute_networkx("degree_centrality", params={"weight": "w"})


def test_compute_networkx_rejects_out_col_for_multi_and_graph_results():
    g = _graph(pd.DataFrame({"s": ["a"], "d": ["b"]}))

    with pytest.raises(ValueError, match="multi-column algorithms"):
        g.compute_networkx("hits", out_col="score")
    with pytest.raises(ValueError, match="graph-returning algorithms"):
        g.compute_networkx("k_core", out_col="core")


def test_compute_networkx_exported_allowlist_includes_gfql_networkx_surface():
    assert set(compute_algs) == set(NETWORKX_PROCEDURES)


def test_compute_networkx_missing_dependency_names_published_distribution(monkeypatch):
    monkeypatch.setitem(sys.modules, "networkx", None)
    g = _graph(pd.DataFrame({"s": ["a"], "d": ["b"]}))

    with pytest.raises(ImportError) as excinfo:
        g.compute_networkx("degree_centrality")

    assert "install graphistry[networkx]" in str(excinfo.value)
    assert "pygraphistry[" not in str(excinfo.value)


_PAGERANK_PARAMS = {"tol": 1e-12, "max_iter": 500}

_PAGERANK_CASES = [
    ([0], [(0, 0)], False, {0: 1.0}),
    (
        [0, 1, 2],
        [(0, 0), (0, 1)],
        False,
        {0: 0.6038351693182216, 1: 0.32639738882131336, 2: 0.06976744186046513},
    ),
    (
        [0, 1, 2, 3],
        [(0, 0), (0, 1), (2, 3)],
        False,
        {0: 0.32456140350824214, 1: 0.17543859649175797, 2: 0.25, 3: 0.25},
    ),
    (
        [0, 1, 2],
        [(0, 0), (0, 0), (0, 1), (0, 1)],
        False,
        {0: 0.6038351693182216, 1: 0.32639738882131336, 2: 0.06976744186046513},
    ),
    (
        [0, 1, 2],
        [(0, 0), (0, 1)],
        True,
        {0: 0.3883495145630345, 1: 0.3883495145630345, 2: 0.22330097087393064},
    ),
    (
        [0, 1, 2],
        [(0, 1), (1, 2)],
        False,
        {0: 0.2567567567564252, 1: 0.4864864864871495, 2: 0.2567567567564252},
    ),
]


@pytest.mark.parametrize("nodes,edges,directed,expected", _PAGERANK_CASES)
def test_compute_networkx_pagerank_undirected_self_loops(nodes, edges, directed, expected):
    g = graphistry.nodes(pd.DataFrame({"id": nodes}), "id").edges(
        pd.DataFrame({"s": [s for s, _ in edges], "d": [d for _, d in edges]}), "s", "d"
    )

    values = _node_values(
        g.compute_networkx("pagerank", out_col="pr", directed=directed, params=_PAGERANK_PARAMS),
        "pr",
    )

    assert values.keys() == expected.keys()
    for node, score in expected.items():
        assert values[node] == pytest.approx(score, abs=1e-9)
    assert sum(values.values()) == pytest.approx(1.0, abs=1e-9)


def test_compute_networkx_pagerank_self_loop_ranking_polars():
    pl = pytest.importorskip("polars")
    g = graphistry.nodes(pl.DataFrame({"id": [0, 1, 2, 3]}), "id").edges(
        pl.DataFrame({"s": [0, 0, 2], "d": [0, 1, 3]}), "s", "d"
    )

    g2 = g.compute_networkx("pagerank", out_col="pr", directed=False, params=_PAGERANK_PARAMS)
    values = dict(zip(g2._nodes["id"].to_list(), g2._nodes["pr"].to_list()))

    assert values[0] == pytest.approx(0.32456140350824214, abs=1e-9)
    assert values[0] > values[2] == pytest.approx(0.25, abs=1e-9)
    assert sum(values.values()) == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("scores_fn", [_plugin_pagerank_scores, _gfql_pagerank_scores])
def test_networkx_pagerank_scores_undirected_self_loop(scores_fn):
    graph = nx.Graph()
    graph.add_nodes_from([0, 1, 2, 3])
    graph.add_edges_from([(0, 0), (0, 1), (2, 3)])

    values = scores_fn(graph, **_PAGERANK_PARAMS)

    assert values[0] == pytest.approx(0.32456140350824214, abs=1e-9)
    assert values[1] == pytest.approx(0.17543859649175797, abs=1e-9)
    assert values[2] == pytest.approx(0.25, abs=1e-9)
    assert sum(values.values()) == pytest.approx(1.0, abs=1e-9)


def test_compute_networkx_edge_output_named_self():
    edges = pd.DataFrame({"s": [1, 1, 2], "d": [2, 2, 3], "tag": [11, 22, 33]}, index=[7, 2, 7])
    graph = graphistry.nodes(pd.DataFrame({"id": [1, 2, 3]}), "id").edges(edges, "s", "d")
    result = graph.compute_networkx("edge_betweenness_centrality", out_col="self", directed=True)
    pd.testing.assert_frame_equal(result._edges.drop(columns=["self"]), edges)
    assert result._edges["self"].tolist() == pytest.approx([1 / 3] * 3)
    assert "self" not in edges.columns


@pytest.mark.parametrize("ids", [[1, 2], ["a", "b"], []], ids=["numbers", "text", "empty"])
@pytest.mark.parametrize("kind", ["Graph", "DiGraph", "MultiGraph", "MultiDiGraph"])
def test_from_networkx_without_edges_has_the_endpoint_columns(kind, ids):
    native = getattr(nx, kind)()
    native.add_nodes_from(ids)
    graph = graphistry.bind().from_networkx(native)
    assert list(graph._edges.columns) == [graph._source, graph._destination]
    assert list(graph._nodes.columns) == [graph._node]
    assert graph._nodes[graph._node].tolist() == ids
    assert len(graph.gfql([n(), e_forward(), n()])._nodes) == 0
    assert len(graph.gfql("MATCH (a)-[r]->(b) RETURN a")._nodes) == 0
    assert graph.get_degrees()._nodes["degree"].tolist() == [0] * len(ids)


def test_from_networkx_without_edges_uses_the_bound_names():
    native = nx.Graph()
    native.add_node("a", color="red")
    graph = graphistry.bind(source="from", destination="to", node="name").from_networkx(native)
    assert list(graph._edges.columns) == ["from", "to"]
    assert graph._nodes.to_dict("records") == [{"name": "a", "color": "red"}]


@pytest.mark.parametrize("column", ["n", "id"])
@pytest.mark.parametrize("ids, properties", [
    ([1, 2], ["a", "b"]),
    (["a", "b"], [1, 2]),
    ([1, 2], [3, 4]),
])
def test_edgeless_endpoint_types_follow_restored_ids(column, ids, properties):
    nx = pytest.importorskip("networkx")
    graph = nx.MultiDiGraph()
    for key, prop in zip(ids, properties):
        graph.add_node(key, **{column: prop})
    result = graphistry.bind(node=column).from_networkx(graph)
    assert result._nodes[column].tolist() == ids
    assert result._nodes[column + "_property"].tolist() == properties
    assert result._edges.empty
    for endpoint in (result._source, result._destination):
        assert result._edges[endpoint].dtype == result._nodes[column].dtype


@pytest.mark.parametrize("filled", [False, True])
@pytest.mark.parametrize("attribute", [None, 1.5])
def test_partial_node_attribute_collision_preserves_large_ids(filled, attribute):
    nx = pytest.importorskip("networkx")
    ids = [2**53 + offset for offset in (1, 3, 5)]
    graph = nx.MultiDiGraph()
    graph.add_nodes_from(ids)
    graph.nodes[ids[1]]["id"] = attribute
    if filled:
        graph.add_edge(ids[0], ids[-1])
    result = graphistry.bind(node="id").from_networkx(graph)
    assert result._nodes["id"].tolist() == ids
    if attribute is None:
        assert result._nodes["id_property"].isna().all()
    else:
        assert result._nodes["id_property"].iloc[1] == attribute
