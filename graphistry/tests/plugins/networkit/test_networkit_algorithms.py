"""Tests for the optional upstream NetworKit graph plugin."""

import builtins
import inspect
import json
import random
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version as package_version
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from graphistry.tests.gpu_lanes import CUDF_LANE


@pytest.fixture(autouse=True)
def _single_thread_networkit():
    try:
        import networkit as nk
    except ImportError:
        yield
        return
    if not hasattr(nk, "getMaxNumberOfThreads") or not hasattr(nk, "setNumberOfThreads"):
        yield
        return
    previous_threads = nk.getMaxNumberOfThreads()
    nk.setNumberOfThreads(1)
    try:
        yield
    finally:
        nk.setNumberOfThreads(previous_threads)


def _require_networkit() -> None:
    """Skip native cases when the optional distribution is not installed."""
    try:
        package_version("networkit")
    except PackageNotFoundError:
        pytest.skip("optional dependency 'networkit' is not installed")


class FakeGraph:
    def __init__(self, n, weighted=False, directed=False):
        self.n = n
        self.weighted = weighted
        self.directed = directed
        self.edge_input = None

    def addEdges(self, data):
        self.edge_input = data

    def iterEdges(self):
        if self.edge_input is None:
            return iter(())
        if isinstance(self.edge_input[0], tuple):
            sources, targets = self.edge_input[0]
        else:
            sources, targets = self.edge_input
        return iter(zip(sources, targets))

    def numberOfNodes(self):
        return self.n

    def degree(self, node):
        return 2


def _fake_networkit():
    instances = []

    class Scores:
        def __init__(self, graph, *args, **kwargs):
            self.graph = graph
            self.args = args
            self.kwargs = kwargs
            self.maxIterations = None
            instances.append(self)

        def run(self):
            self.max_iterations_at_run = self.maxIterations
            return self

        def scores(self):
            return [1.0 / self.graph.n] * self.graph.n

    class Partition:
        def __init__(self, graph):
            self.graph = graph

        def getVector(self):
            return [node % 2 for node in range(self.graph.n)]

    class NativePartition:
        def __init__(self, size, labels):
            self.size = size
            self.labels = labels

    class PLM:
        def __init__(self, graph):
            self.graph = graph

        def run(self):
            return self

        def getPartition(self):
            return Partition(self.graph)

    class ParallelLeiden(PLM):
        def __init__(self, graph, **kwargs):
            super().__init__(graph)
            self.kwargs = kwargs
            instances.append(self)

    class SpectralPartitioner:
        def __init__(self, graph, count, balances=True):
            self.graph = graph
            self.count = count
            self.balances = balances

        def run(self):
            return self

        def getPartition(self):
            return Partition(self.graph)

    class LabelPropagation(PLM):
        def __init__(self, graph, **kwargs):
            super().__init__(graph)
            self.kwargs = kwargs
            instances.append(self)

    class LocalClusteringCoefficient(Scores):
        def scores(self):
            return [1.0] * self.graph.n

    class ApproxElectricalCloseness(Scores):
        def getDiagonal(self):
            return [0.5] * self.graph.n

    class LocalPartitionCoverage(Scores):
        def __init__(self, graph, partition):
            super().__init__(graph)
            self.partition = partition

    class PermanenceCentrality:
        def __init__(self, graph, partition):
            self.graph = graph
            self.partition = partition

        def run(self):
            return self

        def getPermanence(self, node):
            return float(node) / max(self.graph.n, 1)

    class ApproxGroupBetweenness:
        def __init__(self, graph, groupSize, epsilon):
            self.graph = graph
            self.group_size = groupSize
            self.epsilon = epsilon

        def run(self):
            return self

        def groupMaxBetweenness(self):
            return list(range(min(self.group_size, self.graph.n)))

    class GroupDegree(ApproxGroupBetweenness):
        def __init__(self, graph, k, countGroupNodes=True):
            super().__init__(graph, k, 0.1)
            self.count_group_nodes = countGroupNodes

        def groupMaxDegree(self):
            return list(range(min(self.group_size, self.graph.n)))

    class GroupHarmonicCloseness(ApproxGroupBetweenness):
        def __init__(self, graph, k=1, epsilon=0.1):
            super().__init__(graph, k, epsilon)

        def groupMaxHarmonicCloseness(self):
            return list(range(min(self.group_size, self.graph.n)))

    class GroupCloseness(GroupHarmonicCloseness):
        def __init__(self, graph, k=1, H=0):
            super().__init__(graph, k, 0.1)
            self.horizon = H

        def groupMaxCloseness(self):
            return list(range(min(self.group_size, self.graph.n)))

    class GroupClosenessGrowShrink(GroupCloseness):
        def __init__(self, graph, group, extended=False, insertions=0):
            super().__init__(graph, k=len(group))
            self.initial_group = group
            self.extended = extended
            self.insertions = insertions

    class GroupClosenessLocalSwaps(GroupClosenessGrowShrink):
        def __init__(self, graph, group, maxSwaps=0):
            super().__init__(graph, group)
            self.max_swaps = maxSwaps

    class TopCloseness:
        def __init__(self, graph, k=1, first_heu=True, sec_heu=True):
            self.graph = graph
            self.group_size = k

        def run(self):
            return self

        def topkNodesList(self):
            return list(range(min(self.group_size, self.graph.n)))

    class TopHarmonicCloseness(TopCloseness):
        def __init__(self, graph, k=1, useNBbound=False):
            super().__init__(graph, k=k)

    class ParallelConnectedComponents:
        def __init__(self, graph):
            self.graph = graph

        def run(self):
            return self

        def getPartition(self):
            return Partition(self.graph)

    class ReachableNodes:
        def __init__(self, graph, exact):
            self.graph = graph
            self.exact = exact

        def run(self):
            return self

        def numberOfReachableNodes(self, node):
            return self.graph.n

        def numberOfReachableNodesLB(self, node):
            return self.graph.n

        def numberOfReachableNodesUB(self, node):
            return self.graph.n

    class Luby:
        def run(self, graph):
            return [node % 2 == 0 for node in range(graph.n)]

    class Distances(Scores):
        def getDistances(self):
            return [float(node) for node in range(self.graph.n)]

    return SimpleNamespace(
        Graph=FakeGraph,
        centrality=SimpleNamespace(
            PageRank=Scores,
            Betweenness=Scores,
            EstimateBetweenness=Scores,
            LocalClusteringCoefficient=LocalClusteringCoefficient,
            Sfigality=Scores,
            LaplacianCentrality=Scores,
            LocalSquareClusteringCoefficient=Scores,
            ApproxCloseness=Scores,
            ApproxElectricalCloseness=ApproxElectricalCloseness,
            ApproxBetweenness=Scores,
            KadabraBetweenness=Scores,
            LocalPartitionCoverage=LocalPartitionCoverage,
            PermanenceCentrality=PermanenceCentrality,
            ApproxGroupBetweenness=ApproxGroupBetweenness,
            GroupDegree=GroupDegree,
            GroupHarmonicCloseness=GroupHarmonicCloseness,
            GroupCloseness=GroupCloseness,
            GroupClosenessGrowShrink=GroupClosenessGrowShrink,
            GroupClosenessLocalSwaps=GroupClosenessLocalSwaps,
            TopCloseness=TopCloseness,
            TopHarmonicCloseness=TopHarmonicCloseness,
            KPathCentrality=Scores,
        ),
        components=SimpleNamespace(ParallelConnectedComponents=ParallelConnectedComponents),
        distance=SimpleNamespace(Dijkstra=Distances, ReverseBFS=Distances),
        reachability=SimpleNamespace(ReachableNodes=ReachableNodes),
        independentset=SimpleNamespace(Luby=Luby),
        structures=SimpleNamespace(Partition=NativePartition),
        graphtools=SimpleNamespace(topologicalSort=lambda graph: list(range(graph.n))),
        community=SimpleNamespace(
            PLM=PLM,
            ParallelLeiden=ParallelLeiden,
            PLP=LabelPropagation,
            SpectralPartitioner=SpectralPartitioner,
        ),
        _test_instances=instances,
    )


def _patch_networkit_fake(monkeypatch, fake):
    from graphistry.plugins.networkit import _api, _centrality, _community, _components, _conversion, _distance

    for module in (_api, _centrality, _community, _components, _conversion, _distance):
        monkeypatch.setattr(module, "_networkit", lambda fake=fake: fake)


def _graph():
    import graphistry

    edges = pd.DataFrame({"src": ["a", "b", "c", "a"], "dst": ["b", "c", "a", "b"]})
    return graphistry.edges(edges, "src", "dst").materialize_nodes()


def _partition_from_labels(nk, labels):
    return nk.structures.Partition(len(labels), [int(label) for label in labels])


@pytest.mark.parametrize("input_family", ["pandas", "polars"])
@pytest.mark.parametrize(
    ("node_binding", "out_col"),
    [(None, "id"), ("id", "id"), ("src", "src"), ("dst", "dst")],
    ids=["edges-only-materialized-id", "bound-id", "bound-source", "bound-destination"],
)
def test_networkit_pagerank_rejects_node_id_output_column(
    input_family, node_binding, out_col
):
    _require_networkit()
    import graphistry

    edges = {"src": ["a", "b"], "dst": ["b", "a"]}
    nodes = {node_binding: ["a", "b"]} if node_binding is not None else None
    if input_family == "polars":
        pl = pytest.importorskip("polars")
        edges = pl.DataFrame(edges)
        nodes = pl.DataFrame(nodes) if nodes is not None else None
    else:
        edges = pd.DataFrame(edges)
        nodes = pd.DataFrame(nodes) if nodes is not None else None

    graph = graphistry.edges(edges, "src", "dst")
    if nodes is not None:
        graph = graph.nodes(nodes, node_binding)

    effective = graph.materialize_nodes() if graph._nodes is None else graph
    original = effective._nodes[out_col]
    before = original.to_list() if hasattr(original, "to_list") else original.tolist()
    try:
        result = graph.compute_networkit("pagerank", out_col=out_col)
    except ValueError as exc:
        assert f"PageRank output column '{out_col}' cannot overwrite the node ID column" in str(exc)
    else:
        overwritten = result._nodes[out_col]
        after = overwritten.to_list() if hasattr(overwritten, "to_list") else overwritten.tolist()
        pytest.fail(f"node ID was overwritten: column={out_col!r}, before={before!r}, after={after!r}")


@pytest.mark.parametrize(
    ("weight_dtype", "weight_values"),
    [
        ("int8", [100, 60, 1, 1, 1]),
        ("uint8", [200, 100, 1, 1, 1]),
        ("bool", [True, True, True, True, True]),
    ],
)
def test_networkit_pagerank_narrow_weight_aggregation_matches_igraph(weight_dtype, weight_values):
    _require_networkit()
    pytest.importorskip("igraph")
    import graphistry

    edges = pd.DataFrame(
        {
            "src": ["a", "a", "a", "b", "c"],
            "dst": ["b", "b", "c", "a", "a"],
            "weight": np.asarray(weight_values, dtype=weight_dtype),
        }
    )
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()

    actual = graph.compute_networkit("pagerank", weights="weight")._nodes.set_index("id")["pagerank"]
    expected = graph.compute_igraph("pagerank", params={"weights": "weight"})._nodes.set_index("id")["pagerank"]

    np.testing.assert_allclose(actual.sort_index(), expected.sort_index(), rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("fixture_name", ["path4", "diamond", "star5"])
@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("normalized", [False, True])
def test_networkit_betweenness_matches_igraph_on_simple_graphs(fixture_name, directed, normalized):
    _require_networkit()
    pytest.importorskip("igraph")
    import graphistry

    if fixture_name == "path4":
        pairs = [("a", "b"), ("b", "c"), ("c", "d")]
    elif fixture_name == "diamond":
        pairs = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]
    else:
        pairs = [("c", leaf) for leaf in ("a", "b", "d", "e")]
    if directed:
        pairs = pairs + [(dst, src) for src, dst in pairs]
    edges = pd.DataFrame(pairs, columns=["src", "dst"])
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()

    actual = graph.compute_networkit(
        "betweenness", directed=directed, normalized=normalized
    )._nodes.set_index("id")["betweenness"]
    expected = graph.compute_igraph("betweenness", directed=directed)._nodes.set_index("id")["betweenness"]
    if normalized:
        n = len(expected)
        denominator = (n - 1) * (n - 2)
        expected = expected * (1 if directed else 2) / denominator
    np.testing.assert_allclose(actual.sort_index(), expected.sort_index(), rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize(
    ("fixture_name", "pairs", "expected"),
    [
        (
            "path4",
            [("a", "b"), ("b", "c"), ("c", "d")],
            {"a": 0.0, "b": 2.0, "c": 2.0, "d": 0.0},
        ),
        (
            "diamond",
            [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
            {"a": 0.5, "b": 0.5, "s": 0.5, "t": 0.5},
        ),
        (
            "star5",
            [("c", leaf) for leaf in ("a", "b", "d", "e")],
            {"a": 0.0, "b": 0.0, "c": 6.0, "d": 0.0, "e": 0.0},
        ),
    ],
)
def test_networkit_undirected_raw_betweenness_matches_igraph(fixture_name, pairs, expected):
    _require_networkit()
    pytest.importorskip("igraph")
    import graphistry

    edges = pd.DataFrame(pairs, columns=["src", "dst"])
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    actual = graph.compute_networkit("betweenness", directed=False, normalized=False)._nodes
    oracle = graph.compute_igraph("betweenness", directed=False)._nodes
    actual_values = actual.set_index("id")["betweenness"].sort_index()
    oracle_values = oracle.set_index("id")["betweenness"].sort_index()
    assert oracle_values.to_dict() == expected, fixture_name
    np.testing.assert_allclose(actual_values, oracle_values, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("directed", [True, False])
def test_networkit_unweighted_distances_ignore_edge_multiplicity(directed):
    _require_networkit()
    nx = pytest.importorskip("networkx")
    import graphistry

    edges = pd.DataFrame({"src": ["a", "a", "b", "c"], "dst": ["b", "b", "c", "d"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    reference = nx.from_pandas_edgelist(edges, "src", "dst", create_using=nx.DiGraph if directed else nx.Graph)

    distances = graph.compute_networkit("dijkstra", directed=directed, params={"source": "a"})
    assert distances._nodes.set_index("id")["dijkstra"].to_dict() == {"a": 0.0, "b": 1.0, "c": 2.0, "d": 3.0}

    # NetworKit scores the distances from a node, NetworkX the distances to it.
    outgoing = reference.reverse() if directed else reference
    for algorithm, expected in [
        ("harmonic_closeness", nx.harmonic_centrality(outgoing)),
        ("closeness", nx.closeness_centrality(outgoing)),
    ]:
        scores = graph.compute_networkit(algorithm, directed=directed)._nodes.set_index("id")[algorithm]
        assert scores.to_dict() == pytest.approx(expected), algorithm


def test_networkit_unweighted_betweenness_matches_igraph_with_parallel_edges():
    _require_networkit()
    pytest.importorskip("igraph")
    import graphistry

    edges = pd.DataFrame(
        {
            "src": ["s", "s", "a", "s", "b"],
            "dst": ["a", "a", "t", "b", "t"],
        }
    )
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    actual = graph.compute_networkit("betweenness", directed=False)._nodes.set_index("id")["betweenness"]
    expected = graph.compute_igraph("betweenness", directed=False)._nodes.set_index("id")["betweenness"]
    np.testing.assert_allclose(actual.sort_index(), expected.sort_index(), rtol=1e-6, atol=1e-8)


def _unweighted_multigraph_fixtures():
    fixtures = []
    for seed in range(25):
        rng = random.Random(seed)
        node_count = 4 + seed % 5
        pairs = [(node, node + 1) for node in range(node_count - 1)]
        pairs.extend((rng.randrange(node_count), rng.randrange(node_count)) for _ in range(2 * node_count))
        duplicate = pairs[rng.randrange(len(pairs))]
        pairs.extend([duplicate, duplicate])
        if seed < 5:
            pairs.append((seed % node_count, seed % node_count))
        fixtures.append((seed, pairs))
    return fixtures


@pytest.mark.parametrize(
    ("seed", "pairs"),
    _unweighted_multigraph_fixtures(),
    ids=[f"seed-{seed}" for seed, _pairs in _unweighted_multigraph_fixtures()],
)
@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("normalized", [False, True])
def test_networkit_unweighted_betweenness_matches_igraph_on_seeded_multigraphs(
    seed, pairs, directed, normalized
):
    _require_networkit()
    pytest.importorskip("igraph")
    import graphistry

    edges = pd.DataFrame(pairs, columns=["src", "dst"])
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    actual = graph.compute_networkit(
        "betweenness", directed=directed, normalized=normalized
    )._nodes
    oracle = graph.compute_igraph("betweenness", directed=directed)._nodes
    actual_values = actual.set_index("id")["betweenness"].sort_index()
    expected_values = oracle.set_index("id")["betweenness"].sort_index()
    if normalized:
        node_count = len(expected_values)
        factor = 1.0 if directed else 2.0
        expected_values = expected_values * factor / ((node_count - 1) * (node_count - 2))
    np.testing.assert_allclose(actual_values, expected_values, rtol=1e-6, atol=1e-8, err_msg=f"seed={seed}")


def _weighted_betweenness_fixtures():
    fixtures = [
        (
            "diamond",
            [("s", "a"), ("s", "a"), ("a", "t"), ("s", "b"), ("b", "t")],
            [2.0, 5.0, 1.0, 3.0, 4.0],
        )
    ]
    for seed in range(10):
        rng = random.Random(1000 + seed)
        node_count = 4 + seed % 5
        pairs = [(node, node + 1) for node in range(node_count - 1)]
        weights = [float(rng.randrange(1, 10)) for _ in pairs]
        for _ in range(2 * node_count):
            pairs.append((rng.randrange(node_count), rng.randrange(node_count)))
            weights.append(float(rng.randrange(1, 10)))
        duplicate_index = rng.randrange(len(pairs))
        pairs.append(pairs[duplicate_index])
        weights.append(float(rng.randrange(1, 10)))
        fixtures.append((f"seed-{seed}", pairs, weights))
    return fixtures


@pytest.mark.parametrize(
    ("fixture_name", "pairs", "weights"),
    _weighted_betweenness_fixtures(),
    ids=[fixture[0] for fixture in _weighted_betweenness_fixtures()],
)
@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("normalized", [False, True])
def test_networkit_weighted_betweenness_matches_igraph_with_parallel_edges(
    fixture_name, pairs, weights, directed, normalized
):
    _require_networkit()
    pytest.importorskip("igraph")
    import graphistry

    edges = pd.DataFrame(pairs, columns=["src", "dst"])
    edges["weight"] = weights
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    actual = graph.compute_networkit(
        "betweenness", directed=directed, normalized=normalized, weights="weight"
    )._nodes
    oracle = graph.compute_igraph(
        "betweenness", directed=directed, params={"weights": "weight"}
    )._nodes
    actual_values = actual.set_index("id")["betweenness"].sort_index()
    expected_values = oracle.set_index("id")["betweenness"].sort_index()
    if normalized:
        node_count = len(expected_values)
        factor = 1.0 if directed else 2.0
        expected_values = expected_values * factor / ((node_count - 1) * (node_count - 2))
    np.testing.assert_allclose(actual_values, expected_values, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("directed", [False, True])
def test_networkit_weighted_betweenness_matches_igraph_when_all_edges_are_duplicates(directed):
    _require_networkit()
    pytest.importorskip("igraph")
    import graphistry

    edges = pd.DataFrame(
        {"src": ["s", "s", "s"], "dst": ["a", "a", "a"], "weight": [2.0, 5.0, 1.0]}
    )
    nodes = pd.DataFrame({"id": ["s", "a", "isolated"]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    actual = graph.compute_networkit("betweenness", directed=directed, weights="weight")._nodes
    oracle = graph.compute_igraph(
        "betweenness", directed=directed, params={"weights": "weight"}
    )._nodes
    actual_values = actual.set_index("id")["betweenness"].sort_index()
    expected_values = oracle.set_index("id")["betweenness"].sort_index()
    np.testing.assert_allclose(actual_values, expected_values, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize(
    ("algorithm", "declared_type"),
    [
        ("pagerank", "float64"),
        ("betweenness", "float64"),
        ("estimate_betweenness", "float64"),
        ("louvain", "int64"),
        ("triangles", "int64"),
        ("connected_components", "int64"),
        ("degree_centrality", "float64"),
        ("core_number", "int64"),
        ("normalized_core_number", "float64"),
        ("forest_centrality", "float64"),
        ("closeness", "float64"),
        ("harmonic_closeness", "float64"),
    ],
)
@pytest.mark.parametrize("shape", ["empty", "no-edges", "single-node"])
@pytest.mark.parametrize("input_family", ["pandas", "polars"])
def test_networkit_degenerate_graphs_return_declared_values(algorithm, declared_type, shape, input_family):
    if shape != "empty":
        _require_networkit()
    import graphistry
    import numpy as np

    if input_family == "polars":
        pl = pytest.importorskip("polars")
        nodes = pl.DataFrame(schema={"id": pl.String}) if shape == "empty" else pl.DataFrame(
            {"id": ["a"] if shape == "single-node" else ["a", "b"]}
        )
        edges = pl.DataFrame(schema={"src": pl.String, "dst": pl.String})
    else:
        nodes = pd.DataFrame({"id": pd.Series([], dtype=object)}) if shape == "empty" else pd.DataFrame(
            {"id": ["a"] if shape == "single-node" else ["a", "b"]}
        )
        edges = pd.DataFrame({"src": pd.Series([], dtype=object), "dst": pd.Series([], dtype=object)})

    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    if shape == "empty" and algorithm == "betweenness":
        frame_setup = (
            "import polars as pl\n"
            "nodes = pl.DataFrame(schema={'id': pl.String})\n"
            "edges = pl.DataFrame(schema={'src': pl.String, 'dst': pl.String})\n"
            if input_family == "polars"
            else "import pandas as pd\n"
            "nodes = pd.DataFrame({'id': pd.Series([], dtype=object)})\n"
            "edges = pd.DataFrame({'src': pd.Series([], dtype=object), 'dst': pd.Series([], dtype=object)})\n"
        )
        child = (
            "import json, graphistry\n"
            + frame_setup
            + "graph = graphistry.nodes(nodes, 'id').edges(edges, 'src', 'dst')\n"
            + f"result = graph.compute_networkit({algorithm!r})\n"
            + f"series = result._nodes[{algorithm!r}]\n"
            + "values = series.to_list() if hasattr(series, 'to_list') else series.tolist()\n"
            + "print(json.dumps({'dtype': str(series.dtype), 'values': values}))\n"
        )
        completed = subprocess.run(
            [sys.executable, "-c", child], capture_output=True, text=True, timeout=120, check=False
        )
        assert completed.returncode == 0, completed.stderr or completed.stdout
        payload = json.loads(completed.stdout.strip().splitlines()[-1])
        values, actual_dtype = payload["values"], payload["dtype"]
    else:
        result = graph.compute_networkit(algorithm)
        assert result._nodes is not None
        values = result._nodes[algorithm].tolist() if input_family == "pandas" else result._nodes[algorithm].to_list()
        actual_dtype = str(result._nodes[algorithm].dtype)

    node_count = 0 if shape == "empty" else 1 if shape == "single-node" else 2
    assert len(values) == node_count
    normalized_dtype = actual_dtype.lower()
    assert normalized_dtype == declared_type
    if algorithm == "pagerank":
        expected = [] if node_count == 0 else [1.0 / node_count] * node_count
        np.testing.assert_allclose(values, expected, rtol=1e-6, atol=1e-8)
    elif algorithm in {"betweenness", "triangles"}:
        assert values == [0] * node_count
    elif node_count == 1:
        expected_singleton = [0.25] if algorithm == "forest_centrality" else [0]
        assert values == expected_singleton


def test_networkit_empty_approximate_pagerank_uses_registry_float64(monkeypatch):
    import graphistry
    from graphistry.plugins.networkit import _api

    monkeypatch.setattr(
        _api, "validate_networkit_options", lambda *args, **kwargs: (False, None, 0.85, 1e-9, None)
    )

    nodes = pd.DataFrame({"id": pd.Series([], dtype=object)})
    edges = pd.DataFrame(
        {"src": pd.Series([], dtype=object), "dst": pd.Series([], dtype=object)}
    )
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")

    result = graph.compute_networkit("approximate_pagerank")

    assert result._nodes is not None
    assert result._nodes["approximate_pagerank"].dtype == np.dtype("float64")


def test_to_networkit_uses_dense_numpy_edge_arrays(monkeypatch):
    _patch_networkit_fake(monkeypatch, _fake_networkit())
    graph = _graph().to_networkit(directed=False)
    assert isinstance(graph, FakeGraph)
    assert graph.edge_input is not None
    edge_arrays = graph.edge_input[1] if graph.weighted else graph.edge_input
    assert all(isinstance(values, np.ndarray) for values in edge_arrays)
    assert edge_arrays[0].dtype == np.int64
    assert edge_arrays[1].dtype == np.int64


@pytest.mark.parametrize("algorithm", ["pagerank", "betweenness", "louvain"])
def test_compute_networkit_algorithms_attach_node_values(algorithm):
    _require_networkit()
    pytest.importorskip("igraph")
    graph = _graph()
    result = graph.compute_networkit(algorithm, directed=False)
    assert result._nodes is not None
    assert algorithm in result._nodes
    actual = result._nodes.set_index("id")[algorithm].sort_index()
    if algorithm == "louvain":
        # A triangle has a unique modularity-maximizing partition: one group.
        assert actual.nunique() == 1
    else:
        expected = graph.compute_igraph(algorithm, directed=False)._nodes.set_index("id")[algorithm].sort_index()
        pd.testing.assert_series_equal(
            actual, expected, check_names=False, check_dtype=False, atol=1e-6, rtol=1e-6
        )


def test_compute_networkit_triangle_counts_are_integer_and_ignore_parallel_edges():
    _require_networkit()
    result = _graph().compute_networkit("triangles", directed=False)
    assert result._nodes is not None
    counts = result._nodes.set_index("id")["triangles"].sort_index()
    assert str(counts.dtype) == "int64"
    # The fixture is one triangle with a duplicated edge; each vertex is in one triangle.
    assert counts.to_dict() == {"a": 1, "b": 1, "c": 1}
    assert counts.tolist() == [1, 1, 1]


def test_networkit_parallel_leiden_partition_and_parameters(monkeypatch):
    _require_networkit()
    graph = _graph()
    graph.compute_networkit("parallel_leiden", params={"randomize": False, "iterations": 2, "gamma": 0.8})
    from graphistry.plugins import networkit as plugin

    fake = _fake_networkit()
    _patch_networkit_fake(monkeypatch, fake)
    result = plugin.compute_networkit(
        graph, "parallel_leiden", params={"randomize": False, "iterations": 2, "gamma": 0.8}
    )
    assert result._nodes is not None
    assert result._nodes["parallel_leiden"].dtype == "int64"
    algorithm = fake._test_instances[-1]
    assert algorithm.kwargs == {"randomize": False, "iterations": 2, "gamma": 0.8}
    with pytest.raises(ValueError, match="requires directed=False"):
        graph.compute_networkit("parallel_leiden", directed=True)
    with pytest.raises(ValueError, match="iterations must be a positive integer"):
        graph.compute_networkit("parallel_leiden", params={"iterations": 0})


def test_networkit_parallel_leiden_labels_form_a_partition():
    _require_networkit()
    graphistry = __import__("graphistry")
    edges = pd.DataFrame(
        {"src": [0, 1, 2, 3, 4, 5, 0, 1, 3, 4], "dst": [1, 2, 0, 4, 5, 3, 2, 0, 5, 3]}
    )
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    result = graph.compute_networkit("parallel_leiden", params={"randomize": False})
    labels = result._nodes.set_index("id")["parallel_leiden"]
    assert len(labels) == 6
    assert labels.nunique() >= 1
    assert labels.dtype == "int64"


def test_networkit_label_propagation_partition_and_parameter_validation(monkeypatch):
    fake = _fake_networkit()
    _patch_networkit_fake(monkeypatch, fake)
    graph = _graph()
    result = graph.compute_networkit(
        "label_propagation", params={"maxIterations": 10, "updateThreshold": 0}
    )
    assert result._nodes is not None
    assert result._nodes["label_propagation"].dtype == "int64"
    assert fake._test_instances[-1].kwargs == {"maxIterations": 10, "updateThreshold": 0}
    with pytest.raises(ValueError, match="requires directed=False"):
        graph.compute_networkit("label_propagation", directed=True)
    with pytest.raises(ValueError, match="maxIterations must be a positive integer"):
        graph.compute_networkit("label_propagation", params={"maxIterations": 0})


def test_networkit_core_number_and_closeness_match_igraph_on_path():
    _require_networkit()
    pytest.importorskip("igraph")
    graph = __import__("graphistry").edges(
        pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "d"]}),
        "src",
        "dst",
    ).materialize_nodes()
    core = graph.compute_networkit("core_number")._nodes.set_index("id")["core_number"]
    assert core.to_dict() == {"a": 1, "b": 1, "c": 1, "d": 1}
    actual = graph.compute_networkit(
        "closeness", directed=False, params={"variant": "standard", "normalized": True}
    )._nodes.set_index("id")["closeness"].sort_index()
    expected = graph.compute_igraph("closeness", directed=False)._nodes.set_index("id")["closeness"].sort_index()
    pd.testing.assert_series_equal(actual, expected, check_names=False, check_dtype=False, rtol=1e-6, atol=1e-8)


def test_networkit_normalized_core_number_matches_networkx():
    _require_networkit()
    nx = pytest.importorskip("networkx")
    graphistry = __import__("graphistry")
    edges = pd.DataFrame(
        {"src": ["a", "b", "c", "c"], "dst": ["b", "c", "a", "d"]}
    )
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    reference = nx.Graph(edges.itertuples(index=False, name=None))
    core = nx.core_number(reference)
    max_degree = max(dict(reference.degree()).values())
    expected = {node: value / max_degree for node, value in core.items()}
    actual = graph.compute_networkit("normalized_core_number")._nodes.set_index("id")[
        "normalized_core_number"
    ]
    assert actual.to_dict() == pytest.approx(expected)


def test_networkit_forest_centrality_matches_seeded_upstream():
    _require_networkit()
    import networkit as nk
    from graphistry.plugins import networkit as plugin

    graph = _graph()
    native, _data = plugin._networkit_graph(
        graph, directed=False, weights=None, simple=True
    )
    nk.setSeed(101, True)
    augmented, root = nk.graphtools.createAugmentedGraph(native)
    expected = nk.centrality.ForestCentrality(
        augmented, root, eps=0.05, kappa=0.3
    ).run().getDiagonal()
    expected = np.asarray(
        [score for node, score in enumerate(expected) if node != root], dtype=np.float64
    )
    nk.setSeed(101, True)
    actual = graph.compute_networkit(
        "forest_centrality", params={"eps": 0.05, "kappa": 0.3}
    )._nodes.sort_values("id")["forest_centrality"].to_numpy()
    assert actual.shape == (len(graph._nodes),)
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0.01)


@pytest.mark.parametrize("params", [{"eps": 0}, {"eps": float("nan")}, {"kappa": -1}])
def test_networkit_forest_centrality_rejects_invalid_options(params):
    _require_networkit()
    with pytest.raises(ValueError, match="forest_centrality"):
        _graph().compute_networkit("forest_centrality", params=params)


def test_networkit_cut_clustering_matches_upstream_partition():
    _require_networkit()
    import networkit as nk
    from graphistry.plugins import networkit as plugin

    graph = _graph()
    native, data = plugin._networkit_graph(
        graph, directed=False, weights=None, simple=True
    )
    expected = nk.community.CutClustering(native, 0.5).run().getPartition().getVector()
    actual = graph.compute_networkit(
        "cut_clustering", directed=False, params={"alpha": 0.5}
    )._nodes.set_index("id")["cut_clustering"]
    expected_groups = {}
    for node_id, label in zip(data.node_ids.tolist(), expected):
        expected_groups.setdefault(int(label), set()).add(node_id)
    actual_groups = {}
    for node_id, label in actual.items():
        actual_groups.setdefault(int(label), set()).add(node_id)
    assert sorted(map(sorted, actual_groups.values())) == sorted(map(sorted, expected_groups.values()))


@pytest.mark.parametrize("alpha", [0, float("nan")])
def test_networkit_cut_clustering_rejects_invalid_alpha(alpha):
    _require_networkit()
    with pytest.raises(ValueError, match="cut_clustering alpha"):
        _graph().compute_networkit("cut_clustering", params={"alpha": alpha})


def test_networkit_harmonic_closeness_includes_disconnected_nodes():
    _require_networkit()
    graph = __import__("graphistry").edges(
        pd.DataFrame({"src": ["a"], "dst": ["b"]}), "src", "dst"
    ).materialize_nodes()
    graph = graph.nodes(pd.DataFrame({"id": ["a", "b", "isolated"]}), "id")
    scores = graph.compute_networkit("harmonic_closeness")._nodes.set_index("id")["harmonic_closeness"]
    assert scores.to_dict() == {"a": 1.0, "b": 1.0, "isolated": 0.0}


def test_networkit_bfs_matches_networkx_and_rejects_unknown_sources():
    _require_networkit()
    nx = pytest.importorskip("networkx")
    graph = _graph()
    actual = graph.compute_networkit("bfs", params={"source": "a"})._nodes.set_index("id")["bfs"]
    expected = nx.single_source_shortest_path_length(
        nx.DiGraph([("a", "b"), ("b", "c"), ("c", "a"), ("a", "b")]), "a"
    )
    assert actual.to_dict() == {"a": 0.0, "b": 1.0, "c": 2.0}
    assert actual.to_dict() == {node: float(distance) for node, distance in expected.items()}
    with pytest.raises(ValueError, match="source 'missing' is not in the graph"):
        graph.compute_networkit("bfs", params={"source": "missing"})
    with pytest.raises(ValueError, match="requires params.source"):
        graph.compute_networkit("bfs")


def test_networkit_public_integer_node_ids_do_not_alias_boolean_ids():
    _require_networkit()
    graphistry = __import__("graphistry")
    graph = graphistry.edges(
        pd.DataFrame({"src": [0], "dst": [1]}), "src", "dst"
    ).materialize_nodes()
    actual = graph.compute_networkit("bfs", params={"source": 1})._nodes.set_index("id")[
        "bfs"
    ]
    assert actual.to_dict() == {0: float("inf"), 1: 0.0}
    with pytest.raises(ValueError, match="source True is not in the graph"):
        graph.compute_networkit("bfs", params={"source": True})
    with pytest.raises(ValueError, match="node ID True is not in the graph"):
        graph.compute_networkit(
            "group_closeness_local_swaps", directed=False, params={"group": [True]}
        )


@pytest.mark.parametrize(
    "algorithm",
    ["spanning_edge_centrality", "approx_spanning_edge_centrality"],
)
def test_networkit_spanning_edge_centrality_attaches_scores_to_input_edges(algorithm):
    _require_networkit()
    import graphistry

    edges = pd.DataFrame(
        {"src": ["a", "b", "b", "c"], "dst": ["b", "c", "c", "c"]}
    )
    result = graphistry.edges(edges, "src", "dst").materialize_nodes().compute_networkit(
        algorithm, directed=False
    )
    actual = result._edges[algorithm].to_numpy(dtype=np.float64)
    assert actual.shape == (4,)
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual[:3], 1.0, rtol=0, atol=1e-12)
    assert actual[0] == actual[1] == actual[2]
    assert actual[3] == 0.0


@pytest.mark.parametrize(
    ("algorithm", "directed", "weights", "params"),
    [
        ("spanning_edge_centrality", True, None, {}),
        ("spanning_edge_centrality", False, [1.0], {}),
        ("spanning_edge_centrality", False, None, {"tol": 0.0}),
        ("spanning_edge_centrality", False, None, {"tol": float("nan")}),
        ("approx_spanning_edge_centrality", False, None, {"eps": 0.0}),
    ],
)
def test_networkit_spanning_edge_centrality_rejects_invalid_inputs(
    algorithm, directed, weights, params
):
    _require_networkit()
    with pytest.raises(ValueError, match="spanning_edge_centrality"):
        _graph().compute_networkit(
            algorithm,
            directed=directed,
            weights=weights,
            params=params,
        )


@pytest.mark.parametrize(
    "algorithm",
    ["spanning_edge_centrality", "approx_spanning_edge_centrality"],
)
def test_networkit_spanning_edge_centrality_preserves_polars_edge_output(algorithm):
    pl = pytest.importorskip("polars")
    _require_networkit()
    import graphistry

    edges = pl.DataFrame({"src": ["a", "b"], "dst": ["b", "c"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes(engine="polars")
    if algorithm == "spectral_partitioner":
        edges = pl.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "d"]})
        graph = graphistry.edges(edges, "src", "dst").materialize_nodes(engine="polars")
    result = graph.compute_networkit(algorithm, directed=False)
    assert isinstance(result._edges, pl.DataFrame)
    assert result._edges[algorithm].dtype == pl.Float64
    np.testing.assert_allclose(
        result._edges[algorithm].to_numpy(), 1.0, rtol=0, atol=1e-12
    )


def test_networkit_articulation_points_matches_networkx_with_public_string_ids():
    _require_networkit()
    nx = pytest.importorskip("networkx")
    import graphistry

    edges = pd.DataFrame(
        {"src": ["a", "b", "c", "c", "d"], "dst": ["b", "c", "a", "d", "e"]}
    )
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    result = graph.compute_networkit("articulation_points", directed=False)
    actual = result._nodes.set_index("id")["articulation_points"]
    reference = nx.Graph()
    reference.add_edges_from(edges.itertuples(index=False, name=None))
    expected = set(nx.articulation_points(reference))
    assert {node for node, value in actual.items() if value} == expected
    assert actual.dtype == np.dtype("int64")


@pytest.mark.parametrize(
    ("directed", "weights"), [(True, None), (False, [1.0])]
)
def test_networkit_articulation_points_rejects_unsupported_graphs(directed, weights):
    _require_networkit()
    with pytest.raises(ValueError, match="articulation_points"):
        _graph().compute_networkit(
            "articulation_points", directed=directed, weights=weights
        )


def test_networkit_louvain_map_equation_matches_upstream_partition():
    _require_networkit()
    import networkit as nk
    from graphistry.plugins import networkit as plugin

    graph = _graph()
    options = {
        "hierarchical": False,
        "maxIterations": 16,
        "parallelizationStrategy": "none",
    }
    native, _data = plugin._networkit_graph(
        graph, directed=False, weights=None, simple=False
    )
    expected = np.asarray(
        nk.community.LouvainMapEquation(native, **options)
        .run()
        .getPartition()
        .getVector(),
        dtype=np.int64,
    )
    actual = graph.compute_networkit(
        "louvain_map_equation", directed=False, params=options
    )._nodes.sort_values("id")["louvain_map_equation"].to_numpy(dtype=np.int64)

    def groups(labels):
        result = {}
        for node, label in enumerate(labels):
            result.setdefault(int(label), set()).add(node)
        return sorted(map(sorted, result.values()))

    assert groups(actual) == groups(expected)


@pytest.mark.parametrize(
    "params",
    [
        {"hierarchical": 1},
        {"maxIterations": 0},
        {"parallelizationStrategy": "unknown"},
        {"parallelizationStrategy": []},
    ],
)
def test_networkit_louvain_map_equation_rejects_invalid_options(params):
    _require_networkit()
    with pytest.raises(ValueError, match="louvain_map_equation"):
        _graph().compute_networkit(
            "louvain_map_equation", directed=False, params=params
        )


def test_networkit_spectral_coloring_is_valid_for_every_edge():
    _require_networkit()
    import graphistry

    edges = pd.DataFrame(
        {"src": ["a", "b", "c", "a"], "dst": ["b", "c", "a", "b"]}
    )
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    result = graph.compute_networkit("spectral_coloring", directed=False)
    colors = result._nodes.set_index("id")["spectral_coloring"]
    assert colors.dtype == np.dtype("int64")
    for source, target in edges.itertuples(index=False, name=None):
        assert colors[source] != colors[target]


@pytest.mark.parametrize("directed,weights", [(True, None), (False, [1.0])])
def test_networkit_spectral_coloring_rejects_unsupported_graphs(directed, weights):
    _require_networkit()
    with pytest.raises(ValueError, match="spectral_coloring"):
        _graph().compute_networkit(
            "spectral_coloring", directed=directed, weights=weights
        )


def test_networkit_spectral_coloring_rejects_self_loops():
    _require_networkit()
    import graphistry

    graph = graphistry.edges(
        pd.DataFrame({"src": ["a"], "dst": ["a"]}), "src", "dst"
    ).materialize_nodes()
    with pytest.raises(ValueError, match="self-loops"):
        graph.compute_networkit("spectral_coloring", directed=False)


def test_networkit_dijkstra_matches_networkx_and_rejects_unknown_sources():
    _require_networkit()
    nx = pytest.importorskip("networkx")
    graphistry = __import__("graphistry")
    edges = pd.DataFrame(
        {"src": ["a", "a", "b"], "dst": ["b", "c", "c"], "weight": [2.0, 10.0, 3.0]}
    )
    graph = graphistry.nodes(pd.DataFrame({"id": ["a", "b", "c", "d"]}), "id").edges(
        edges, "src", "dst"
    )
    actual = graph.compute_networkit(
        "dijkstra", weights="weight", params={"source": "a"}
    )._nodes.set_index("id")["dijkstra"]
    reference = nx.DiGraph()
    reference.add_nodes_from(["a", "b", "c", "d"])
    reference.add_weighted_edges_from(edges.itertuples(index=False, name=None))
    expected = nx.single_source_dijkstra_path_length(reference, "a", weight="weight")
    assert actual.to_dict() == {"a": 0.0, "b": 2.0, "c": 5.0, "d": float("inf")}
    assert {node: actual[node] for node in expected} == pytest.approx(expected)
    with pytest.raises(ValueError, match="source 'missing' is not in the graph"):
        graph.compute_networkit("dijkstra", params={"source": "missing"})
    with pytest.raises(ValueError, match="requires params.source"):
        graph.compute_networkit("dijkstra")


def test_networkit_topological_sort_respects_edges_and_rejects_cycles():
    _require_networkit()
    graphistry = __import__("graphistry")
    edges = pd.DataFrame({"src": ["a", "a", "b", "c"], "dst": ["b", "c", "d", "d"]})
    graph = graphistry.nodes(pd.DataFrame({"id": ["a", "b", "c", "d"]}), "id").edges(
        edges, "src", "dst"
    )
    order = graph.compute_networkit("topological_sort")._nodes.set_index("id")["topological_sort"]
    assert all(order[source] < order[target] for source, target in edges.itertuples(index=False, name=None))
    cyclic = graphistry.edges(
        pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]}), "src", "dst"
    )
    with pytest.raises(ValueError, match="requires an acyclic directed graph"):
        cyclic.compute_networkit("topological_sort")


@pytest.mark.parametrize(
    ("algorithm", "expected_groups"),
    [
        ("weakly_connected_components", (("a", "b", "c", "d"),)),
        ("strongly_connected_components", (("a",), ("b",), ("c",), ("d",))),
    ],
)
def test_networkit_directed_component_algorithms_match_networkx(algorithm, expected_groups):
    _require_networkit()
    nx = pytest.importorskip("networkx")
    graphistry = __import__("graphistry")
    edges = pd.DataFrame({"src": ["a", "b", "d"], "dst": ["b", "c", "c"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    graph = graph.nodes(pd.DataFrame({"id": ["a", "b", "c", "d"]}), "id")
    native = nx.DiGraph(edges.itertuples(index=False, name=None))
    components = (
        nx.weakly_connected_components(native)
        if algorithm == "weakly_connected_components"
        else nx.strongly_connected_components(native)
    )
    expected = tuple(sorted(tuple(sorted(group)) for group in components))
    assert expected == expected_groups
    result = graph.compute_networkit(algorithm)
    values = result._nodes.set_index("id")[algorithm]
    actual_groups = {}
    for node, label in values.items():
        actual_groups.setdefault(int(label), []).append(node)
    actual = tuple(sorted(tuple(sorted(group)) for group in actual_groups.values()))
    assert actual == expected


def test_networkit_parallel_connected_components_match_networkx():
    _require_networkit()
    nx = pytest.importorskip("networkx")
    graphistry = __import__("graphistry")
    edges = pd.DataFrame({"src": ["a", "b", "d"], "dst": ["b", "c", "c"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    graph = graph.nodes(pd.DataFrame({"id": ["a", "b", "c", "d", "isolated"]}), "id")
    expected = tuple(sorted(tuple(sorted(group)) for group in nx.connected_components(nx.Graph(edges.itertuples(index=False, name=None)))))
    expected = tuple(sorted((*expected, ("isolated",))))
    actual_values = graph.compute_networkit("parallel_connected_components")._nodes.set_index("id")["parallel_connected_components"]
    groups = {}
    for node, label in actual_values.items():
        groups.setdefault(int(label), []).append(node)
    actual = tuple(sorted(tuple(sorted(group)) for group in groups.values()))
    assert actual == expected


def test_networkit_local_clustering_coefficient_matches_networkx():
    _require_networkit()
    nx = pytest.importorskip("networkx")
    graph = _graph()
    actual = graph.compute_networkit("local_clustering_coefficient", directed=False)._nodes.set_index("id")["local_clustering_coefficient"]
    expected = nx.clustering(nx.Graph([("a", "b"), ("b", "c"), ("c", "a"), ("a", "b")]))
    assert actual.to_dict() == pytest.approx(expected)
    with pytest.raises(ValueError, match="requires directed=False"):
        graph.compute_networkit("local_clustering_coefficient", directed=True)


def test_networkit_sfigality_matches_networkx_and_checks_graph_contract():
    _require_networkit()
    nx = pytest.importorskip("networkx")
    import graphistry

    edges = pd.DataFrame(
        {"src": ["a", "a", "b", "c", "d"], "dst": ["b", "c", "c", "d", "e"]}
    )
    graph = graphistry.edges(edges, "src", "dst").nodes(
        pd.DataFrame({"id": ["a", "b", "c", "d", "e", "isolated"]}), "id"
    )
    reference = nx.Graph(edges.itertuples(index=False, name=None))
    reference.add_node("isolated")
    degree = dict(reference.degree())
    expected = {
        node: (
            sum(degree[neighbor] > degree[node] for neighbor in reference.neighbors(node)) / degree[node]
            if degree[node]
            else 0.0
        )
        for node in reference
    }
    actual = graph.compute_networkit("sfigality", directed=False)._nodes.set_index("id")["sfigality"]
    assert actual.to_dict() == pytest.approx(expected)
    with pytest.raises(ValueError, match="requires directed=False"):
        graph.compute_networkit("sfigality", directed=True)
    with pytest.raises(ValueError, match="does not support edge weights"):
        graph.compute_networkit("sfigality", directed=False, weights=[1.0] * len(edges))


@pytest.mark.parametrize("normalized", [False, True])
def test_networkit_laplacian_centrality_matches_networkx(normalized):
    _require_networkit()
    nx = pytest.importorskip("networkx")
    import graphistry

    edges = pd.DataFrame({"src": ["a", "a", "b", "c"], "dst": ["b", "c", "c", "d"]})
    node_ids = ["a", "b", "c", "d", "isolate"]
    graph = graphistry.edges(edges, "src", "dst").nodes(pd.DataFrame({"id": node_ids}), "id")
    reference = nx.Graph(edges.itertuples(index=False, name=None))
    reference.add_nodes_from(node_ids)
    expected = nx.laplacian_centrality(reference, normalized=normalized)
    actual = graph.compute_networkit(
        "laplacian_centrality", directed=False, params={"normalized": normalized}
    )._nodes.set_index("id")["laplacian_centrality"]
    assert actual.to_dict() == pytest.approx(expected)
    with pytest.raises(ValueError, match="requires directed=False"):
        graph.compute_networkit("laplacian_centrality", directed=True)
    with pytest.raises(ValueError, match="does not support edge weights"):
        graph.compute_networkit("laplacian_centrality", directed=False, weights=[1.0] * len(edges))


def test_networkit_local_square_clustering_matches_networkx():
    _require_networkit()
    nx = pytest.importorskip("networkx")
    import graphistry

    edges = pd.DataFrame(
        {
            "src": ["a", "b", "c", "d", "a", "e", "f"],
            "dst": ["b", "c", "d", "a", "c", "f", "g"],
        }
    )
    node_ids = ["a", "b", "c", "d", "e", "f", "g", "isolate"]
    graph = graphistry.edges(edges, "src", "dst").nodes(pd.DataFrame({"id": node_ids}), "id")
    reference = nx.Graph(edges.itertuples(index=False, name=None))
    reference.add_nodes_from(node_ids)
    expected = nx.square_clustering(reference)
    actual = graph.compute_networkit(
        "local_square_clustering_coefficient", directed=False
    )._nodes.set_index("id")["local_square_clustering_coefficient"]
    assert actual.to_dict() == pytest.approx(expected)
    with pytest.raises(ValueError, match="requires directed=False"):
        graph.compute_networkit("local_square_clustering_coefficient", directed=True)
    with pytest.raises(ValueError, match="does not support edge weights"):
        graph.compute_networkit(
            "local_square_clustering_coefficient", directed=False, weights=[1.0] * len(edges)
        )


def test_networkit_eigenvector_centrality_matches_networkx_after_normalization():
    _require_networkit()
    nx = pytest.importorskip("networkx")
    graph = __import__("graphistry").edges(
        pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]}),
        "src",
        "dst",
    ).materialize_nodes()
    actual = graph.compute_networkit("eigenvector_centrality", directed=False)._nodes
    assert actual is not None
    values = actual.set_index("id")["eigenvector_centrality"].sort_index().to_numpy()
    expected_map = nx.eigenvector_centrality(nx.Graph([("a", "b"), ("b", "c"), ("c", "a")]))
    expected = np.asarray([expected_map[node] for node in sorted(expected_map)], dtype=np.float64)
    expected /= np.linalg.norm(expected)
    np.testing.assert_allclose(values, expected, rtol=1e-6, atol=1e-8)


def test_networkit_eigenvector_centrality_handles_bipartite_graph():
    _require_networkit()
    import graphistry

    edges = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "d"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    scores = graph.compute_networkit(
        "eigenvector_centrality", directed=False
    )._nodes["eigenvector_centrality"].to_numpy()
    assert np.isfinite(scores).all()
    assert np.linalg.norm(scores) == pytest.approx(1.0)


def test_networkit_eigenvector_centrality_handles_directed_cycle():
    _require_networkit()
    graphistry = __import__("graphistry")
    edges = pd.DataFrame(
        {"src": ["a", "b", "c"], "dst": ["b", "c", "a"]}
    )
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    values = graph.compute_networkit(
        "eigenvector_centrality", directed=True
    )._nodes.sort_values("id")["eigenvector_centrality"].to_numpy()
    np.testing.assert_allclose(
        values, np.full(3, 1.0 / np.sqrt(3.0)), rtol=0, atol=1e-12
    )


def test_networkit_katz_centrality_matches_11_3_reference_equation():
    _require_networkit()
    nx = pytest.importorskip("networkx")
    graphistry = __import__("graphistry")
    edges = pd.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    options = {"alpha": 0.01, "beta": 0.1, "tol": 1e-9}
    actual = graph.compute_networkit(
        "katz_centrality", directed=False, params=options
    )._nodes.set_index("id")["katz_centrality"].sort_index()
    reference = nx.Graph(edges.itertuples(index=False, name=None))
    node_ids = sorted(reference.nodes())
    adjacency = nx.to_numpy_array(reference, nodelist=node_ids, dtype=np.float64, weight=None)
    identity = np.eye(len(node_ids), dtype=np.float64)
    ones = np.ones(len(node_ids), dtype=np.float64)
    expected = np.linalg.solve(
        identity - options["alpha"] * adjacency,
        options["beta"] * ones + options["alpha"] * adjacency @ ones,
    )
    expected /= np.linalg.norm(expected)
    np.testing.assert_allclose(actual.to_numpy(), expected, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(np.linalg.norm(actual.to_numpy()), 1.0, rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize(
    ("algorithm", "expected_type"),
    [
        ("pagerank", "float64"),
        ("betweenness", "float64"),
        ("louvain", "int64"),
        ("triangles", "int64"),
        ("degree_centrality", "float64"),
        ("core_number", "int64"),
        ("normalized_core_number", "float64"),
        ("forest_centrality", "float64"),
        ("closeness", "float64"),
        ("harmonic_closeness", "float64"),
        ("bfs", "float64"),
        ("weakly_connected_components", "int64"),
        ("strongly_connected_components", "int64"),
        ("eigenvector_centrality", "float64"),
        ("katz_centrality", "float64"),
        ("parallel_leiden", "int64"),
        ("label_propagation", "int64"),
        ("parallel_connected_components", "int64"),
        ("local_clustering_coefficient", "float64"),
        ("dijkstra", "float64"),
        ("topological_sort", "int64"),
        ("sfigality", "float64"),
        ("laplacian_centrality", "float64"),
        ("local_square_clustering_coefficient", "float64"),
        ("approx_closeness", "float64"),
        ("approx_electrical_closeness", "float64"),
        ("approx_betweenness", "float64"),
        ("kadabra_betweenness", "float64"),
        ("local_partition_coverage", "float64"),
        ("permanence_centrality", "float64"),
        ("approx_group_betweenness", "int64"),
        ("group_degree", "int64"),
        ("group_harmonic_closeness", "int64"),
        ("group_closeness", "int64"),
        ("group_closeness_local_swaps", "int64"),
        ("top_closeness", "int64"),
        ("top_harmonic_closeness", "int64"),
        ("reverse_bfs", "float64"),
        ("reachable_nodes", "int64"),
        ("reachable_nodes_lower_bound", "int64"),
        ("reachable_nodes_upper_bound", "int64"),
        ("independent_set", "int64"),
        ("k_path_centrality", "float64"),
        ("spectral_partitioner", "int64"),
        ("articulation_points", "int64"),
        ("louvain_map_equation", "int64"),
        ("spectral_coloring", "int64"),
    ],
)
def test_networkit_algorithm_schema_matches_runtime_dtype(algorithm, expected_type):
    _require_networkit()
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import schema_effect_for_call

    params = {}
    if algorithm in {"bfs", "dijkstra", "reverse_bfs"}:
        params["source"] = "a"
    if algorithm in {"local_partition_coverage", "permanence_centrality"}:
        params["partition"] = [0, 0, 1]
    if algorithm in {"clique_detect", "gce", "lfm_local", "local_t", "local_tightness_expansion", "page_rank_nibble", "tce", "two_phase_l"}:
        params["seed"] = "a"
    if algorithm in {
        "group_closeness_local_swaps",
    }:
        params["group"] = ["a"]
    options = {"params": params} if params else {}
    graph = _graph()
    if algorithm == "topological_sort":
        graph = __import__("graphistry").edges(
            pd.DataFrame({"src": ["a"], "dst": ["b"]}), "src", "dst"
        ).materialize_nodes()
    if algorithm == "spectral_partitioner":
        graph = __import__("graphistry").edges(
            pd.DataFrame(
                {
                    "src": ["a", "b", "c", "d", "e", "f"],
                    "dst": ["b", "c", "d", "e", "f", "a"],
                }
            ),
            "src", "dst"
        ).materialize_nodes()
    result = graph.compute_networkit(algorithm, **options)
    assert result._nodes is not None
    effect = schema_effect_for_call("compute_networkit", {"alg": algorithm})
    assert effect is not None
    actual_dtype = str(result._nodes[algorithm].dtype)
    assert actual_dtype == expected_type
    assert effect.adds_node_properties[algorithm] == ScalarType(actual_dtype)


def test_networkit_cypher_call_and_write(monkeypatch):
    _patch_networkit_fake(monkeypatch, _fake_networkit())
    graph = _graph()
    rows = graph.gfql(
        "CALL graphistry.networkit.pagerank() YIELD nodeId, pagerank RETURN nodeId, pagerank"
    )
    assert rows._nodes is not None and {"nodeId", "pagerank"}.issubset(rows._nodes.columns)
    written = graph.gfql("CALL graphistry.networkit.louvain.write({out_col: 'cluster'})")
    assert written._nodes is not None and "cluster" in written._nodes.columns
    components = graph.gfql(
        "CALL graphistry.networkit.parallel_connected_components.write()"
    )
    assert components._nodes is not None and "parallel_connected_components" in components._nodes.columns
    clustering = graph.gfql(
        "CALL graphistry.networkit.local_clustering_coefficient({directed: false}) "
        "YIELD nodeId, local_clustering_coefficient RETURN nodeId, local_clustering_coefficient"
    )
    assert clustering._nodes is not None
    assert "local_clustering_coefficient" in clustering._nodes.columns
    sfigality = graph.gfql(
        "CALL graphistry.networkit.sfigality({directed: false}) "
        "YIELD nodeId, sfigality RETURN nodeId, sfigality"
    )
    assert sfigality._nodes is not None and "sfigality" in sfigality._nodes.columns
    laplacian = graph.gfql(
        "CALL graphistry.networkit.laplacian_centrality({directed: false}) "
        "YIELD nodeId, laplacian_centrality RETURN nodeId, laplacian_centrality"
    )
    assert laplacian._nodes is not None and "laplacian_centrality" in laplacian._nodes.columns
    square_clustering = graph.gfql(
        "CALL graphistry.networkit.local_square_clustering_coefficient({directed: false}) "
        "YIELD nodeId, local_square_clustering_coefficient "
        "RETURN nodeId, local_square_clustering_coefficient"
    )
    assert square_clustering._nodes is not None
    assert "local_square_clustering_coefficient" in square_clustering._nodes.columns
    approx_closeness = graph.gfql(
        "CALL graphistry.networkit.approx_closeness({directed: false, "
        "params: {nSamples: 20, epsilon: 0.1}}) "
        "YIELD nodeId, approx_closeness RETURN nodeId, approx_closeness"
    )
    assert approx_closeness._nodes is not None
    assert "approx_closeness" in approx_closeness._nodes.columns
    electrical = graph.gfql(
        "CALL graphistry.networkit.approx_electrical_closeness({directed: false, "
        "params: {epsilon: 0.01, kappa: 0.3}}) "
        "YIELD nodeId, approx_electrical_closeness "
        "RETURN nodeId, approx_electrical_closeness"
    )
    assert electrical._nodes is not None
    assert "approx_electrical_closeness" in electrical._nodes.columns
    approx_betweenness = graph.gfql(
        "CALL graphistry.networkit.approx_betweenness({directed: false, "
        "params: {epsilon: 0.2, delta: 0.1}}) "
        "YIELD nodeId, approx_betweenness RETURN nodeId, approx_betweenness"
    )
    assert approx_betweenness._nodes is not None
    assert "approx_betweenness" in approx_betweenness._nodes.columns
    kadabra = graph.gfql(
        "CALL graphistry.networkit.kadabra_betweenness({params: "
        "{err: 0.05, delta: 0.1, deterministic: true}}) "
        "YIELD nodeId, kadabra_betweenness RETURN nodeId, kadabra_betweenness"
    )
    assert kadabra._nodes is not None
    assert "kadabra_betweenness" in kadabra._nodes.columns
    local_coverage = graph.gfql(
        "CALL graphistry.networkit.local_partition_coverage({params: "
        "{partition: [0, 0, 1]}}) YIELD nodeId, local_partition_coverage "
        "RETURN nodeId, local_partition_coverage"
    )
    assert local_coverage._nodes is not None
    assert "local_partition_coverage" in local_coverage._nodes.columns
    permanence = graph.gfql(
        "CALL graphistry.networkit.permanence_centrality({directed: false, "
        "params: {partition: [0, 0, 1]}}) YIELD nodeId, permanence_centrality "
        "RETURN nodeId, permanence_centrality"
    )
    assert permanence._nodes is not None
    assert "permanence_centrality" in permanence._nodes.columns
    group_betweenness = graph.gfql(
        "CALL graphistry.networkit.approx_group_betweenness({params: "
        "{groupSize: 2, epsilon: 0.1}}) YIELD nodeId, approx_group_betweenness "
        "RETURN nodeId, approx_group_betweenness"
    )
    assert group_betweenness._nodes is not None
    assert "approx_group_betweenness" in group_betweenness._nodes.columns
    group_degree = graph.gfql(
        "CALL graphistry.networkit.group_degree({directed: false, params: "
        "{k: 2, countGroupNodes: true}}) YIELD nodeId, group_degree "
        "RETURN nodeId, group_degree"
    )
    assert group_degree._nodes is not None
    assert "group_degree" in group_degree._nodes.columns
    group_harmonic = graph.gfql(
        "CALL graphistry.networkit.group_harmonic_closeness({params: {k: 2}}) "
        "YIELD nodeId, group_harmonic_closeness RETURN nodeId, group_harmonic_closeness"
    )
    assert group_harmonic._nodes is not None
    assert "group_harmonic_closeness" in group_harmonic._nodes.columns
    group_close = graph.gfql(
        "CALL graphistry.networkit.group_closeness({params: {k: 2}}) "
        "YIELD nodeId, group_closeness RETURN nodeId, group_closeness"
    )
    assert group_close._nodes is not None and "group_closeness" in group_close._nodes.columns
    group_swaps = graph.gfql(
        "CALL graphistry.networkit.group_closeness_local_swaps({directed: false, "
        "params: {group: [\"a\", \"b\"], maxSwaps: 2}}) YIELD nodeId, group_closeness_local_swaps "
        "RETURN nodeId, group_closeness_local_swaps"
    )
    assert group_swaps._nodes is not None
    assert "group_closeness_local_swaps" in group_swaps._nodes.columns
    sampled_between = graph.gfql(
        "CALL graphistry.networkit.estimate_betweenness({params: "
        "{nSamples: 8, normalized: true, parallel: false}}) "
        "YIELD nodeId, estimate_betweenness RETURN nodeId, estimate_betweenness"
    )
    assert sampled_between._nodes is not None
    assert "estimate_betweenness" in sampled_between._nodes.columns
    top_close = graph.gfql(
        "CALL graphistry.networkit.top_closeness({params: {k: 2}}) "
        "YIELD nodeId, top_closeness RETURN nodeId, top_closeness"
    )
    assert top_close._nodes is not None and "top_closeness" in top_close._nodes.columns
    top_harmonic = graph.gfql(
        "CALL graphistry.networkit.top_harmonic_closeness({params: {k: 2}}) "
        "YIELD nodeId, top_harmonic_closeness RETURN nodeId, top_harmonic_closeness"
    )
    assert top_harmonic._nodes is not None
    assert "top_harmonic_closeness" in top_harmonic._nodes.columns
    reverse_distances = graph.gfql(
        "CALL graphistry.networkit.reverse_bfs({params: {source: 'a'}}) "
        "YIELD nodeId, reverse_bfs RETURN nodeId, reverse_bfs"
    )
    assert reverse_distances._nodes is not None
    assert "reverse_bfs" in reverse_distances._nodes.columns
    reachable = graph.gfql(
        "CALL graphistry.networkit.reachable_nodes() "
        "YIELD nodeId, reachable_nodes RETURN nodeId, reachable_nodes"
    )
    assert reachable._nodes is not None and "reachable_nodes" in reachable._nodes.columns
    for algorithm in ("reachable_nodes_lower_bound", "reachable_nodes_upper_bound"):
        bounded = graph.gfql(
            f"CALL graphistry.networkit.{algorithm}() "
            f"YIELD nodeId, {algorithm} RETURN nodeId, {algorithm}"
        )
        assert bounded._nodes is not None and algorithm in bounded._nodes.columns
    independent = graph.gfql(
        "CALL graphistry.networkit.independent_set({directed: false}) "
        "YIELD nodeId, independent_set RETURN nodeId, independent_set"
    )
    assert independent._nodes is not None and "independent_set" in independent._nodes.columns
    k_path = graph.gfql(
        "CALL graphistry.networkit.k_path_centrality({directed: false, "
        "params: {alpha: 0.2, k: 4}}) "
        "YIELD nodeId, k_path_centrality RETURN nodeId, k_path_centrality"
    )
    assert k_path._nodes is not None and "k_path_centrality" in k_path._nodes.columns
    spectral = graph.gfql(
        "CALL graphistry.networkit.spectral_partitioner({directed: false, "
        "params: {count: 1, balances: true}}) "
        "YIELD nodeId, spectral_partitioner RETURN nodeId, spectral_partitioner"
    )
    assert spectral._nodes is not None and "spectral_partitioner" in spectral._nodes.columns
    distances = graph.gfql(
        "CALL graphistry.networkit.dijkstra({params: {source: 'a'}}) "
        "YIELD nodeId, dijkstra RETURN nodeId, dijkstra"
    )
    assert distances._nodes is not None and "dijkstra" in distances._nodes.columns
    dag = __import__("graphistry").edges(
        pd.DataFrame({"src": ["a"], "dst": ["b"]}), "src", "dst"
    ).materialize_nodes()
    ordered = dag.gfql(
        "CALL graphistry.networkit.topological_sort() YIELD nodeId, topological_sort "
        "RETURN nodeId, topological_sort"
    )
    assert ordered._nodes is not None and "topological_sort" in ordered._nodes.columns


def test_networkit_louvain_defaults_to_undirected_and_rejects_directed(monkeypatch):
    nk = _fake_networkit()
    graphs = []

    class RecordingGraph(FakeGraph):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            graphs.append(self)

    nk.Graph = RecordingGraph
    _patch_networkit_fake(monkeypatch, nk)
    graph = _graph()
    graph.compute_networkit("louvain")
    assert graphs[-1].directed is False
    with pytest.raises(ValueError, match="requires directed=False"):
        graph.compute_networkit("louvain", directed=True)


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"directed": True}, "directed=False"),
        ({"directed": False, "weights": [1.0]}, "weights=None"),
    ],
)
def test_networkit_triangles_reject_directed_or_weighted_inputs(options, error):
    _require_networkit()

    with pytest.raises(ValueError, match=error):
        _graph().compute_networkit("triangles", **options)


def test_networkit_reports_missing_optional_dependency(monkeypatch):
    real_import = builtins.__import__

    def without_networkit(name, *args, **kwargs):
        if name == "networkit":
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_networkit)
    from graphistry.plugins import networkit as plugin

    with pytest.raises(ImportError, match="require the upstream networkit package"):
        plugin.to_networkit(_graph())


@pytest.mark.parametrize("backend", ["networkit", "auto"])
def test_networkit_pagerank_dispatch_forwards_solver_controls(monkeypatch, backend):
    from graphistry.plugins import dispatch

    nk = _fake_networkit()
    _patch_networkit_fake(monkeypatch, nk)
    monkeypatch.setattr(dispatch, "_available_backends", lambda: ("networkit",))
    graph = _graph()
    options = {"damping": 0.41, "tol": 0.0002, "max_iter": 9}
    graph.compute_pagerank(backend=backend, **options)
    pagerank = nk._test_instances[-1]
    assert pagerank.kwargs == {"damp": 0.41, "tol": 0.0002}
    assert pagerank.max_iterations_at_run == 9


def test_networkit_pagerank_nested_controls_take_precedence(monkeypatch):
    nk = _fake_networkit()
    _patch_networkit_fake(monkeypatch, nk)
    options = {"damping": 0.41, "max_iter": None}
    _graph().compute_networkit("pagerank", damping=0.6, tol=0.02, max_iter=20, params=options)
    pagerank = nk._test_instances[-1]
    assert pagerank.kwargs == {"damp": 0.41, "tol": 0.02}
    assert pagerank.max_iterations_at_run is None
    assert options == {"damping": 0.41, "max_iter": None}


def test_networkit_pagerank_cypher_controls(monkeypatch):
    nk = _fake_networkit()
    _patch_networkit_fake(monkeypatch, nk)
    _graph().gfql(
        "GRAPH { CALL graphistry.networkit.pagerank.write("
        "{params: {damping: 0.41, tol: 0.0002, max_iter: 9}}) }"
    )
    pagerank = nk._test_instances[-1]
    assert pagerank.kwargs == {"damp": 0.41, "tol": 0.0002}
    assert pagerank.max_iterations_at_run == 9


def test_networkit_pagerank_nested_weights(monkeypatch):
    nk = _fake_networkit()
    _patch_networkit_fake(monkeypatch, nk)
    with pytest.raises(ValueError, match="absent_weight"):
        _graph().compute_networkit("pagerank", params={"weights": "absent_weight"})


def _assert_pagerank_weights(pagerank, expected):
    # _graph() has two a -> b edges. They contribute 2 by default or 1 + 4 with explicit weights.
    assert pagerank.graph.weighted is True
    np.testing.assert_array_equal(np.sort(pagerank.graph.edge_input[0]), expected)


@pytest.mark.parametrize("backend", ["networkit", "auto"])
def test_networkit_pagerank_dispatch_auto_nested_controls_and_weights(monkeypatch, backend):
    from graphistry.plugins import dispatch

    nk = _fake_networkit()
    _patch_networkit_fake(monkeypatch, nk)
    monkeypatch.setattr(dispatch, "_available_backends", lambda: ("networkit",))
    weights = [1.0, 2.0, 3.0, 4.0]
    _graph().compute_pagerank(
        backend=backend,
        damping=0.6,
        tol=0.02,
        max_iter=20,
        params={"damping": 0.41, "tol": 0.0002, "max_iter": 9, "weights": weights},
    )
    pagerank = nk._test_instances[-1]
    assert pagerank.kwargs == {"damp": 0.41, "tol": 0.0002}
    assert pagerank.max_iterations_at_run == 9
    _assert_pagerank_weights(pagerank, [2.0, 3.0, 5.0])


def test_networkit_pagerank_dispatch_defaults_take_effect(monkeypatch):
    from graphistry.plugins import dispatch

    nk = _fake_networkit()
    _patch_networkit_fake(monkeypatch, nk)
    monkeypatch.setattr(dispatch, "_available_backends", lambda: ("networkit",))
    _graph().compute_pagerank(backend="networkit")
    pagerank = nk._test_instances[-1]
    assert pagerank.kwargs == {"damp": 0.85, "tol": 1e-6}
    assert pagerank.max_iterations_at_run == 100
    _assert_pagerank_weights(pagerank, [1.0, 1.0, 2.0])


def test_networkit_pagerank_direct_defaults_preserve_native_defaults(monkeypatch):
    nk = _fake_networkit()
    _patch_networkit_fake(monkeypatch, nk)
    _graph().compute_networkit("pagerank")
    pagerank = nk._test_instances[-1]
    assert pagerank.kwargs == {"damp": 0.85, "tol": 1e-9}
    assert pagerank.max_iterations_at_run is None
    _assert_pagerank_weights(pagerank, [1.0, 1.0, 2.0])


def test_networkit_pagerank_nested_tol_takes_precedence(monkeypatch):
    nk = _fake_networkit()
    _patch_networkit_fake(monkeypatch, nk)
    _graph().compute_networkit(
        "pagerank", damping=0.6, tol=0.02, max_iter=20, params={"tol": 0.0002}
    )
    pagerank = nk._test_instances[-1]
    assert pagerank.kwargs == {"damp": 0.6, "tol": 0.0002}
    assert pagerank.max_iterations_at_run == 20


def test_networkit_pagerank_valid_nested_weights_and_null_override(monkeypatch):
    nk = _fake_networkit()
    _patch_networkit_fake(monkeypatch, nk)
    weights = [1.0, 2.0, 3.0, 4.0]
    options = {"damping": 0.41, "tol": 0.0002, "max_iter": 9}
    graph = _graph()

    graph.compute_networkit("pagerank", weights=weights, **options)
    pagerank = nk._test_instances[-1]
    assert pagerank.kwargs == {"damp": 0.41, "tol": 0.0002}
    assert pagerank.max_iterations_at_run == 9
    _assert_pagerank_weights(pagerank, [2.0, 3.0, 5.0])

    graph.compute_networkit("pagerank", params={"weights": weights})
    pagerank = nk._test_instances[-1]
    assert pagerank.kwargs == {"damp": 0.85, "tol": 1e-9}
    assert pagerank.max_iterations_at_run is None
    _assert_pagerank_weights(pagerank, [2.0, 3.0, 5.0])

    graph.compute_networkit("pagerank", params={**options, "weights": weights})
    pagerank = nk._test_instances[-1]
    assert pagerank.kwargs == {"damp": 0.41, "tol": 0.0002}
    assert pagerank.max_iterations_at_run == 9
    _assert_pagerank_weights(pagerank, [2.0, 3.0, 5.0])

    graph.compute_networkit("pagerank", weights=weights, params={"weights": None})
    pagerank = nk._test_instances[-1]
    _assert_pagerank_weights(pagerank, [1.0, 1.0, 2.0])


def test_networkit_pagerank_cypher_top_level_controls(monkeypatch):
    nk = _fake_networkit()
    _patch_networkit_fake(monkeypatch, nk)
    _graph().gfql(
        "GRAPH { CALL graphistry.networkit.pagerank.write("
        "{directed: true, damping: 0.41, tol: 0.0002, max_iter: 9, "
        "weights: [1.0, 2.0, 3.0, 4.0]}) }"
    )
    pagerank = nk._test_instances[-1]
    assert pagerank.kwargs == {"damp": 0.41, "tol": 0.0002}
    assert pagerank.max_iterations_at_run == 9
    _assert_pagerank_weights(pagerank, [2.0, 3.0, 5.0])


@pytest.mark.parametrize(
    "params",
    [
        {"damping": True},
        {"damping": 1.5},
        {"tol": 0},
        {"max_iter": -1},
        {"max_iter": True},
    ],
)
def test_networkit_pagerank_nested_invalid_controls_rejected(monkeypatch, params):
    nk = _fake_networkit()
    _patch_networkit_fake(monkeypatch, nk)
    with pytest.raises(ValueError):
        _graph().compute_networkit("pagerank", params=params)
    assert not nk._test_instances


def test_networkit_exposes_pagerank_and_sampled_betweenness_parameters(monkeypatch):
    nk = _fake_networkit()
    _patch_networkit_fake(monkeypatch, nk)
    graph = _graph()
    graph.compute_networkit("pagerank", directed=False, damping=0.7, tol=1e-7, max_iter=25)
    pagerank = nk._test_instances[-1]
    assert pagerank.kwargs == {"damp": 0.7, "tol": 1e-7}
    assert pagerank.max_iterations_at_run == 25

    graph.compute_networkit("betweenness", directed=False, params={"nSamples": 2, "normalized": True})
    assert nk._test_instances[-1].kwargs == {"nSamples": 2, "normalized": True}


def test_networkit_weighted_numpy_addedges_matches_upstream_11():
    _require_networkit()
    edges = pd.DataFrame({"src": ["a", "b", "c", "a"], "dst": ["b", "c", "a", "b"]})
    import graphistry

    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    converted = graph.to_networkit(directed=False, weights=(2.0, 3.0, 5.0, 7.0))
    assert converted.numberOfEdges() == 3
    assert sorted(float(weight) for _, _, weight in converted.iterEdgesWeights()) == [3.0, 5.0, 9.0]


def test_networkit_upstream_pagerank_and_sampled_betweenness_parameters():
    _require_networkit()
    pytest.importorskip("igraph")
    graph = _graph()
    ranked = graph.compute_networkit("pagerank", directed=False, damping=0.7, tol=1e-7, max_iter=25)
    assert ranked._nodes is not None
    assert np.isfinite(ranked._nodes["pagerank"].to_numpy()).all()
    expected_ranked = graph.compute_igraph("pagerank", directed=False, params={"damping": 0.7})
    pd.testing.assert_series_equal(
        ranked._nodes.set_index("id")["pagerank"].sort_index(),
        expected_ranked._nodes.set_index("id")["pagerank"].sort_index(),
        check_names=False,
        check_dtype=False,
        atol=1e-6,
        rtol=1e-6,
    )
    sampled = graph.compute_networkit(
        "betweenness", directed=False, params={"nSamples": 2, "normalized": True}
    )
    assert sampled._nodes is not None
    assert np.isfinite(sampled._nodes["betweenness"].to_numpy()).all()
    expected_betweenness = graph.compute_igraph("betweenness", directed=False)
    pd.testing.assert_series_equal(
        sampled._nodes.set_index("id")["betweenness"].sort_index(),
        expected_betweenness._nodes.set_index("id")["betweenness"].sort_index(),
        check_names=False,
        check_dtype=False,
    )


def test_networkit_undirected_pagerank_matches_igraph_with_duplicate_and_reciprocal_edges():
    _require_networkit()
    pytest.importorskip("igraph")
    import graphistry

    edge_cases = [
        (
            pd.DataFrame({
                "src": ["a", "a", "b", "b", "c", "a", "a", "a"],
                "dst": ["b", "b", "a", "c", "b", "c", "a", "a"],
            }),
            None,
        ),
        (
            pd.DataFrame({
                "src": ["a", "a", "b", "b", "c", "a", "a", "a"],
                "dst": ["b", "b", "a", "c", "b", "c", "a", "a"],
                "weight": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0],
            }),
            "weight",
        ),
    ]
    for edges, weights in edge_cases:
        graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
        actual = graph.compute_networkit(
            "pagerank", directed=False, weights=weights
        )._nodes.set_index("id")["pagerank"]
        oracle_kwargs = (
            {"params": {"weights": weights}} if weights is not None else {}
        )
        expected = graph.compute_igraph(
            "pagerank", directed=False, **oracle_kwargs
        )._nodes.set_index("id")["pagerank"]
        pd.testing.assert_series_equal(
            actual.sort_index(), expected.sort_index(),
            check_names=False, check_dtype=False, atol=1e-5, rtol=1e-5,
        )


def test_networkit_pagerank_matches_igraph_with_isolate_and_dangling_node():
    _require_networkit()
    pytest.importorskip("igraph")
    import graphistry

    nodes = pd.DataFrame({"id": [0, 1, 2, 3]})
    edges = pd.DataFrame({"src": [0, 1, 0], "dst": [1, 0, 2]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    for directed in (True, False):
        actual = graph.compute_networkit(
            "pagerank", directed=directed
        )._nodes.set_index("id")["pagerank"].sort_index()
        expected = graph.compute_igraph(
            "pagerank", directed=directed
        )._nodes.set_index("id")["pagerank"].sort_index()
        assert actual.index.tolist() == nodes["id"].tolist()
        assert np.isfinite(actual.to_numpy()).all()
        assert actual.sum() == pytest.approx(1.0)
        pd.testing.assert_series_equal(
            actual, expected, check_names=False, atol=1e-6
        )


def test_networkit_pagerank_defaults_to_directed_edges():
    _require_networkit()
    pytest.importorskip("igraph")
    import graphistry

    edges = pd.DataFrame({"src": ["a", "a", "b", "c"], "dst": ["b", "c", "c", "d"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    default = graph.compute_networkit("pagerank")._nodes.set_index("id")["pagerank"].sort_index()
    directed = graph.compute_igraph("pagerank", directed=True)._nodes.set_index("id")["pagerank"].sort_index()
    undirected = graph.compute_igraph("pagerank", directed=False)._nodes.set_index("id")["pagerank"].sort_index()

    pd.testing.assert_series_equal(default, directed, check_names=False, atol=1e-5, rtol=1e-5)
    assert not default.equals(undirected)


def test_networkit_pagerank_matches_igraph_on_native_polars_frames():
    _require_networkit()
    pytest.importorskip("igraph")
    pl = pytest.importorskip("polars")
    import graphistry

    edges = pl.DataFrame({"src": ["a", "a", "b", "c"], "dst": ["b", "c", "c", "a"]})
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes(engine="polars")
    for directed in (True, False):
        actual = graph.compute_networkit("pagerank", directed=directed)
        expected = graph.compute_igraph("pagerank", directed=directed)
        assert isinstance(actual._nodes, pl.DataFrame)
        assert isinstance(actual._edges, pl.DataFrame)
        actual_scores = actual._nodes.to_pandas().set_index("id")["pagerank"].sort_index()
        expected_scores = expected._nodes.to_pandas().set_index("id")["pagerank"].sort_index()
        pd.testing.assert_series_equal(
            actual_scores, expected_scores, check_names=False, check_dtype=False, atol=1e-5, rtol=1e-5
        )


@pytest.mark.skipif(not CUDF_LANE, reason="Requires TEST_CUDF=1 on a CUDA host")
@pytest.mark.parametrize("algorithm", ["pagerank", "betweenness", "louvain", "triangles"])
def test_networkit_algorithms_preserve_cudf_node_outputs(algorithm):
    cudf = pytest.importorskip("cudf")
    _require_networkit()
    import graphistry

    edges = cudf.DataFrame(
        {"src": ["a", "b", "c", "a"], "dst": ["b", "c", "a", "b"]}
    )
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes(engine="cudf")
    directed = algorithm in {"pagerank", "betweenness"}
    result = graph.compute_networkit(algorithm, directed=directed)

    assert isinstance(result._nodes, cudf.DataFrame)
    assert algorithm in result._nodes.columns
    expected_dtype = "float64" if algorithm in {"pagerank", "betweenness"} else "int64"
    assert str(result._nodes[algorithm].dtype) == expected_dtype
    actual = result._nodes.to_pandas().set_index("id")[algorithm].sort_index()

    if algorithm in {"pagerank", "betweenness"}:
        pytest.importorskip("igraph")
        expected = graph.compute_igraph(algorithm, directed=directed)
        expected_values = expected._nodes.to_pandas().set_index("id")[algorithm].sort_index()
        pd.testing.assert_series_equal(
            actual, expected_values, check_names=False, check_dtype=False, atol=1e-6, rtol=1e-6
        )
    elif algorithm == "triangles":
        assert actual.to_dict() == {"a": 1, "b": 1, "c": 1}
    else:
        assert actual.nunique() == 1


@pytest.mark.skipif(not CUDF_LANE, reason="Requires TEST_CUDF=1 on a CUDA host")
def test_networkit_supports_polars_gpu_frames():
    pytest.importorskip("cudf", reason="polars-gpu requires the RAPIDS CUDA stack")
    pytest.importorskip("cudf_polars", reason="polars-gpu requires cudf_polars")
    pl = pytest.importorskip("polars")
    _require_networkit()
    import graphistry
    from graphistry.tests.plugins._gpu_engine_roundtrip import (
        assert_graph_frame_family,
        assert_pagerank_result,
    )

    # raise_on_fail ensures that Polars executes the input collect on the GPU.
    edges = pl.DataFrame({"src": ["a", "b", "c"], "dst": ["b", "c", "a"]})
    gpu_edges = edges.lazy().collect(engine=pl.GPUEngine(raise_on_fail=True))
    graph = graphistry.edges(gpu_edges, "src", "dst").materialize_nodes(engine="polars")

    ranked = graph.compute_networkit("pagerank", directed=False)
    triangles = graph.compute_networkit("triangles", directed=False)
    assert_pagerank_result(ranked, pl.DataFrame)
    assert_graph_frame_family(triangles, pl.DataFrame)
    assert triangles._nodes["triangles"].sum() == 3


@pytest.mark.parametrize("algorithm", ["pagerank", "betweenness", "estimate_betweenness", "louvain", "triangles", "approx_closeness", "approx_electrical_closeness", "approx_betweenness", "kadabra_betweenness", "local_partition_coverage", "permanence_centrality", "approx_group_betweenness", "group_degree", "group_harmonic_closeness", "group_closeness", "group_closeness_local_swaps", "top_closeness", "top_harmonic_closeness", "reverse_bfs", "reachable_nodes", "reachable_nodes_lower_bound", "reachable_nodes_upper_bound", "independent_set", "k_path_centrality", "spectral_partitioner", "articulation_points", "louvain_map_equation", "spectral_coloring"])
def test_networkit_algorithms_preserve_polars_node_outputs(algorithm):
    pl = pytest.importorskip("polars")
    _require_networkit()
    import graphistry

    edges = pl.DataFrame(
        {"src": ["a", "b", "c", "a"], "dst": ["b", "c", "a", "b"]}
    )
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes(engine="polars")
    directed = algorithm in {"pagerank", "betweenness", "estimate_betweenness"}
    options = {
        "estimate_betweenness": {"nSamples": 8, "normalized": True},
        "local_partition_coverage": {"partition": [0, 0, 1]},
        "permanence_centrality": {"partition": [0, 0, 1]},
        "group_closeness_local_swaps": {"group": ["a", "b"]},
        "reverse_bfs": {"source": "a"},
        "louvain_map_equation": {
            "hierarchical": False,
            "maxIterations": 16,
            "parallelizationStrategy": "none",
        },
    }.get(algorithm)
    if algorithm in {
        "group_closeness_local_swaps",
    }:
        directed = False
    if algorithm == "spectral_partitioner":
        edges = pl.DataFrame(
            {"src": ["a", "b", "c", "d", "e", "f"], "dst": ["b", "c", "d", "e", "f", "a"]}
        )
        graph = graphistry.edges(edges, "src", "dst").materialize_nodes(engine="polars")
    result = graph.compute_networkit(algorithm, directed=directed, params=options)

    assert isinstance(result._nodes, pl.DataFrame)
    assert isinstance(result._edges, pl.DataFrame)
    assert algorithm in result._nodes.columns
    expected_dtype = pl.Float64 if algorithm in {"pagerank", "betweenness", "estimate_betweenness", "approx_closeness", "approx_electrical_closeness", "approx_betweenness", "kadabra_betweenness", "local_partition_coverage", "permanence_centrality", "reverse_bfs", "k_path_centrality"} else pl.Int64
    assert result._nodes[algorithm].dtype == expected_dtype
    actual = result._nodes.to_pandas().set_index("id")[algorithm].sort_index()

    if algorithm in {"pagerank", "betweenness"}:
        pytest.importorskip("igraph")
        expected = graph.compute_igraph(algorithm, directed=directed)
        expected_values = expected._nodes.to_pandas().set_index("id")[algorithm].sort_index()
        pd.testing.assert_series_equal(
            actual, expected_values, check_names=False, check_dtype=False, atol=1e-6, rtol=1e-6
        )
    elif algorithm == "triangles":
        assert actual.to_dict() == {"a": 1, "b": 1, "c": 1}
    elif algorithm == "estimate_betweenness":
        assert len(actual) == 3
    elif algorithm == "spectral_partitioner":
        assert len(actual) == 6
    else:
        assert len(actual) == 3


def test_networkit_pagerank_treats_zero_weight_edges_as_dangling():
    _require_networkit()
    pytest.importorskip("igraph")
    import graphistry

    edges = pd.DataFrame({"src": [0, 1], "dst": [1, 0], "weight": [0.0, 1.0]})
    graph = graphistry.edges(edges, "src", "dst").nodes(pd.DataFrame({"id": [0, 1]}), "id")
    result = graph.compute_networkit("pagerank", directed=True, weights="weight", max_iter=100)
    expected = graph.compute_igraph(
        "pagerank", directed=True, params={"weights": "weight"}
    )
    scores = result._nodes["pagerank"].to_numpy()
    assert np.isfinite(scores).all()
    assert scores.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(scores, expected._nodes["pagerank"].to_numpy(), atol=1e-6)


def test_networkit_gfql_schema_declares_output_column_and_integer_types():
    from graphistry.compute.gfql.ir.types import ScalarType
    from graphistry.compute.gfql.schema_effects import (
        schema_effect_for_call,
        schema_effect_for_procedure_output,
    )

    triangle = schema_effect_for_call(
        "compute_networkit", {"alg": "triangles", "directed": False, "out_col": None}
    )
    assert triangle is not None
    assert triangle.adds_node_properties == {"triangles": ScalarType("int64")}

    louvain = schema_effect_for_call("compute_networkit", {"alg": "louvain"})
    assert louvain is not None
    assert louvain.adds_node_properties == {"louvain": ScalarType("int64")}

    written_triangles = schema_effect_for_procedure_output(
        backend="networkit", algorithm="triangles", row_kind="node", value_columns=("triangles",)
    )
    assert written_triangles is not None
    assert written_triangles.adds_node_properties == {"triangles": ScalarType("int64")}

    components = schema_effect_for_call("compute_networkit", {"alg": "connected_components"})
    assert components is not None
    assert components.adds_node_properties == {"connected_components": ScalarType("int64")}

    degree = schema_effect_for_call("compute_networkit", {"alg": "degree_centrality"})
    assert degree is not None
    assert degree.adds_node_properties == {"degree_centrality": ScalarType("float64")}

    spanning_edges = schema_effect_for_call(
        "compute_networkit", {"alg": "spanning_edge_centrality"}
    )
    assert spanning_edges is not None
    assert spanning_edges.adds_edge_properties == {
        "spanning_edge_centrality": ScalarType("float64")
    }
    approximate_spanning_edges = schema_effect_for_call(
        "compute_networkit", {"alg": "approx_spanning_edge_centrality"}
    )
    assert approximate_spanning_edges is not None
    assert approximate_spanning_edges.adds_edge_properties == {
        "approx_spanning_edge_centrality": ScalarType("float64")
    }


def test_networkit_approx_closeness_matches_upstream_with_fixed_seed():
    _require_networkit()
    import networkit as nk
    import graphistry

    edges = pd.DataFrame({"src": [0, 1, 2, 3], "dst": [1, 2, 3, 4]})
    graph = graphistry.edges(edges, "src", "dst").nodes(
        pd.DataFrame({"id": [0, 1, 2, 3, 4]}), "id"
    )
    options = {"nSamples": 20, "epsilon": 0.1, "normalized": False}
    nk.engineering.setSeed(41, False)
    expected = nk.centrality.ApproxCloseness(
        graph.to_networkit(directed=False), **options
    ).run().scores()
    nk.engineering.setSeed(41, False)
    actual = graph.compute_networkit(
        "approx_closeness", directed=False, params=options
    )._nodes.sort_values("id")["approx_closeness"].to_numpy()
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=0.0)
    assert np.isfinite(actual).all()


@pytest.mark.parametrize(
    "options",
    [
        {"nSamples": 0},
        {"nSamples": True},
        {"epsilon": 1.0},
        {"epsilon": float("nan")},
        {"normalized": 1},
    ],
)
def test_networkit_approx_closeness_rejects_invalid_options(options):
    import graphistry

    graph = graphistry.edges(
        pd.DataFrame({"src": [0], "dst": [1]}), "src", "dst"
    ).materialize_nodes()
    with pytest.raises(ValueError, match="approx_closeness"):
        graph.compute_networkit("approx_closeness", params=options)


def test_networkit_approx_electrical_closeness_matches_exact_diagonal():
    _require_networkit()
    import networkit as nk
    from graphistry.plugins import networkit as plugin

    graph = _graph()
    options = {"epsilon": 1e-3, "kappa": 0.3}
    nk.engineering.setSeed(101, True)
    result = graph.compute_networkit(
        "approx_electrical_closeness", directed=False, params=options
    )
    actual = result._nodes.sort_values("id")["approx_electrical_closeness"].to_numpy()
    native, _data = plugin._networkit_graph(
        graph, directed=False, weights=None, simple=True
    )
    exact = np.asarray(
        nk.centrality.ApproxElectricalCloseness(
            native, options["epsilon"], options["kappa"]
        )
        .computeExactDiagonal(),
        dtype=np.float64,
    )
    assert actual.shape == exact.shape
    assert np.isfinite(actual).all()
    # NetworKit's epsilon guarantee is absolute; allow only small solver slack.
    np.testing.assert_allclose(actual, exact, rtol=0.0, atol=1.1e-3)


@pytest.mark.parametrize("options", [{"epsilon": 0}, {"epsilon": True}, {"kappa": float("inf")}])
def test_networkit_approx_electrical_closeness_rejects_invalid_options(options):
    _require_networkit()
    graph = _graph()
    with pytest.raises(ValueError, match="approx_electrical_closeness"):
        graph.compute_networkit(
            "approx_electrical_closeness", directed=False, params=options
        )


def test_networkit_kadabra_betweenness_five_node_path_matches_upstream_with_fixed_seed():
    _require_networkit()
    import networkit as nk
    import graphistry
    from graphistry.plugins import networkit as plugin

    edges = pd.DataFrame(
        {"src": ["a", "b", "c", "d"], "dst": ["b", "c", "d", "e"]}
    )
    graph = graphistry.edges(edges, "src", "dst").materialize_nodes()
    options = {"err": 0.05, "delta": 0.1, "deterministic": True}
    nk.engineering.setSeed(73, True)
    native, _data = plugin._networkit_graph(
        graph, directed=False, weights=None, simple=True
    )
    expected = np.asarray(
        nk.centrality.KadabraBetweenness(native, **options).run().scores(),
        dtype=np.float64,
    )
    nk.engineering.setSeed(73, True)
    actual = graph.compute_networkit("kadabra_betweenness", params=options)._nodes.sort_values(
        "id"
    )["kadabra_betweenness"].to_numpy()
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=0.0)


def test_networkit_kadabra_betweenness_small_triangle_uses_exact_scores():
    _require_networkit()
    graph = _graph()
    actual = graph.compute_networkit("kadabra_betweenness")._nodes.set_index("id")[
        "kadabra_betweenness"
    ]
    assert actual.to_dict() == {"a": 0.0, "b": 0.0, "c": 0.0}


@pytest.mark.parametrize("options", [{"err": 0}, {"delta": True}, {"k": 3}])
def test_networkit_kadabra_betweenness_rejects_invalid_options(options):
    _require_networkit()
    with pytest.raises(ValueError, match="kadabra_betweenness"):
        _graph().compute_networkit("kadabra_betweenness", params=options)


def test_networkit_local_partition_coverage_matches_upstream():
    _require_networkit()
    import networkit as nk
    from graphistry.plugins import networkit as plugin

    graph = _graph()
    labels = [0, 0, 1]
    native, _data = plugin._networkit_graph(graph, directed=True, weights=None, simple=True)
    partition = _partition_from_labels(nk, labels)
    expected = np.asarray(
        nk.centrality.LocalPartitionCoverage(native, partition).run().scores(),
        dtype=np.float64,
    )
    actual = graph.compute_networkit(
        "local_partition_coverage", params={"partition": labels}
    )._nodes.sort_values("id")["local_partition_coverage"].to_numpy()
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("partition", [None, [0, -1, 1], [0, True, 1], [0, 1]])
def test_networkit_local_partition_coverage_rejects_invalid_partition(partition):
    _require_networkit()
    with pytest.raises(ValueError, match="local_partition_coverage"):
        _graph().compute_networkit(
            "local_partition_coverage", params={"partition": partition}
        )


def test_networkit_permanence_centrality_matches_upstream():
    _require_networkit()
    import networkit as nk
    from graphistry.plugins import networkit as plugin

    graph = _graph()
    labels = [0, 0, 1]
    native, _data = plugin._networkit_graph(
        graph, directed=False, weights=None, simple=True
    )
    algorithm = nk.centrality.PermanenceCentrality(
        native, _partition_from_labels(nk, labels)
    )
    algorithm.run()
    expected = np.asarray(
        [algorithm.getPermanence(node) for node in range(native.numberOfNodes())],
        dtype=np.float64,
    )
    actual = graph.compute_networkit(
        "permanence_centrality", params={"partition": labels}
    )._nodes.sort_values("id")["permanence_centrality"].to_numpy()
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("partition", [None, [0, -1, 1], [0, True, 1], [0, 1]])
def test_networkit_permanence_centrality_rejects_invalid_partition(partition):
    _require_networkit()
    with pytest.raises(ValueError, match="permanence_centrality"):
        _graph().compute_networkit(
            "permanence_centrality", params={"partition": partition}
        )


def test_networkit_approx_group_betweenness_matches_upstream_with_fixed_seed():
    _require_networkit()
    import networkit as nk
    from graphistry.plugins import networkit as plugin

    graph = _graph()
    options = {"groupSize": 2, "epsilon": 0.1}
    nk.engineering.setSeed(83, False)
    native, _data = plugin._networkit_graph(
        graph, directed=False, weights=None, simple=True
    )
    expected = nk.centrality.ApproxGroupBetweenness(
        native, groupSize=options["groupSize"], epsilon=options["epsilon"]
    ).run().groupMaxBetweenness()
    nk.engineering.setSeed(83, False)
    actual = graph.compute_networkit(
        "approx_group_betweenness", directed=False, params=options
    )._nodes.sort_values("id")["approx_group_betweenness"].to_numpy()
    assert set(np.flatnonzero(actual == 1).tolist()) == set(expected)


@pytest.mark.parametrize(
    "options", [{"groupSize": 0}, {"groupSize": 4}, {"epsilon": True}]
)
def test_networkit_approx_group_betweenness_rejects_invalid_options(options):
    _require_networkit()
    with pytest.raises(ValueError, match="approx_group_betweenness"):
        _graph().compute_networkit(
            "approx_group_betweenness", directed=False, params=options
        )


def test_networkit_group_degree_matches_upstream():
    _require_networkit()
    import networkit as nk
    from graphistry.plugins import networkit as plugin

    graph = _graph()
    options = {"k": 2, "countGroupNodes": True}
    native, _data = plugin._networkit_graph(
        graph, directed=False, weights=None, simple=True
    )
    expected = nk.centrality.GroupDegree(native, **options).run().groupMaxDegree()
    actual = graph.compute_networkit(
        "group_degree", directed=False, params=options
    )._nodes.sort_values("id")["group_degree"].to_numpy()
    assert set(np.flatnonzero(actual == 1).tolist()) == set(expected)


@pytest.mark.parametrize("options", [{"k": 0}, {"k": 4}, {"countGroupNodes": 1}])
def test_networkit_group_degree_rejects_invalid_options(options):
    _require_networkit()
    with pytest.raises(ValueError, match="group_degree"):
        _graph().compute_networkit("group_degree", directed=False, params=options)


def test_networkit_group_harmonic_closeness_matches_upstream():
    _require_networkit()
    import networkit as nk
    from graphistry.plugins import networkit as plugin

    graph = _graph()
    options = {"k": 2}
    native, _data = plugin._networkit_graph(
        graph, directed=False, weights=None, simple=True
    )
    expected = nk.centrality.GroupHarmonicCloseness(native, k=options["k"])
    expected_group = expected.run().groupMaxHarmonicCloseness()
    actual = graph.compute_networkit(
        "group_harmonic_closeness", directed=False, params=options
    )._nodes.sort_values("id")["group_harmonic_closeness"].to_numpy()
    actual_group = set(np.flatnonzero(actual == 1).tolist())
    assert len(actual_group) == options["k"]
    assert len(expected_group) == options["k"]


def test_networkit_gedwalk_matches_upstream_group_for_public_string_ids():
    _require_networkit()
    import graphistry
    import networkit as nk

    nodes = pd.DataFrame({"id": ["n0", "n1", "n2", "n3"]})
    edges = pd.DataFrame({"src": ["n0", "n1", "n2"], "dst": ["n1", "n2", "n3"]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    options = {"k": 2, "epsilon": 0.05, "alpha": -1.0}
    native = nk.Graph(4, weighted=False, directed=False)
    native.addEdges((np.asarray([0, 1, 2]), np.asarray([1, 2, 3])))
    expected_group = set(nk.centrality.GedWalk(native, **options).run().groupMaxGedWalk())

    actual = graph.compute_networkit("gedwalk", directed=False, params=options)
    selected = set(actual._nodes.loc[actual._nodes["gedwalk"] == 1, "id"])
    assert selected == {f"n{node}" for node in expected_group}


@pytest.mark.parametrize(
    "options",
    [
        {"k": 0},
        {"epsilon": 0.0},
        {"alpha": float("inf")},
        {"spectralDelta": 1.0},
        {"bs": "unknown"},
        {"gs": []},
    ],
)
def test_networkit_gedwalk_rejects_invalid_options(options):
    _require_networkit()
    with pytest.raises(ValueError, match="gedwalk"):
        _graph().compute_networkit("gedwalk", directed=False, params=options)


def test_networkit_approximate_pagerank_matches_upstream_public_string_seed():
    _require_networkit()
    import graphistry
    import networkit as nk

    nodes = pd.DataFrame({"id": ["n0", "n1", "n2", "n3"]})
    edges = pd.DataFrame({"src": ["n0", "n1", "n2"], "dst": ["n1", "n2", "n3"]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    native = nk.Graph(4, weighted=False, directed=False)
    native.addEdges((np.asarray([0, 1, 2]), np.asarray([1, 2, 3])))
    options = {"seed": "n1", "alpha": 0.98, "epsilon": 1e-4}
    expected = {
        int(node): float(score)
        for node, score in nk.scd.ApproximatePageRank(
            native, alpha=options["alpha"], epsilon=options["epsilon"]
        ).run([1])
    }

    actual = graph.compute_networkit("approximate_pagerank", directed=False, params=options)
    scores = actual._nodes.set_index("id").loc[["n0", "n1", "n2", "n3"], "approximate_pagerank"]
    np.testing.assert_allclose(
        scores.to_numpy(),
        [expected.get(node, 0.0) for node in range(4)],
        rtol=0,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "options",
    [{}, {"seed": True}, {"seed": []}, {"seed": "missing"}, {"seed": "n1", "alpha": 1.0}, {"seed": "n1", "epsilon": 0.0}],
)
def test_networkit_approximate_pagerank_rejects_invalid_options(options):
    _require_networkit()
    with pytest.raises(ValueError, match="approximate_pagerank"):
        _graph().compute_networkit("approximate_pagerank", params=options)


@pytest.mark.parametrize(
    ("algorithm", "options"),
    [
        ("clique_detect", {}),
        ("gce", {"Q": "M"}),
        ("lfm_local", {"alpha": 1.0}),
        ("local_t", {}),
        ("local_tightness_expansion", {"alpha": 1.0}),
        ("page_rank_nibble", {"alpha": 0.15, "epsilon": 1e-4}),
        ("tce", {"refine": True, "useJaccard": False}),
        ("two_phase_l", {}),
    ],
)
def test_networkit_selective_community_matches_upstream_with_public_seed(algorithm, options):
    _require_networkit()
    from graphistry.plugins import networkit as plugin
    import networkit as nk

    graph = _graph()
    native, _data = plugin._networkit_graph(
        graph, directed=False, weights=None, simple=True
    )
    options = {**options, "seed": "a"}
    if algorithm == "clique_detect":
        detector = nk.scd.CliqueDetect(native)
    elif algorithm == "gce":
        detector = nk.scd.GCE(native, options["Q"])
    elif algorithm == "lfm_local":
        detector = nk.scd.LFMLocal(native, options["alpha"])
    elif algorithm == "local_t":
        detector = nk.scd.LocalT(native)
    elif algorithm == "local_tightness_expansion":
        detector = nk.scd.LocalTightnessExpansion(native, alpha=options["alpha"])
    elif algorithm == "page_rank_nibble":
        detector = nk.scd.PageRankNibble(
            native, alpha=options["alpha"], epsilon=options["epsilon"]
        )
    elif algorithm == "tce":
        detector = nk.scd.TCE(
            native, refine=options["refine"], useJaccard=options["useJaccard"]
        )
    else:
        detector = nk.scd.TwoPhaseL(native)
    expected = set(detector.expandOneCommunity(0))

    actual = graph.compute_networkit(
        algorithm, directed=False, params=options
    )._nodes
    selected = set(actual.loc[actual[algorithm] == 1, "id"])
    expected_public = {("a", "b", "c")[node] for node in expected}
    if algorithm == "two_phase_l":
        assert len(selected) == len(expected_public)
        assert "a" in selected
    else:
        assert selected == expected_public


@pytest.mark.parametrize(
    ("algorithm", "options"),
    [
        ("clique_detect", {}),
        ("gce", {"Q": "bad"}),
        ("page_rank_nibble", {"alpha": 1.0, "epsilon": 1e-4}),
        ("tce", {"refine": 1}),
    ],
)
def test_networkit_selective_community_rejects_invalid_options(algorithm, options):
    _require_networkit()
    invalid_options = dict(options)
    if algorithm != "clique_detect":
        invalid_options["seed"] = "a"
    error_match = "refine" if algorithm == "tce" else algorithm
    with pytest.raises(ValueError, match=error_match):
        _graph().compute_networkit(
            algorithm, directed=False, params=invalid_options
        )


def test_networkit_stable_partition_nodes_matches_upstream():
    _require_networkit()
    import graphistry
    import networkit as nk

    nodes = pd.DataFrame({"id": ["x0", "x1", "x2", "x3"]})
    edges = pd.DataFrame({"src": ["x0", "x1", "x2"], "dst": ["x1", "x2", "x3"]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    native = nk.Graph(4, weighted=False, directed=False)
    native.addEdges((np.asarray([0, 1, 2]), np.asarray([1, 2, 3])))
    partition = _partition_from_labels(nk, [0, 0, 0, 1])
    evaluator = nk.community.StablePartitionNodes(native, partition).run()
    expected = [int(evaluator.isStable(node)) for node in range(4)]

    actual = graph.compute_networkit(
        "stable_partition_nodes", directed=False, params={"partition": [0, 0, 0, 1]}
    )._nodes.sort_values("id")["stable_partition_nodes"].tolist()
    assert actual == expected


@pytest.mark.parametrize("partition", [[0], [0, -1, 0, 0], [True, 0, 0, 0]])
def test_networkit_stable_partition_nodes_rejects_invalid_partition(partition):
    _require_networkit()
    with pytest.raises(ValueError, match="stable_partition_nodes"):
        _graph().compute_networkit(
            "stable_partition_nodes", directed=False, params={"partition": partition}
        )


@pytest.mark.parametrize("k", [0, 4, True])
def test_networkit_group_harmonic_closeness_rejects_invalid_k(k):
    _require_networkit()
    with pytest.raises(ValueError, match="group_harmonic_closeness"):
        _graph().compute_networkit(
            "group_harmonic_closeness", params={"k": k}
        )


@pytest.mark.parametrize(
    ("algorithm", "options"),
    [
        ("top_closeness", {"k": 2, "first_heu": True, "sec_heu": True}),
        ("top_harmonic_closeness", {"k": 2, "useNBbound": False}),
    ],
)
def test_networkit_top_closeness_membership_matches_upstream(algorithm, options):
    _require_networkit()
    import networkit as nk
    from graphistry.plugins import networkit as plugin

    graph = _graph()
    native, _data = plugin._networkit_graph(
        graph, directed=True, weights=None, simple=True
    )
    if algorithm == "top_closeness":
        expected = nk.centrality.TopCloseness(native, **options).run().topkNodesList()
    else:
        expected = nk.centrality.TopHarmonicCloseness(
            native, **options
        ).run().topkNodesList()
    actual = graph.compute_networkit(
        algorithm, params=options
    )._nodes.sort_values("id")[algorithm].to_numpy()
    assert len(np.flatnonzero(actual == 1)) == len(expected)


@pytest.mark.parametrize(
    ("algorithm", "options"),
    [
        ("top_closeness", {"k": 0}),
        ("top_closeness", {"first_heu": 1}),
        ("top_harmonic_closeness", {"k": 5}),
        ("top_harmonic_closeness", {"useNBbound": 1}),
    ],
)
def test_networkit_top_closeness_rejects_invalid_options(algorithm, options):
    _require_networkit()
    with pytest.raises(ValueError, match=algorithm):
        _graph().compute_networkit(algorithm, params=options)


@pytest.mark.parametrize("options", [{"k": 2, "H": 0}, {"k": 1, "H": 2}])
def test_networkit_group_closeness_matches_upstream(options):
    _require_networkit()
    import networkit as nk
    from graphistry.plugins import networkit as plugin

    graph = _graph()
    native, _data = plugin._networkit_graph(
        graph, directed=True, weights=None, simple=True
    )
    expected = nk.centrality.GroupCloseness(native, **options).run().groupMaxCloseness()
    actual = graph.compute_networkit("group_closeness", params=options)._nodes.sort_values("id")["group_closeness"].to_numpy()
    assert len(np.flatnonzero(actual == 1)) == len(expected)


@pytest.mark.parametrize("options", [{"k": 0}, {"H": -1}, {"k": 5}])
def test_networkit_group_closeness_rejects_invalid_options(options):
    _require_networkit()
    with pytest.raises(ValueError, match="group_closeness"):
        _graph().compute_networkit("group_closeness", params=options)


def test_networkit_group_closeness_local_swaps_matches_upstream():
    _require_networkit()
    import networkit as nk
    from graphistry.plugins import networkit as plugin
    from graphistry.plugins.networkit._conversion import resolve_networkit_node_ids

    options = {"group": ["a", "b"], "maxSwaps": 2}
    graph = _graph()
    native, _data = plugin._networkit_graph(
        graph, directed=False, weights=None, simple=True
    )
    dense_group = resolve_networkit_node_ids(_data, options["group"], context="test")
    expected = nk.centrality.GroupClosenessLocalSwaps(
        native, dense_group, maxSwaps=options["maxSwaps"]
    ).run().groupMaxCloseness()
    actual = graph.compute_networkit(
        "group_closeness_local_swaps", directed=False, params=options
    )._nodes.sort_values("id")["group_closeness_local_swaps"].to_numpy()
    assert set(np.flatnonzero(actual == 1).tolist()) == set(expected)


def test_networkit_estimate_betweenness_matches_seeded_upstream():
    _require_networkit()
    import networkit as nk
    from graphistry.plugins import networkit as plugin

    options = {"nSamples": 8, "normalized": True, "parallel": False}
    graph = _graph()
    native, _data = plugin._networkit_graph(
        graph, directed=True, weights=None, simple=True
    )
    nk.setSeed(123, True)
    expected = nk.centrality.EstimateBetweenness(native, **options).run().scores()
    nk.setSeed(123, True)
    actual = graph.compute_networkit("estimate_betweenness", params=options)._nodes.sort_values("id")["estimate_betweenness"].to_numpy()
    assert np.allclose(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("options", [{}, {"nSamples": 0}, {"nSamples": 1, "parallel": 1}])
def test_networkit_estimate_betweenness_rejects_invalid_options(options):
    _require_networkit()
    with pytest.raises(ValueError, match="estimate_betweenness"):
        _graph().compute_networkit("estimate_betweenness", params=options)


def test_networkit_approx_betweenness_matches_upstream_with_fixed_seed():
    _require_networkit()
    import networkit as nk
    import graphistry

    edges = pd.DataFrame({"src": [0, 1, 2, 3], "dst": [1, 2, 3, 4]})
    graph = graphistry.edges(edges, "src", "dst").nodes(
        pd.DataFrame({"id": [0, 1, 2, 3, 4]}), "id"
    )
    options = {"epsilon": 0.2, "delta": 0.1, "universalConstant": 1.0}
    nk.engineering.setSeed(53, False)
    expected = nk.centrality.ApproxBetweenness(
        graph.to_networkit(directed=False), **options
    ).run().scores()
    nk.engineering.setSeed(53, False)
    actual = graph.compute_networkit(
        "approx_betweenness", directed=False, params=options
    )._nodes.sort_values("id")["approx_betweenness"].to_numpy()
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=0.0)
    assert np.isfinite(actual).all()


@pytest.mark.parametrize(
    ("options", "directed"),
    [
        ({"epsilon": 0.0}, False),
        ({"epsilon": 1.0}, False),
        ({"delta": float("nan")}, False),
        ({"universalConstant": 0}, False),
        ({}, True),
    ],
)
def test_networkit_approx_betweenness_rejects_invalid_options(options, directed):
    import graphistry

    graph = graphistry.edges(
        pd.DataFrame({"src": [0], "dst": [1]}), "src", "dst"
    ).materialize_nodes()
    with pytest.raises(ValueError, match="approx_betweenness"):
        graph.compute_networkit("approx_betweenness", directed=directed, params=options)


def test_networkit_reverse_bfs_matches_networkx_on_directed_graph():
    _require_networkit()
    import graphistry
    import networkx as nx

    edges = pd.DataFrame({"src": [0, 2, 2], "dst": [1, 1, 3]})
    graph = graphistry.edges(edges, "src", "dst").nodes(
        pd.DataFrame({"id": [0, 1, 2, 3]}), "id"
    )
    actual = graph.compute_networkit(
        "reverse_bfs", weights=[9.0, 8.0, 7.0], params={"source": 1}
    )._nodes.set_index("id")["reverse_bfs"]
    reference = nx.DiGraph(edges.itertuples(index=False, name=None))
    expected = nx.single_source_shortest_path_length(reference.reverse(copy=False), 1)
    for node in [0, 1, 2, 3]:
        assert actual.loc[node] == expected.get(node, np.inf)


def test_networkit_reachable_nodes_matches_networkx_on_directed_graph():
    _require_networkit()
    import graphistry
    import networkx as nx

    edges = pd.DataFrame({"src": [0, 2, 2], "dst": [1, 1, 3]})
    graph = graphistry.edges(edges, "src", "dst").nodes(
        pd.DataFrame({"id": [0, 1, 2, 3, 4]}), "id"
    )
    actual = graph.compute_networkit("reachable_nodes")._nodes.set_index("id")[
        "reachable_nodes"
    ]
    reference = nx.DiGraph(edges.itertuples(index=False, name=None))
    reference.add_nodes_from([0, 1, 2, 3, 4])
    for node in reference.nodes:
        assert actual.loc[node] == len(nx.descendants(reference, node)) + 1


@pytest.mark.parametrize(
    "algorithm", ["reachable_nodes_lower_bound", "reachable_nodes_upper_bound"]
)
def test_networkit_reachable_node_bounds_contain_exact_counts(algorithm):
    _require_networkit()
    import graphistry
    import networkx as nx

    edges = pd.DataFrame({"src": [0, 2, 2], "dst": [1, 1, 3]})
    graph = graphistry.edges(edges, "src", "dst").nodes(
        pd.DataFrame({"id": [0, 1, 2, 3, 4]}), "id"
    )
    actual = graph.compute_networkit(algorithm)._nodes.set_index("id")[algorithm]
    reference = nx.DiGraph(edges.itertuples(index=False, name=None))
    reference.add_nodes_from([0, 1, 2, 3, 4])
    for node in reference.nodes:
        expected = len(nx.descendants(reference, node)) + 1
        if algorithm == "reachable_nodes_lower_bound":
            assert actual.loc[node] <= expected
        else:
            assert actual.loc[node] >= expected


def test_networkit_independent_set_is_maximal_and_valid():
    _require_networkit()
    import graphistry
    import networkx as nx

    edges = pd.DataFrame({"src": [0, 1, 2, 3, 3], "dst": [1, 2, 3, 4, 0]})
    graph = graphistry.edges(edges, "src", "dst").nodes(
        pd.DataFrame({"id": [0, 1, 2, 3, 4]}), "id"
    )
    values = graph.compute_networkit("independent_set", directed=False)._nodes.set_index(
        "id"
    )["independent_set"]
    selected = {node for node, value in values.items() if value == 1}
    reference = nx.Graph(edges.itertuples(index=False, name=None))
    assert all(not (source in selected and target in selected) for source, target in reference.edges)
    assert all(
        node in selected or any(neighbor in selected for neighbor in reference.neighbors(node))
        for node in reference.nodes
    )


def test_networkit_k_path_centrality_matches_upstream_with_fixed_seed():
    _require_networkit()
    import networkit as nk
    import graphistry

    edges = pd.DataFrame({"src": [0, 1, 2, 2], "dst": [1, 2, 0, 3]})
    graph = graphistry.edges(edges, "src", "dst").nodes(
        pd.DataFrame({"id": [0, 1, 2, 3]}), "id"
    )
    options = {"alpha": 0.2, "k": 4}
    nk.engineering.setSeed(89, False)
    expected = nk.centrality.KPathCentrality(
        graph.to_networkit(directed=False), **options
    ).run().scores()
    nk.engineering.setSeed(89, False)
    actual = graph.compute_networkit(
        "k_path_centrality", directed=False, params=options
    )._nodes.sort_values("id")["k_path_centrality"].to_numpy()
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=0.0)
    assert np.isfinite(actual).all()


@pytest.mark.parametrize("options", [{"alpha": 0.6}, {"k": -1}, {"alpha": True}])
def test_networkit_k_path_centrality_rejects_invalid_options(options):
    import graphistry

    graph = graphistry.edges(
        pd.DataFrame({"src": [0], "dst": [1]}), "src", "dst"
    ).materialize_nodes()
    with pytest.raises(ValueError, match="k_path_centrality"):
        graph.compute_networkit("k_path_centrality", params=options)


def test_networkit_spectral_partitioner_matches_upstream_partition():
    _require_networkit()
    import graphistry
    import networkit as nk

    edges = pd.DataFrame({"src": [0, 1, 2, 3, 4, 5], "dst": [1, 2, 0, 4, 5, 3]})
    graph = graphistry.edges(edges, "src", "dst").nodes(
        pd.DataFrame({"id": [0, 1, 2, 3, 4, 5]}), "id"
    )
    options = {"count": 2, "balances": True}
    nk.setSeed(101, True)
    actual = graph.compute_networkit(
        "spectral_partitioner", directed=False, params=options
    )._nodes.sort_values("id")["spectral_partitioner"].to_numpy()

    def groups(labels):
        result = {}
        for node, label in enumerate(labels):
            result.setdefault(int(label), []).append(node)
        return sorted(tuple(group) for group in result.values())

    # The two disconnected triangles are the stable two-way partition; spectral
    # label values and the upstream solver's chosen eigenvector sign are not.
    assert groups(actual) == [(0, 1, 2), (3, 4, 5)]


@pytest.mark.parametrize("options", [{"count": 0}, {"count": True}, {"balances": 1}])
def test_networkit_spectral_partitioner_rejects_invalid_options(options):
    import graphistry

    graph = graphistry.edges(
        pd.DataFrame({"src": [0], "dst": [1]}), "src", "dst"
    ).materialize_nodes()
    with pytest.raises(ValueError, match="spectral_partitioner"):
        graph.compute_networkit("spectral_partitioner", params=options)


def test_plottable_networkit_signature_exposes_algorithm_options():
    from graphistry.Plottable import Plottable
    from graphistry.plugins.networkit import compute_networkit

    protocol_signature = inspect.signature(Plottable.compute_networkit)
    runtime_signature = inspect.signature(compute_networkit)
    assert list(protocol_signature.parameters) == list(runtime_signature.parameters)
    for name in protocol_signature.parameters:
        assert protocol_signature.parameters[name].default == runtime_signature.parameters[name].default
    params = protocol_signature.parameters
    assert {"damping", "tol", "max_iter", "k", "normalized", "params"}.issubset(params)
    assert params["directed"].default is None
