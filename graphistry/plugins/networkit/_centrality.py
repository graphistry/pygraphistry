from __future__ import annotations

import types
from typing import Mapping, Optional, Protocol, Sequence

import numpy as np

from graphistry.plugins._cpu_graph_substrate import DenseGraphInput
from graphistry.plugins.networkit._conversion import _networkit
from graphistry.plugins.networkit._options import (
    OptionValue,
    _option_bool,
    _option_float,
    _option_int,
)


class NativeGraph(Protocol):
    def numberOfNodes(self) -> int: ...
    def numberOfEdges(self) -> int: ...
    def degree(self, node: int) -> int: ...
    def numberOfSelfLoops(self) -> int: ...


class Components(Protocol):
    def numberOfComponents(self) -> int: ...
    def getComponentSizes(self) -> Mapping[int, int]: ...

def _components(nk: types.ModuleType, graph: NativeGraph) -> Components:
    return nk.components.ConnectedComponents(graph).run()


def run_networkit_centrality(
    alg: str,
    graph: NativeGraph,
    data: DenseGraphInput,
    params: Optional[Mapping[str, OptionValue]],
    directed: bool,
    damping: float,
    tol: float,
    max_iter: Optional[int],
    k: Optional[int],
    normalized: bool,
) -> Optional[Sequence[object]]:
    nk = _networkit()
    if alg == "pagerank":
        pagerank = nk.centrality.PageRank(graph, damp=float(damping), tol=float(tol))
        if max_iter is not None:
            pagerank.maxIterations = max_iter
        values = pagerank.run().scores()
        return values
    elif alg == "betweenness":
        if k is None:
            algorithm = nk.centrality.Betweenness(graph, normalized=normalized)
        else:
            algorithm = nk.centrality.EstimateBetweenness(graph, nSamples=k, normalized=normalized)
        values = algorithm.run().scores()
        if not directed and not normalized:
            values = [value * 0.5 for value in values]
        return values
    elif alg == "estimate_betweenness":
        options = params or {}
        normalized_estimate = _option_bool(options, "normalized", False)
        default_samples = 100
        values = nk.centrality.EstimateBetweenness(
            graph,
            nSamples=_option_int(options, "nSamples", default_samples),
            normalized=normalized_estimate,
            parallel=_option_bool(options, "parallel", False),
        ).run().scores()
        if not directed and not normalized_estimate:
            values = [value * 0.5 for value in values]
        return values
    elif alg == "degree_centrality":
        out_degree = True if params is None else params.get("outDeg", True)
        values = nk.centrality.DegreeCentrality(
            graph,
            normalized=normalized,
            outDeg=bool(out_degree),
        ).run().scores()
        return values
    elif alg == "normalized_core_number":
        values = [
            float(value)
            if np.isfinite(value)
            else 0.0
            for value in nk.centrality.CoreDecomposition(graph, normalized=True).run().scores()
        ]
        return values
    elif alg == "forest_centrality":
        options = params or {}
        augmented, root = nk.graphtools.createAugmentedGraph(graph)
        diagonal = nk.centrality.ForestCentrality(
            augmented,
            root,
            eps=_option_float(options, "eps", 0.1),
            kappa=_option_float(options, "kappa", 0.3),
        ).run().getDiagonal()
        values = [float(value) for node, value in enumerate(diagonal) if node != root]
        return values
    elif alg == "k_path_centrality":
        options = params or {}
        values = nk.centrality.KPathCentrality(
            graph,
            alpha=_option_float(options, "alpha", 0.2),
            k=_option_int(options, "k", 0),
        ).run().scores()
        return values
    elif alg == "eigenvector_centrality":
        if directed:
            values = _directed_eigenvector(nk, graph, tol=tol, max_iter=max_iter)
            return values
        spectral_fallback = nk.graphtools.isBipartite(graph)
        if not spectral_fallback:
            spectral_fallback = (
                nk.components.ConnectedComponents(graph).run().numberOfComponents() != 1
            )
        if spectral_fallback:
            values = nk.centrality.SciPyEVZ(graph, normalized=True).run().scores()
            values = _canonicalize_eigenvector(values)
        else:
            values = nk.centrality.EigenvectorCentrality(graph, tol=tol).run().scores()
        return values
    elif alg == "katz_centrality":
        katz_options = params or {}
        values = nk.centrality.KatzCentrality(
            graph,
            alpha=_option_float(katz_options, "alpha", 0.0),
            beta=_option_float(katz_options, "beta", 0.1),
            tol=_option_float(katz_options, "tol", 1e-8),
        ).run().scores()
        norm = float(np.linalg.norm(np.asarray(values, dtype=np.float64)))
        if norm > 0.0:
            values = [float(value) / norm for value in values]
        return values
    elif alg == "laplacian_centrality":
        values = nk.centrality.LaplacianCentrality(graph, normalized=normalized).run().scores()
        return values
    elif alg == "sfigality":
        values = [
            float(value) if np.isfinite(value) else 0.0
            for value in nk.centrality.Sfigality(graph).run().scores()
        ]
        return values
    elif alg == "approx_closeness":
        options = params or {}
        values = nk.centrality.ApproxCloseness(
            graph,
            nSamples=_option_int(options, "nSamples", 64),
            epsilon=_option_float(options, "epsilon", 0.1),
            normalized=_option_bool(options, "normalized", normalized),
        ).run().scores()
        return values
    elif alg == "approx_electrical_closeness":
        # NetworKit segfaults on an isolated node and returns NaN across components
        if graph.numberOfNodes() < 2 or _components(nk, graph).numberOfComponents() != 1:
            raise ValueError(
                "NetworKit approx_electrical_closeness needs a connected graph of at least two nodes; "
                "select one component first, for example with compute_networkit('connected_components', directed=False)."
            )
        options = params or {}
        values = nk.centrality.ApproxElectricalCloseness(
            graph,
            _option_float(options, "epsilon", 0.1),
            _option_float(options, "kappa", 0.3),
        ).run().getDiagonal()
        return values
    elif alg == "approx_betweenness":
        options = params or {}
        values = nk.centrality.ApproxBetweenness(
            graph,
            epsilon=_option_float(options, "epsilon", 0.01),
            delta=_option_float(options, "delta", 0.1),
            universalConstant=_option_float(options, "universalConstant", 1.0),
        ).run().scores()
        return values
    elif alg == "kadabra_betweenness":
        options = params or {}
        if graph.numberOfNodes() <= 3 or graph.numberOfEdges() == 0:
            return nk.centrality.Betweenness(graph, normalized=True).run().scores()
        sizes = _components(nk, graph).getComponentSizes().values()
        if graph.numberOfEdges() - graph.numberOfSelfLoops() == sum(size * (size - 1) // 2 for size in sizes):
            # every component is a clique, so every betweenness is 0; NetworKit's sampler never stops on such a graph
            return [0.0] * graph.numberOfNodes()
        values = nk.centrality.KadabraBetweenness(
            graph,
            err=_option_float(options, "err", 0.01),
            delta=_option_float(options, "delta", 0.1),
            deterministic=_option_bool(options, "deterministic", False),
            k=_option_int(options, "k", 0),
            unionSample=_option_int(options, "unionSample", 0),
            startFactor=_option_int(options, "startFactor", 100),
        ).run().scores()
        return values
    elif alg == "local_partition_coverage":
        options = params or {}
        labels = options["partition"]
        if not isinstance(labels, (list, tuple)) or len(labels) != graph.numberOfNodes():
            raise ValueError("NetworKit local_partition_coverage partition must have one label per dense graph node.")
        partition = nk.structures.Partition(len(labels), [int(label) for label in labels])
        values = nk.centrality.LocalPartitionCoverage(graph, partition).run().scores()
        return values
    return None


def _canonicalize_eigenvector(values: Sequence[object]) -> Sequence[object]:
    array = np.asarray(values, dtype=np.float64)
    if array.size and array[int(np.argmax(np.abs(array)))] < 0:
        array = -array
    return array.tolist()


def _directed_eigenvector(
    nk: types.ModuleType,
    graph: NativeGraph,
    *,
    tol: float,
    max_iter: Optional[int],
) -> Sequence[object]:
    node_count = graph.numberOfNodes()
    if node_count == 1:
        return [1.0]
    matrix = nk.algebraic.adjacencyMatrix(graph).transpose()
    if node_count <= 2:
        eigenvalues, eigenvectors = np.linalg.eig(matrix.toarray())
        leading = int(np.argmax(eigenvalues.real))
        values = np.abs(eigenvectors[:, leading])
    else:
        from scipy.sparse.linalg import eigs

        _eigenvalues, eigenvectors = eigs(
            matrix,
            k=1,
            which="LR",
            tol=tol,
            maxiter=max_iter or 1000,
        )
        values = np.abs(eigenvectors[:, 0])
    norm = float(np.linalg.norm(values))
    return _canonicalize_eigenvector(values / norm if norm > 0.0 else values)
