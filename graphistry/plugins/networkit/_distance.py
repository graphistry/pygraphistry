from __future__ import annotations

from typing import Iterable, Mapping, Optional, Protocol, Sequence, cast

import numpy as np

from graphistry.plugins._cpu_graph_substrate import DenseGraphInput
from graphistry.plugins.networkit._conversion import _networkit, resolve_networkit_node_ids
from graphistry.plugins.networkit._options import (
    OptionValue,
    _option_bool,
    _option_float,
    _option_group_node_ids,
    _option_int,
    _option_optional_int,
    _option_seed_node_ids,
)


class NativeGraph(Protocol):
    def numberOfNodes(self) -> int: ...
    def degree(self, node: int) -> int: ...
    def iterEdges(self) -> Iterable[tuple[int, int]]: ...

def run_networkit_distance(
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
    if alg == "closeness":
        variant_name = "generalized" if params is None else params.get("variant", "generalized")
        variant = (
            nk.centrality.ClosenessVariant.GENERALIZED
            if variant_name == "generalized"
            else nk.centrality.ClosenessVariant.STANDARD
        )
        values = nk.centrality.Closeness(graph, normalized=normalized, variant=variant).run().scores()
        return values
    elif alg == "harmonic_closeness":
        values = nk.centrality.HarmonicCloseness(graph, normalized=normalized).run().scores()
        return values
    elif alg == "bfs":
        assert params is not None
        source_id = params["source"]
        source_vid = resolve_networkit_node_ids(data, [source_id], context=alg)[0]
        values = nk.distance.BFS(graph, source_vid).run().getDistances()
        return _normalize_distance_sentinels(values)
    elif alg == "reverse_bfs":
        assert params is not None
        source_id = params["source"]
        source_vid = resolve_networkit_node_ids(data, [source_id], context=alg)[0]
        values = nk.distance.ReverseBFS(
            graph, source_vid
        ).run().getDistances()
        return _normalize_distance_sentinels(values)
    elif alg in {"reachable_nodes", "reachable_nodes_lower_bound", "reachable_nodes_upper_bound"}:
        exact = alg == "reachable_nodes"
        reachable = nk.reachability.ReachableNodes(graph, exact=exact).run()
        getter = {
            "reachable_nodes": reachable.numberOfReachableNodes,
            "reachable_nodes_lower_bound": reachable.numberOfReachableNodesLB,
            "reachable_nodes_upper_bound": reachable.numberOfReachableNodesUB,
        }[alg]
        values = [int(getter(node)) for node in range(graph.numberOfNodes())]
        return values
    elif alg == "spectral_partitioner":
        options = params or {}
        algorithm = nk.community.SpectralPartitioner(
            graph,
            _option_int(options, "count", 2),
            _option_bool(options, "balances", True),
        )
        algorithm.run()
        values = algorithm.getPartition().getVector()
        return values
    elif alg == "dijkstra":
        assert params is not None
        source_id = params["source"]
        source_vid = resolve_networkit_node_ids(data, [source_id], context=alg)[0]
        values = nk.distance.Dijkstra(graph, source_vid).run().getDistances()
        return _normalize_distance_sentinels(values)
    elif alg == "topological_sort":
        try:
            order = nk.graphtools.topologicalSort(graph)
        except RuntimeError as exc:
            raise ValueError("NetworKit topological_sort requires an acyclic directed graph.") from exc
        if len(order) != graph.numberOfNodes() or len(set(order)) != graph.numberOfNodes():
            raise ValueError("NetworKit topological_sort requires an acyclic directed graph.")
        values = np.empty(graph.numberOfNodes(), dtype=np.int64)
        for rank, node in enumerate(order):
            values[int(node)] = rank
        if any(values[int(source)] >= values[int(target)] for source, target in graph.iterEdges()):
            raise ValueError("NetworKit topological_sort requires an acyclic directed graph.")
        return values.tolist()
    return None


def _normalize_distance_sentinels(values: Sequence[object]) -> Sequence[object]:
    limit = np.finfo(np.float64).max
    normalized: list[object] = []
    for value in values:
        if isinstance(value, (int, float, np.integer, np.floating)):
            number = float(value)
            normalized.append(float("inf") if number >= limit else value)
        else:
            normalized.append(value)
    return normalized
