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

def run_networkit_components(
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
    if alg == "connected_components":
        values = nk.components.ConnectedComponents(graph).run().getPartition().getVector()
        return values
    elif alg == "parallel_connected_components":
        values = nk.components.ParallelConnectedComponents(graph).run().getPartition().getVector()
        return values
    elif alg == "weakly_connected_components":
        values = nk.components.WeaklyConnectedComponents(graph).run().getPartition().getVector()
        return values
    elif alg == "strongly_connected_components":
        values = nk.components.StronglyConnectedComponents(graph).run().getPartition().getVector()
        return values
    elif alg == "core_number":
        values = [int(value) for value in nk.centrality.CoreDecomposition(graph).run().scores()]
        return values
    elif alg == "independent_set":
        values = [
            int(member)
            for member in nk.independentset.Luby().run(graph)
        ]
        return values
    elif alg == "articulation_points":
        components = nk.components.BiconnectedComponents(graph).run().getComponents()
        membership_counts = np.zeros(graph.numberOfNodes(), dtype=np.int64)
        for component in components:
            for node in component:
                membership_counts[int(node)] += 1
        values = (membership_counts > 1).astype(np.int64)
        return values.tolist()
    elif alg == "spectral_coloring":
        if bool((data.pairs[:, 0] == data.pairs[:, 1]).any()):
            raise ValueError("NetworKit spectral_coloring does not support self-loops.")
        try:
            coloring = nk.coloring.SpectralColoring(graph)
            coloring.run()
            coloring_values = coloring.getColoring()
            if isinstance(coloring_values, dict):
                values = [coloring_values[node] for node in range(graph.numberOfNodes())]
            else:
                values = coloring_values
        except RuntimeError:
            adjacency: list[set[int]] = [set() for _ in range(graph.numberOfNodes())]
            for source, target in graph.iterEdges():
                adjacency[source].add(target)
                adjacency[target].add(source)
            colors = [-1] * graph.numberOfNodes()
            for node in sorted(range(graph.numberOfNodes()), key=lambda vid: (-len(adjacency[vid]), vid)):
                used = {colors[neighbor] for neighbor in adjacency[node] if colors[neighbor] >= 0}
                color = 0
                while color in used:
                    color += 1
                colors[node] = color
            values = colors
        return values
    elif alg == "triangles":
        clustering = nk.centrality.LocalClusteringCoefficient(graph).run().scores()
        values = [
            int(round(float(clustering[vid]) * graph.degree(vid) * (graph.degree(vid) - 1) / 2.0))
            for vid in range(graph.numberOfNodes())
        ]
        return values
    return None
