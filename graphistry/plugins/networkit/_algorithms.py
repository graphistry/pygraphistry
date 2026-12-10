"""Route NetworKit procedures to their algorithm-family adapters."""

from __future__ import annotations

from typing import Iterable, Mapping, Optional, Protocol, Sequence

from graphistry.plugins._cpu_graph_substrate import DenseGraphInput
from graphistry.plugins.networkit._options import OptionValue
from graphistry.plugins.networkit._centrality import run_networkit_centrality
from graphistry.plugins.networkit._community import run_networkit_community
from graphistry.plugins.networkit._components import run_networkit_components
from graphistry.plugins.networkit._distance import run_networkit_distance


class NativeGraph(Protocol):
    def numberOfNodes(self) -> int: ...
    def numberOfEdges(self) -> int: ...
    def degree(self, node: int) -> int: ...
    def iterEdges(self) -> Iterable[tuple[int, int]]: ...


def compute_networkit_values(
    alg: str, graph: NativeGraph, data: DenseGraphInput,
    params: Optional[Mapping[str, OptionValue]], directed: bool, damping: float,
    tol: float, max_iter: Optional[int], k: Optional[int], normalized: bool,
) -> Optional[Sequence[object]]:
    runners = (
        run_networkit_community,
        run_networkit_components,
        run_networkit_distance,
        run_networkit_centrality,
    )
    for runner in runners:
        values = runner(alg, graph, data, params, directed, damping, tol, max_iter, k, normalized)
        if values is not None:
            return values
    return None
