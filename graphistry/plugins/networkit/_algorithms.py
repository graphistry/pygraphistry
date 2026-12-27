"""Route NetworKit procedures to their algorithm-family adapters."""

from __future__ import annotations

from typing import Iterable, Mapping, Optional, Protocol, Sequence

from graphistry.plugins._cpu_graph_substrate import DenseGraphInput
from graphistry.plugins.networkit._options import OptionValue
from graphistry.plugins.networkit._centrality import run_networkit_centrality
from graphistry.plugins.networkit._community import run_networkit_community
from graphistry.plugins.networkit._components import run_networkit_components
from graphistry.plugins.networkit._distance import run_networkit_distance
from graphistry.plugins.networkit import _centrality, _community, _components
from graphistry.plugins.networkit._spec import NETWORKIT_ALGORITHM_SPECS


class NativeGraph(Protocol):
    def numberOfNodes(self) -> int: ...
    def numberOfEdges(self) -> int: ...
    def degree(self, node: int) -> int: ...
    def numberOfSelfLoops(self) -> int: ...
    def iterEdges(self) -> Iterable[tuple[int, int]]: ...


def _run_native_spec(
    alg: str, graph: NativeGraph, params: Optional[Mapping[str, OptionValue]]
) -> Optional[Sequence[object]]:
    spec = NETWORKIT_ALGORITHM_SPECS[alg]
    if spec.native is None:
        return None
    native_loader = {
        "centrality": _centrality._networkit,
        "community": _community._networkit,
        "components": _components._networkit,
    }.get(spec.handler_family)
    if native_loader is None:
        return None
    native: object = native_loader()
    for name in spec.native:
        native = getattr(native, name)  # hygiene-ok: dynamic-attr -- native module paths are declared in AlgorithmSpec.
    options = params or {}
    native_params = {
        native_name: options.get(option_name, spec.params[option_name].default)
        for option_name, native_name in spec.native_params
        if options.get(option_name, spec.params[option_name].default) is not None
    }
    result = native(graph, **native_params).run()  # type: ignore[operator]
    for name in spec.native_result:
        result = getattr(result, name)()  # hygiene-ok: dynamic-attr -- result accessors are declared in AlgorithmSpec.
    return result


def compute_networkit_values(
    alg: str, graph: NativeGraph, data: DenseGraphInput,
    params: Optional[Mapping[str, OptionValue]], directed: bool, damping: float,
    tol: float, max_iter: Optional[int], k: Optional[int], normalized: bool,
) -> Optional[Sequence[object]]:
    native_values = _run_native_spec(alg, graph, params)
    if native_values is not None:
        return native_values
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
