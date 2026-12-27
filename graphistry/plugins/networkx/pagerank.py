"""PageRank shared by ``compute_networkx("pagerank")`` and ``CALL graphistry.nx.pagerank()``."""

from __future__ import annotations

from types import ModuleType
from typing import Dict, Hashable, Iterable, List, Optional, Protocol, Tuple

import numpy as np
import pandas as pd

from graphistry.compute.typing import DataFrameT
from graphistry.plugins._cpu_graph_substrate import validate_nonnegative_finite_weights


class NetworkXGraph(Protocol):
    """The part of a NetworkX graph that PageRank reads."""

    def is_directed(self) -> bool: ...

    def nodes(self) -> Iterable[Hashable]: ...

    def edges(self, data: str = ..., default: float = ...) -> Iterable[Tuple[Hashable, ...]]: ...


def pagerank_edge_columns(
    edges: Optional[DataFrameT], source: str, destination: str, weight: Optional[str]
) -> List[str]:
    """Edge columns that PageRank reads, after checking that ``weight`` names one of them."""
    if weight is None:
        return [source, destination]
    if not isinstance(weight, str):
        raise ValueError(f"PageRank weight {weight!r} must be the name of an edge column")
    if edges is not None and weight not in edges.columns:
        raise ValueError(f"PageRank weight {weight!r} is not an edge column")
    return list(dict.fromkeys((source, destination, weight)))


def networkx_pagerank_graph(
    nx: ModuleType,
    nodes: Iterable[Hashable],
    edges: pd.DataFrame,
    source: str,
    destination: str,
    *,
    directed: bool,
    weight: Optional[str] = None,
) -> NetworkXGraph:
    """Build a multigraph, which keeps parallel edges, with ``weight`` as an edge attribute."""
    graph_nx = nx.MultiDiGraph() if directed else nx.MultiGraph()
    graph_nx.add_nodes_from(nodes)
    if edges.empty:
        return graph_nx
    pairs = edges[[source, destination]].itertuples(index=False, name=None)
    if weight is None:
        graph_nx.add_edges_from(pairs)
    else:
        weights = edges[weight].tolist()
        graph_nx.add_edges_from((s, d, {weight: value}) for (s, d), value in zip(pairs, weights))
    return graph_nx


def networkx_pagerank_scores(
    graph_nx: NetworkXGraph,
    *,
    alpha: float = 0.85,
    max_iter: int = 100,
    tol: float = 1.0e-6,
    weight: Optional[str] = None,
) -> Dict[Hashable, float]:
    """Score nodes by power iteration, without needing SciPy.

    Parallel edges add up. Each edge counts as one unless ``weight`` names an edge attribute.
    An undirected self-loop counts once, as in ``networkx.pagerank`` on a simple graph.
    """
    nodes = list(graph_nx.nodes())
    if not nodes:
        return {}
    node_count = len(nodes)
    positions = {node: position for position, node in enumerate(nodes)}
    if weight is not None and not isinstance(weight, str):
        raise ValueError(f"PageRank weight {weight!r} must name an edge attribute")
    edges = list(graph_nx.edges() if weight is None else graph_nx.edges(data=weight, default=1))
    sources = np.array([positions[edge[0]] for edge in edges], dtype=np.int64)
    targets = np.array([positions[edge[1]] for edge in edges], dtype=np.int64)
    if weight is None:
        weights = np.ones(len(edges), dtype=np.float64)
    else:
        values = pd.Series([edge[2] for edge in edges], dtype=object)
        try:
            weights = values.to_numpy(dtype=np.float64, na_value=np.nan)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"PageRank weight {weight!r} must be numeric") from exc
        validate_nonnegative_finite_weights(weights, context=f"PageRank weight {weight!r}:")
    if not graph_nx.is_directed():
        between = sources != targets
        sources, targets, weights = (
            np.concatenate([sources, targets[between]]),
            np.concatenate([targets, sources[between]]),
            np.concatenate([weights, weights[between]]),
        )

    if weight is not None and len(weights):
        # Scaling each row preserves transition probabilities without overflowing its sum.
        scale = np.zeros(node_count, dtype=np.float64)
        np.maximum.at(scale, sources, weights)
        scale[scale == 0] = 1.0
        weights = weights / scale[sources]
    out_weights = np.bincount(sources, weights=weights, minlength=node_count)
    dangling = out_weights == 0
    used = weights > 0
    sources, targets = sources[used], targets[used]
    shares = weights[used] / out_weights[sources]

    scores = np.full(node_count, 1.0 / node_count)
    for _ in range(max_iter):
        base = (1.0 - alpha + alpha * scores[dangling].sum()) / node_count
        next_scores = base + alpha * np.bincount(targets, weights=scores[sources] * shares, minlength=node_count)
        converged = np.abs(next_scores - scores).sum() <= tol * node_count
        scores = next_scores
        if converged:
            break
    return dict(zip(nodes, scores.tolist()))
