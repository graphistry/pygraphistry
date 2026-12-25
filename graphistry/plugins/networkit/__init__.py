"""Public facade for the optional NetworKit adapter."""

from graphistry.plugins.networkit._api import (
    _networkit_graph,
    compute_networkit,
    to_networkit,
)
from graphistry.plugins.networkit._registry import (
    ALGORITHM_WEIGHT_MEANINGS,
    NETWORKIT_REGISTRY,
    compute_algs,
)

__all__ = [
    "ALGORITHM_WEIGHT_MEANINGS",
    "NETWORKIT_REGISTRY",
    "compute_algs",
    "compute_networkit",
    "to_networkit",
    "_networkit_graph",
]
