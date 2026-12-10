"""Opt-in algorithm and parameter metadata for the NetworKit adapter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Tuple, Type

import numpy as np


@dataclass(frozen=True)
class ParamSpec:
    name: str
    types: Tuple[Type[object], ...]
    default: object = None
    required: bool = False
    constraint: Optional[str] = None
    description: str = ""


@dataclass(frozen=True)
class AlgorithmSpec:
    name: str
    handler_family: str
    row_kind: str
    output_columns: Tuple[str, ...]
    output_types: Tuple[str, ...]
    weight_meaning: Optional[str]
    directedness: str
    params: Mapping[str, ParamSpec]


def _param(
    name: str,
    types: Tuple[Type[object], ...],
    default: object,
    constraint: Optional[str] = None,
    description: str = "",
    required: bool = False,
) -> ParamSpec:
    return ParamSpec(name, types, default, required, constraint, description)


_int = (int,)
_number = (int, float)
_bool = (bool,)
_group = (list, tuple, np.ndarray)


NETWORKIT_ALGORITHM_SPECS: Mapping[str, AlgorithmSpec] = {
    "betweenness": AlgorithmSpec(
        "betweenness", "centrality", "node", ("betweenness",), ("float64",), "distance", "directed-default",
        {"k": _param("k", _int, None, "positive-int-or-none", "Sample count; None computes exact scores."),
         "nSamples": _param("nSamples", _int, None, "positive-int-or-none", "Alias for k."),
         "normalized": _param("normalized", _bool, False, description="Normalize scores.")},
    ),
    "estimate_betweenness": AlgorithmSpec(
        "estimate_betweenness", "centrality", "node", ("estimate_betweenness",), ("float64",), None, "directed-default",
        {"nSamples": _param("nSamples", _int, 100, "positive-int", "Number of sampled sources."),
         "normalized": _param("normalized", _bool, False),
         "parallel": _param("parallel", _bool, False)},
    ),
    "approx_closeness": AlgorithmSpec(
        "approx_closeness", "centrality", "node", ("approx_closeness",), ("float64",), None, "undirected",
        {"nSamples": _param("nSamples", _int, 64, "positive-int"),
         "epsilon": _param("epsilon", _number, 0.1, "range-[0,1)"),
         "normalized": _param("normalized", _bool, False)},
    ),
    "approx_group_betweenness": AlgorithmSpec(
        "approx_group_betweenness", "community", "node", ("approx_group_betweenness",), ("int64",), None, "undirected",
        {"groupSize": _param("groupSize", _int, 1, "positive-int"),
         "epsilon": _param("epsilon", _number, 0.1, "positive-finite")},
    ),
    "group_degree": AlgorithmSpec(
        "group_degree", "community", "node", ("group_degree",), ("int64",), None, "undirected",
        {"k": _param("k", _int, 1, "positive-int"),
         "countGroupNodes": _param("countGroupNodes", _bool, True)},
    ),
    "group_harmonic_closeness": AlgorithmSpec(
        "group_harmonic_closeness", "community", "node", ("group_harmonic_closeness",), ("int64",), None, "undirected",
        {"k": _param("k", _int, 1, "positive-int")},
    ),
    "group_closeness": AlgorithmSpec(
        "group_closeness", "community", "node", ("group_closeness",), ("int64",), None, "undirected",
        {"k": _param("k", _int, 1, "positive-int"), "H": _param("H", _int, 0, "non-negative-int")},
    ),
    "group_closeness_local_swaps": AlgorithmSpec(
        "group_closeness_local_swaps", "community", "node", ("group_closeness_local_swaps",), ("int64",), None, "undirected",
        {"group": _param("group", _group, None, "non-empty-group", required=True),
         "maxSwaps": _param("maxSwaps", _int, 0, "non-negative-int")},
    ),
    "top_closeness": AlgorithmSpec(
        "top_closeness", "community", "node", ("top_closeness",), ("int64",), None, "either",
        {"k": _param("k", _int, 1, "positive-int"),
         "first_heu": _param("first_heu", _bool, True), "sec_heu": _param("sec_heu", _bool, True)},
    ),
    "top_harmonic_closeness": AlgorithmSpec(
        "top_harmonic_closeness", "community", "node", ("top_harmonic_closeness",), ("int64",), None, "either",
        {"k": _param("k", _int, 1, "positive-int"),
         "useNBbound": _param("useNBbound", _bool, False)},
    ),
    "spectral_partitioner": AlgorithmSpec(
        "spectral_partitioner", "community", "node", ("spectral_partitioner",), ("int64",), None, "undirected",
        {"count": _param("count", _int, 2, "positive-int"), "balances": _param("balances", _bool, True)},
    ),
}


def validate_spec_params(algorithm: str, params: Optional[Mapping[str, object]]) -> None:
    """Validate plain parameter metadata for the migrated algorithm slice."""
    spec = NETWORKIT_ALGORITHM_SPECS.get(algorithm)
    if spec is None:
        return
    values = params or {}
    unknown = set(values) - set(spec.params)
    if unknown:
        raise ValueError(f"unsupported NetworKit parameters for {algorithm}: {sorted(unknown)}")
    for name, definition in spec.params.items():
        value = values.get(name, definition.default)
        if name not in values and definition.required:
            raise ValueError(f"NetworKit {algorithm} requires params.{name}.")
        if value is None and not definition.required:
            continue
        if not isinstance(value, definition.types) or (
            bool not in definition.types and isinstance(value, bool)
        ):
            raise ValueError(f"NetworKit {algorithm} {name} has an invalid type.")
        constraint = definition.constraint
        if constraint == "positive-int" and value <= 0:
            raise ValueError(f"NetworKit {algorithm} {name} must be a positive integer.")
        if constraint == "positive-int-or-none" and value is not None and value <= 0:
            raise ValueError(f"NetworKit {algorithm} {name} must be positive or None.")
        if constraint == "non-negative-int" and value < 0:
            raise ValueError(f"NetworKit {algorithm} {name} must be non-negative.")
        if constraint == "positive-finite" and (value <= 0 or value != value or value in (float("inf"), float("-inf"))):
            raise ValueError(f"NetworKit {algorithm} {name} must be positive and finite.")
        if constraint == "range-[0,1)" and (value < 0 or value >= 1):
            raise ValueError(f"NetworKit {algorithm} {name} must be in [0, 1).")
        if constraint == "non-empty-group" and len(value) == 0:
            raise ValueError(f"NetworKit {algorithm} {name} must be non-empty.")
