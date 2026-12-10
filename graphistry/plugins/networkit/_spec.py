"""Opt-in algorithm and parameter metadata for the NetworKit adapter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Optional, Tuple, Type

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
        {"weights": _param("weights", (object,), None, description="Edge weights supplied through the shared weight input."),
         "k": _param("k", _int, None, "positive-int", "Sample count; None computes exact scores."),
         "nSamples": _param("nSamples", _int, None, "positive-int", "Alias for k."),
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
         "epsilon": _param("epsilon", _number, 0.1, "non-negative-finite"),
         "normalized": _param("normalized", _bool, False)},
    ),
    "approx_group_betweenness": AlgorithmSpec(
        "approx_group_betweenness", "community", "node", ("approx_group_betweenness",), ("int64",), None, "undirected",
        {"groupSize": _param("groupSize", _int, 1, "le-n-minus-1"),
         "epsilon": _param("epsilon", _number, 0.1, "positive-finite")},
    ),
    "group_degree": AlgorithmSpec(
        "group_degree", "community", "node", ("group_degree",), ("int64",), None, "undirected",
        {"k": _param("k", _int, 1, "le-n"),
         "countGroupNodes": _param("countGroupNodes", _bool, True)},
    ),
    "group_harmonic_closeness": AlgorithmSpec(
        "group_harmonic_closeness", "community", "node", ("group_harmonic_closeness",), ("int64",), None, "undirected",
        {"k": _param("k", _int, 1, "le-n-minus-1")},
    ),
    "group_closeness": AlgorithmSpec(
        "group_closeness", "community", "node", ("group_closeness",), ("int64",), None, "undirected",
        {"k": _param("k", _int, 1, "le-n"), "H": _param("H", _int, 0, "non-negative-int")},
    ),
    "group_closeness_local_swaps": AlgorithmSpec(
        "group_closeness_local_swaps", "community", "node", ("group_closeness_local_swaps",), ("int64",), None, "undirected",
        {"group": _param("group", _group, None, "non-empty-group", required=True),
         "maxSwaps": _param("maxSwaps", _int, 0, "non-negative-int")},
    ),
    "top_closeness": AlgorithmSpec(
        "top_closeness", "community", "node", ("top_closeness",), ("int64",), None, "either",
        {"k": _param("k", _int, 1, "le-n"),
         "first_heu": _param("first_heu", _bool, True), "sec_heu": _param("sec_heu", _bool, True)},
    ),
    "top_harmonic_closeness": AlgorithmSpec(
        "top_harmonic_closeness", "community", "node", ("top_harmonic_closeness",), ("int64",), None, "either",
        {"k": _param("k", _int, 1, "le-n"),
         "useNBbound": _param("useNBbound", _bool, False)},
    ),
    "spectral_partitioner": AlgorithmSpec(
        "spectral_partitioner", "community", "node", ("spectral_partitioner",), ("int64",), None, "undirected",
        {"count": _param("count", _int, 2, "count-plus-one-lt-n"), "balances": _param("balances", _bool, True)},
    ),
}


ConstraintPredicate = Callable[[object], bool]
ContextConstraintPredicate = Callable[[object, int], bool]
CONSTRAINTS: Mapping[str, Tuple[Callable[..., bool], str]] = {
    "positive-int": (lambda value: value > 0, "positive integer"),
    "positive-int-or-none": (lambda value: value is None or value > 0, "positive integer or None"),
    "non-negative-int": (lambda value: value >= 0, "non-negative integer"),
    "positive-finite": (lambda value: np.isfinite(value) and value > 0, "positive finite number"),
    "range-[0,1)": (lambda value: np.isfinite(value) and 0 <= value < 1, "finite value in [0, 1)"),
    "non-negative-finite": (lambda value: np.isfinite(value) and value >= 0, "finite value greater than or equal to 0"),
    "non-empty-group": (lambda value: len(value) > 0, "non-empty sequence of public node IDs"),
    "le-n-minus-1": (lambda value, n: 1 <= value <= n - 1, "in [1, n - 1]"),
    "le-n": (lambda value, n: 1 <= value <= n, "in [1, n]"),
    "count-plus-one-lt-n": (
        lambda value, n: value > 0 and value + 1 < n,
        "a positive integer with count + 1 less than node count",
    ),
}


CONTEXT_CONSTRAINTS = frozenset({"le-n-minus-1", "le-n", "count-plus-one-lt-n"})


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
        if constraint is None or constraint in CONTEXT_CONSTRAINTS or value is None:
            continue
        predicate, message = CONSTRAINTS[constraint]
        if not predicate(value):
            raise ValueError(f"NetworKit {algorithm} {name} must be a {message}.")


def validate_spec_context(
    algorithm: str,
    params: Optional[Mapping[str, object]],
    node_count: int,
    *,
    top_level_k: Optional[int] = None,
) -> None:
    """Validate constraints that need the converted graph's node count."""
    spec = NETWORKIT_ALGORITHM_SPECS.get(algorithm)
    if spec is None:
        return
    values = dict(params or {})
    if algorithm == "betweenness" and top_level_k is not None:
        values.setdefault("k", top_level_k)
    if algorithm == "betweenness" and "k" not in values and "nSamples" in values:
        values["k"] = values["nSamples"]
    for name, definition in spec.params.items():
        if definition.constraint not in CONTEXT_CONSTRAINTS:
            continue
        value = values.get(name, definition.default)
        if value is None:
            continue
        predicate, message = CONSTRAINTS[definition.constraint]
        if not predicate(value, node_count):
            raise ValueError(
                f"NetworKit {algorithm} {name} must be {message} for a graph with {node_count} nodes."
            )
