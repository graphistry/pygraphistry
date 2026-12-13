"""Typed option parsing shared by the NetworKit adapter and validator."""

from __future__ import annotations

from typing import TYPE_CHECKING, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from graphistry.compute.typing import ArrowConvertibleSeries
from graphistry.plugins._cpu_graph_substrate import DenseGraphInput
from graphistry.plugins.networkit._conversion import resolve_networkit_node_ids

if TYPE_CHECKING:
    from graphistry.compute.typing import SeriesT
    GraphSeries = Union[SeriesT, ArrowConvertibleSeries]

OptionValue = Union[str, int, float, bool, Sequence[object], np.ndarray, pd.Series, ArrowConvertibleSeries]


def _option_bool(options: Mapping[str, OptionValue], name: str, default: bool) -> bool:
    value = options.get(name, default)
    if not isinstance(value, bool):
        raise ValueError(f"NetworKit {name} must be a bool; pass True or False.")
    return value


def _option_int(options: Mapping[str, OptionValue], name: str, default: int) -> int:
    value = options.get(name, default)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"NetworKit {name} must be an integer.")
    return value


def _option_float(options: Mapping[str, OptionValue], name: str, default: float) -> float:
    value = options.get(name, default)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"NetworKit {name} must be a non-bool number.")
    return float(value)


def _option_group_node_ids(
    options: Mapping[str, OptionValue], data: DenseGraphInput, *, context: str
) -> list[int]:
    value = options.get("group")
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) == 0:
        raise ValueError(f"NetworKit {context} requires a non-empty params.group of public node IDs.")
    return resolve_networkit_node_ids(data, value, context=context)


def _option_seed_node_ids(
    options: Mapping[str, OptionValue], data: DenseGraphInput, *, context: str
) -> list[int]:
    value = options.get("seed")
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        seeds: list[object] = [value]
    elif isinstance(value, str):
        seeds = [value]
    elif isinstance(value, (list, tuple, np.ndarray)):
        seeds = list(value)
    else:
        raise ValueError(f"NetworKit {context} requires params.seed as a public node ID or non-empty sequence of public node IDs.")
    if not seeds:
        raise ValueError(f"NetworKit {context} requires at least one public seed node ID.")
    return resolve_networkit_node_ids(data, seeds, context=context)


def _option_optional_int(options: Mapping[str, OptionValue], name: str) -> Optional[int]:
    value = options.get(name)
    if value is not None and (not isinstance(value, int) or isinstance(value, bool)):
        raise ValueError(f"NetworKit {name} must be an integer or None.")
    return value
