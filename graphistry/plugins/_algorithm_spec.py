"""Shared data structures for opt-in algorithm metadata registries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Tuple, Type


@dataclass(frozen=True)
class ParamSpec:
    name: str
    types: Tuple[Type[object], ...]
    default: object = None
    required: bool = False
    constraint: Optional[str] = None
    description: str = ""
    constraint_source: Optional[str] = None
    required_when_options_supplied: bool = False
    type_error_message: Optional[str] = None
    constraint_error_message: Optional[str] = None
    required_error_message: Optional[str] = None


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
    runtime_name: Optional[str] = None
    custom_adapter: bool = False
    graph_constraints: Tuple[str, ...] = ()
    graph_constraint_messages: Optional[Mapping[str, str]] = None
    weight_error_message: Optional[str] = None
    allow_ignored_weights: bool = False
