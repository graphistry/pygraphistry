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
    validation_phase: Optional[str] = None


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
    graph_constraint_phases: Optional[Mapping[str, str]] = None
    allowed_params: Optional[Tuple[str, ...]] = None
    unsupported_params_error_message: Optional[str] = None
    unsupported_params_phase: Optional[str] = None
    unsupported_params_before_validation: bool = False
    weight_error_message: Optional[str] = None
    allow_ignored_weights: bool = False
    default_directed: Optional[bool] = None
    unweighted_input: Optional[bool] = None
    native: Optional[Tuple[str, ...]] = None
    native_params: Tuple[Tuple[str, str], ...] = ()
    native_result: Tuple[str, ...] = ()
