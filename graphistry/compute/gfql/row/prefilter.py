"""Typed row-pipeline alias prefilter hints."""
from __future__ import annotations

from typing import Dict, List, Literal, Mapping, Sequence, TypedDict
from typing_extensions import TypeGuard


class AliasPrefilterSpec(TypedDict, total=False):
    kind: Literal["expr", "search_any"]
    text: str
    term: str
    case_sensitive: bool
    regex: bool
    columns: List[str]


AliasPrefilters = Mapping[str, Sequence[AliasPrefilterSpec]]
MutableAliasPrefilters = Dict[str, List[AliasPrefilterSpec]]


class EdgeJoinPredicateSpec(TypedDict, total=False):
    kind: Literal["expr", "equi"]
    text: str
    left_alias: str
    right_alias: str
    left_column: str
    right_column: str


EdgeJoinPredicates = Mapping[str, Sequence[EdgeJoinPredicateSpec]]
MutableEdgeJoinPredicates = Dict[str, List[EdgeJoinPredicateSpec]]


class PreCollectPredicateSpec(TypedDict, total=False):
    kind: Literal["expr"]
    text: str
    left_column: str
    right_column: str


PreCollectPredicates = Sequence[PreCollectPredicateSpec]


def _is_string_list(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _is_alias_prefilter_spec(value: object) -> bool:
    if not isinstance(value, dict):
        return False
    kind = value.get("kind")
    if kind == "expr":
        return isinstance(value.get("text"), str)
    if kind == "search_any":
        columns = value.get("columns")
        return isinstance(value.get("term"), str) and (columns is None or _is_string_list(columns))
    return False


def is_alias_prefilters(value: object) -> TypeGuard[MutableAliasPrefilters]:
    if not isinstance(value, dict):
        return False
    for alias, specs in value.items():
        if not isinstance(alias, str) or not isinstance(specs, list):
            return False
        if not all(_is_alias_prefilter_spec(spec) for spec in specs):
            return False
    return True


def _is_edge_join_predicate_spec(value: object) -> TypeGuard[EdgeJoinPredicateSpec]:
    if not isinstance(value, dict):
        return False
    if value.get("kind") == "expr":
        return isinstance(value.get("text"), str)
    return (
        value.get("kind") == "equi"
        and isinstance(value.get("text"), str)
        and isinstance(value.get("left_alias"), str)
        and isinstance(value.get("right_alias"), str)
        and isinstance(value.get("left_column"), str)
        and isinstance(value.get("right_column"), str)
    )


def is_edge_join_predicates(value: object) -> TypeGuard[MutableEdgeJoinPredicates]:
    if not isinstance(value, dict):
        return False
    for alias_pair, specs in value.items():
        if not isinstance(alias_pair, str) or not isinstance(specs, list):
            return False
        if not all(_is_edge_join_predicate_spec(spec) for spec in specs):
            return False
    return True


def _is_pre_collect_predicate_spec(value: object) -> TypeGuard[PreCollectPredicateSpec]:
    if not isinstance(value, dict) or value.get("kind") != "expr":
        return False
    return (
        isinstance(value.get("text"), str)
        and isinstance(value.get("left_column"), str)
        and isinstance(value.get("right_column"), str)
    )


def is_pre_collect_predicates(value: object) -> TypeGuard[PreCollectPredicates]:
    return isinstance(value, (list, tuple)) and all(
        _is_pre_collect_predicate_spec(spec) for spec in value
    )
