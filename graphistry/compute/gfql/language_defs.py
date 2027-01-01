"""Shared GFQL language definitions for operators, builtins, and aggregates."""

from __future__ import annotations

import operator
from typing import Any, Callable, Final, Literal, Union, get_args
from typing_extensions import TypeGuard


GFQL_COMPARISON_BINARY_OPS: Final[dict[str, Callable[[Any, Any], Any]]] = {
    "=": operator.eq,
    "!=": operator.ne,
    "<>": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}

GFQL_BOOLEAN_BINARY_OPS: Final[frozenset[str]] = frozenset({"or", "xor", "and"})
GFQL_COMPARISON_BINARY_OP_NAMES: Final[frozenset[str]] = frozenset(GFQL_COMPARISON_BINARY_OPS)
GFQL_EQUALITY_COMPARISON_BINARY_OPS: Final[frozenset[str]] = frozenset({"=", "!=", "<>"})
GFQL_INEQUALITY_EQUALITY_COMPARISON_BINARY_OPS: Final[frozenset[str]] = frozenset({"!=", "<>"})
GFQL_ORDERED_COMPARISON_BINARY_OPS: Final[frozenset[str]] = frozenset({"<", "<=", ">", ">="})
GFQL_STRING_PREDICATE_OPS: Final[frozenset[str]] = frozenset({"contains", "starts_with", "ends_with", "regex"})
GFQL_ARITHMETIC_BINARY_OPS: Final[frozenset[str]] = frozenset({"+", "-", "*", "/", "%", "^"})
GFQL_ALLOWED_BINARY_OPS: Final[frozenset[str]] = (
    GFQL_BOOLEAN_BINARY_OPS
    | GFQL_COMPARISON_BINARY_OP_NAMES
    | GFQL_STRING_PREDICATE_OPS
    | GFQL_ARITHMETIC_BINARY_OPS
    | frozenset({"in"})
)

#: The ONLY unary operators the grammar can build; `UnaryOpName` keeps dispatch exhaustive.
UnaryOpName = Literal["+", "-", "not"]
GFQL_ALLOWED_UNARY_OPS: Final[frozenset[str]] = frozenset(get_args(UnaryOpName))
GFQL_ALLOWED_QUANTIFIERS: Final[frozenset[str]] = frozenset({"any", "all", "none", "single"})

GFQL_SCALAR_FUNCTIONS: Final[frozenset[str]] = frozenset(
    {
        "size",
        "abs",
        "sqrt",
        "floor",
        "ceil",
        "ceiling",
        "round",
        "tolower",
        "toupper",
        "lower",
        "upper",
        "substring",
        "tointeger",
        "tofloat",
        "toboolean",
        "tostring",
        "coalesce",
        "sign",
        "keys",
        "labels",
        "type",
        "properties",
        "range",
        "__node_keys__",
        "__edge_keys__",
        "__node_entity__",
        "__edge_entity__",
        "__node_identity__",
        "__cypher_node_in__",
        "__cypher_node_identity_value__",
        "__cypher_non_entity_null__",
        "__cypher_case_eq__",
    }
)
GFQL_SEQUENCE_FUNCTIONS: Final[frozenset[str]] = frozenset({"head", "tail", "reverse"})
GFQL_PATH_VALUE_FUNCTIONS: Final[frozenset[str]] = frozenset({"nodes", "relationships"})
GFQL_ALLOWED_FUNCTIONS: Final[frozenset[str]] = (
    GFQL_SCALAR_FUNCTIONS
    | GFQL_SEQUENCE_FUNCTIONS
    | GFQL_PATH_VALUE_FUNCTIONS
    | GFQL_ALLOWED_QUANTIFIERS
)

GFQL_GROUPBY_AGG_METHODS: Final[dict[str, str]] = {
    "count": "count",
    "count_distinct": "nunique",
    "sum": "sum",
    "min": "min",
    "max": "max",
    "avg": "mean",
    "mean": "mean",
}

GFQL_PERCENTILES: Final[frozenset[str]] = frozenset({"percentilecont", "percentiledisc"})


def valid_percentile(q: Union[int, float, str, None]) -> TypeGuard[Union[int, float]]:
    return isinstance(q, (int, float)) and not isinstance(q, bool) and 0 <= q <= 1


GFQL_AGGREGATION_FUNCTIONS: Final[frozenset[str]] = frozenset(
    set(GFQL_GROUPBY_AGG_METHODS) | GFQL_PERCENTILES | {"collect", "collect_distinct"}
)
GFQL_ORDER_AGG_ALIAS_FUNCTIONS: Final[frozenset[str]] = frozenset(
    {"count", "sum", "min", "max", "avg", "mean", "collect"} | GFQL_PERCENTILES
)

GFQL_COMPARISON_GRAMMAR_ALTS: Final[str] = " | ".join(
    f'"{op}"' for op in sorted(GFQL_COMPARISON_BINARY_OP_NAMES, key=lambda value: (-len(value), value))
)
