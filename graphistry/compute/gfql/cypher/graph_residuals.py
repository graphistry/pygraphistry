"""Deferred GRAPH-constructor residual metadata and the provisional nodeQuantile shape.

Focused sibling of ``lowering.py``: the compiled residual records plus the AST-shape
check for the graph-local ``nodeQuantile(property, q)`` extension. Imports only the
expression AST types and exceptions so ``lowering`` can import it without a cycle.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Tuple

from typing_extensions import Literal

from graphistry.compute.ast import ASTCall
from graphistry.compute.exceptions import ErrorCode, GFQLValidationError
from graphistry.compute.gfql.expr_parser import (
    BinaryOp,
    ExprNode,
    FunctionCall,
    Identifier,
    Literal as ExprLiteral,
    PropertyAccessExpr,
    walk_expr_nodes,
)


@dataclass(frozen=True)
class CompiledNodeQuantile:
    """Deferred node-local quantile threshold for a GRAPH constructor residual.

    Provisional graph-local extension. Supported shape inside a GRAPH { MATCH }
    constructor: ``<alias>.<property> >= nodeQuantile(<alias>.<property>, <q>)``
    where ``q`` is a numeric literal or a Cypher parameter resolving to a number
    in [0, 1]. The threshold is computed once at execution time from the resolved
    target graph's native node series, before the chain runs.
    """
    alias: str
    property: str
    quantile: float


@dataclass(frozen=True)
class CompiledGraphResidualFilter:
    """GRAPH WHERE expression left after normal chain-filter lowering.

    Example: ``GRAPH { MATCH (n) WHERE n.score > 1 OR n.score IS NULL }``.
    The OR cannot fit the Chain's simple node-filter map, but it still reads
    only node alias ``n``, so execution can mask the node table and stay in
    graph state without materializing joined match rows.
    """
    alias: str
    kind: Literal["node", "edge"]
    expr: str
    pre_filters: Tuple[ASTCall, ...] = ()
    deferred_node_quantile: Optional[CompiledNodeQuantile] = None


def _unsupported_shape(message: str, *, value: str, line: int, column: int) -> GFQLValidationError:
    return GFQLValidationError(
        ErrorCode.E108,
        message,
        field="graph_constructor",
        value=value,
        suggestion="Use a subset currently supported by the local Cypher compiler.",
        line=line,
        column=column,
        language="cypher",
    )


def node_quantile_residual(
    node: ExprNode,
    *,
    alias: str,
    expr_text: str,
    line: int,
    column: int,
) -> Optional[CompiledNodeQuantile]:
    """Validate a parsed row expression for the provisional nodeQuantile shape.

    Returns ``None`` when the expression does not mention ``nodeQuantile`` so
    ordinary predicates keep their lowering. Any other ``nodeQuantile`` use fails
    closed with an explicit unsupported error.
    """
    mentions_quantile = False

    def _enter(n: ExprNode) -> None:
        nonlocal mentions_quantile
        if isinstance(n, FunctionCall) and n.name == "nodequantile":
            mentions_quantile = True

    walk_expr_nodes(node, enter=_enter)
    if not mentions_quantile:
        return None

    def _unsupported(msg: str) -> GFQLValidationError:
        return _unsupported_shape(msg, value=expr_text, line=line, column=column)

    if not (isinstance(node, BinaryOp) and node.op == ">="):
        raise _unsupported(
            "nodeQuantile(...) is only supported as the threshold in a single '>=' node-property filter"
        )
    left = node.left
    right = node.right
    if not (isinstance(left, PropertyAccessExpr) and isinstance(left.value, Identifier)):
        raise _unsupported(
            "nodeQuantile(...) thresholds must compare a node property such as n.<property>"
        )
    if not (
        isinstance(right, FunctionCall)
        and right.name == "nodequantile"
        and len(right.args) == 2
        and not right.distinct
    ):
        raise _unsupported(
            "nodeQuantile(...) is only supported as the right side of the comparison"
        )
    prop_arg, quantile_arg = right.args
    if not (
        isinstance(prop_arg, PropertyAccessExpr)
        and isinstance(prop_arg.value, Identifier)
        and prop_arg.value.name == left.value.name
        and prop_arg.property == left.property
    ):
        raise _unsupported(
            "nodeQuantile(...) must reference the same node alias and property as the comparison"
        )
    if left.value.name != alias:
        raise _unsupported(
            "nodeQuantile(...) comparisons must reference the residual node alias"
        )
    if not isinstance(quantile_arg, ExprLiteral):
        raise _unsupported(
            "nodeQuantile(...) quantile must be a numeric literal or a Cypher parameter"
        )
    q_value = quantile_arg.value
    if isinstance(q_value, bool) or not isinstance(q_value, (int, float)):
        raise _unsupported(
            "nodeQuantile(...) quantile must be a number between 0 and 1"
        )
    if isinstance(q_value, float) and not math.isfinite(q_value):
        raise _unsupported(
            "nodeQuantile(...) quantile must be a finite number between 0 and 1"
        )
    if not (0 <= q_value <= 1):
        raise _unsupported(
            "nodeQuantile(...) quantile must be a number between 0 and 1"
        )
    return CompiledNodeQuantile(alias=alias, property=left.property, quantile=float(q_value))


def node_quantile_residual_for_target(
    node: ExprNode,
    *,
    alias: str,
    expr_text: str,
    line: int,
    column: int,
    target_kind: Literal["node", "edge"],
    has_pre_filters: bool,
) -> Optional[CompiledNodeQuantile]:
    spec = node_quantile_residual(
        node, alias=alias, expr_text=expr_text, line=line, column=column
    )
    if spec is None:
        return None
    if target_kind != "node":
        raise _unsupported_shape(
            "nodeQuantile(...) is only supported on node residuals, not edge residuals",
            value=expr_text, line=line, column=column,
        )
    if has_pre_filters:
        raise _unsupported_shape(
            "nodeQuantile(...) cannot be combined with GRAPH residual pre-filters",
            value=expr_text, line=line, column=column,
        )
    return spec
