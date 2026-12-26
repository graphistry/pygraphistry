from __future__ import annotations

from typing import AbstractSet, Mapping, Optional, Tuple

from graphistry.compute.ast import ASTObject
from graphistry.compute.exceptions import ErrorCode, GFQLValidationError
from graphistry.compute.gfql.cypher.expression_text import render_expr_node as _render_expr_node
from graphistry.compute.gfql.expr_parser import (
    BinaryOp,
    CaseWhen,
    ExprNode,
    FunctionCall,
    Identifier,
    IsNullOp,
    ListComprehension,
    ListLiteral,
    Literal as ExprLiteral,
    MapLiteral,
    PropertyAccessExpr,
    QuantifierExpr,
    SliceExpr,
    SubscriptExpr,
    UnaryOp,
    _rebuild_expr_node,
    iter_expr_children,
    walk_expr_nodes,
)
from graphistry.compute.gfql.language_defs import GFQL_AGGREGATION_FUNCTIONS

_CYPHER_INT64_MIN = -(2**63)
_CYPHER_INT64_MAX = (2**63) - 1
_CYPHER_AGGREGATES = frozenset({"count", "sum", "min", "max", "avg", "collect"})
_CYPHER_UNSUPPORTED_AGGREGATES = frozenset({"stdev", "stdevp", "percentilecont", "percentiledisc"})
_CYPHER_CONVERSION_FUNCTIONS = frozenset({"tointeger", "tofloat", "toboolean", "tostring"})

def _is_obviously_non_boolean_expr(node: ExprNode) -> bool:
    if isinstance(node, ExprLiteral):
        return node.value is not None and not isinstance(node.value, bool)
    return isinstance(node, (ListLiteral, ListComprehension, MapLiteral))


def _validate_cypher_boolean_literal_constraints(
    node: ExprNode,
    *,
    field: str,
    value: str,
    line: int,
    column: int,
) -> None:
    def _raise_invalid(op_name: str) -> None:
        raise GFQLValidationError(
            ErrorCode.E108,
            f"Cypher {op_name} requires boolean or null operands in the local compiler subset",
            field=field,
            value=value,
            suggestion="Use boolean/null operands for NOT/AND/OR/XOR, or rewrite the expression before compiling.",
            line=line,
            column=column,
            language="cypher",
        )

    if isinstance(node, UnaryOp):
        if node.op == "not" and _is_obviously_non_boolean_expr(node.operand):
            _raise_invalid("NOT")
        _validate_cypher_boolean_literal_constraints(
            node.operand,
            field=field,
            value=value,
            line=line,
            column=column,
        )
        return
    if isinstance(node, BinaryOp):
        if node.op in {"and", "or", "xor"}:
            if _is_obviously_non_boolean_expr(node.left) or _is_obviously_non_boolean_expr(node.right):
                _raise_invalid(node.op.upper())
        _validate_cypher_boolean_literal_constraints(
            node.left,
            field=field,
            value=value,
            line=line,
            column=column,
        )
        _validate_cypher_boolean_literal_constraints(
            node.right,
            field=field,
            value=value,
            line=line,
            column=column,
        )
        return
    if isinstance(node, IsNullOp):
        _validate_cypher_boolean_literal_constraints(
            node.value,
            field=field,
            value=value,
            line=line,
            column=column,
        )
        return
    if isinstance(node, FunctionCall):
        for arg in node.args:
            _validate_cypher_boolean_literal_constraints(
                arg,
                field=field,
                value=value,
                line=line,
                column=column,
            )
        return
    if isinstance(node, CaseWhen):
        _validate_cypher_boolean_literal_constraints(
            node.condition,
            field=field,
            value=value,
            line=line,
            column=column,
        )
        _validate_cypher_boolean_literal_constraints(
            node.when_true,
            field=field,
            value=value,
            line=line,
            column=column,
        )
        _validate_cypher_boolean_literal_constraints(
            node.when_false,
            field=field,
            value=value,
            line=line,
            column=column,
        )
        return
    if isinstance(node, QuantifierExpr):
        _validate_cypher_boolean_literal_constraints(
            node.source,
            field=field,
            value=value,
            line=line,
            column=column,
        )
        _validate_cypher_boolean_literal_constraints(
            node.predicate,
            field=field,
            value=value,
            line=line,
            column=column,
        )
        return
    if isinstance(node, ListComprehension):
        _validate_cypher_boolean_literal_constraints(
            node.source,
            field=field,
            value=value,
            line=line,
            column=column,
        )
        if node.predicate is not None:
            _validate_cypher_boolean_literal_constraints(
                node.predicate,
                field=field,
                value=value,
                line=line,
                column=column,
            )
        if node.projection is not None:
            _validate_cypher_boolean_literal_constraints(
                node.projection,
                field=field,
                value=value,
                line=line,
                column=column,
            )
        return
    if isinstance(node, ListLiteral):
        for item in node.items:
            _validate_cypher_boolean_literal_constraints(
                item,
                field=field,
                value=value,
                line=line,
                column=column,
            )
        return
    if isinstance(node, MapLiteral):
        for _, item in node.items:
            _validate_cypher_boolean_literal_constraints(
                item,
                field=field,
                value=value,
                line=line,
                column=column,
            )
        return
    if isinstance(node, SubscriptExpr):
        _validate_cypher_boolean_literal_constraints(
            node.value,
            field=field,
            value=value,
            line=line,
            column=column,
        )
        _validate_cypher_boolean_literal_constraints(
            node.key,
            field=field,
            value=value,
            line=line,
            column=column,
        )
        return
    if isinstance(node, SliceExpr):
        _validate_cypher_boolean_literal_constraints(
            node.value,
            field=field,
            value=value,
            line=line,
            column=column,
        )
        if node.start is not None:
            _validate_cypher_boolean_literal_constraints(
                node.start,
                field=field,
                value=value,
                line=line,
                column=column,
            )
        if node.stop is not None:
            _validate_cypher_boolean_literal_constraints(
                node.stop,
                field=field,
                value=value,
                line=line,
                column=column,
            )
        return
    if isinstance(node, PropertyAccessExpr):
        _validate_cypher_boolean_literal_constraints(
            node.value,
            field=field,
            value=value,
            line=line,
            column=column,
        )


def _conversion_operand_statically_invalid(
    function_name: str,
    operand: ExprNode,
    *,
    alias_targets: Optional[Mapping[str, ASTObject]],
    ignored_aliases: AbstractSet[str] = frozenset(),
    invalid_aliases: AbstractSet[Tuple[str, str]] = frozenset(),
) -> bool:
    name = function_name.lower()
    if isinstance(operand, (ListLiteral, MapLiteral)):
        return True
    if isinstance(operand, ExprLiteral):
        return isinstance(operand.value, (list, dict)) or (name == "tofloat" and isinstance(operand.value, bool))
    if isinstance(operand, Identifier):
        if (operand.name, name) in invalid_aliases:
            return True
        return alias_targets is not None and operand.name in alias_targets and operand.name not in ignored_aliases
    if isinstance(operand, FunctionCall):
        return operand.name in {"__node_entity__", "__edge_entity__"}
    return False


def _contains_aggregate_call(node: ExprNode) -> bool:
    found = False
    def _enter(current: ExprNode) -> None:
        nonlocal found
        if isinstance(current, FunctionCall) and current.name in GFQL_AGGREGATION_FUNCTIONS:
            found = True

    walk_expr_nodes(node, enter=_enter)
    return found

def _validate_cypher_expr_constraints(
    node: ExprNode,
    *,
    alias_targets: Optional[Mapping[str, ASTObject]],
    field: str,
    value: str,
    line: int,
    column: int,
) -> None:
    def _raise(message: str) -> None:
        raise GFQLValidationError(
            ErrorCode.E108,
            message,
            field=field,
            value=value,
            suggestion="Use the supported local Cypher subset or rewrite the expression before compiling.",
            line=line,
            column=column,
            language="cypher",
        )

    def _enter(current: ExprNode) -> None:
        if isinstance(current, FunctionCall) and current.name.lower() in _CYPHER_UNSUPPORTED_AGGREGATES:
            _raise(
                "Cypher aggregate function is not supported by the local compiler "
                f"(supported: {', '.join(sorted(_CYPHER_AGGREGATES))})"
            )
        if isinstance(current, ExprLiteral) and isinstance(current.value, int) and not isinstance(current.value, bool):
            if current.value < _CYPHER_INT64_MIN or current.value > _CYPHER_INT64_MAX:
                _raise("Cypher integer literal is out of the supported 64-bit range")
        if isinstance(current, BinaryOp) and current.op.lower() == "in":
            if (
                isinstance(current.right, ExprLiteral)
                and current.right.value is not None
            ) or isinstance(current.right, MapLiteral):
                _raise("Cypher IN requires a list-valued right-hand side in the local compiler")
        if isinstance(current, SubscriptExpr) and isinstance(current.key, ExprLiteral):
            key_value = current.key.value
            if isinstance(key_value, bool) or isinstance(key_value, float):
                _raise("Cypher list indexing requires integer keys in the local compiler")
        if isinstance(current, MapLiteral) and _contains_aggregate_call(current):
            _raise("Cypher aggregate expressions inside map literals are not supported in the local compiler yet")
        if isinstance(current, ListComprehension):
            if current.predicate is not None and _contains_aggregate_call(current.predicate):
                _raise("Cypher list comprehensions cannot contain aggregate functions in the local compiler")
            if current.projection is not None and _contains_aggregate_call(current.projection):
                _raise("Cypher list comprehensions cannot contain aggregate functions in the local compiler")
    walk_expr_nodes(node, enter=_enter)

    def _validate_conversion_scope(current: ExprNode, bound_aliases: AbstractSet[str], invalid_aliases: AbstractSet[Tuple[str, str]]) -> None:
        if (
            isinstance(current, FunctionCall)
            and current.name.lower() in _CYPHER_CONVERSION_FUNCTIONS
            and len(current.args) == 1
            and _conversion_operand_statically_invalid(
                current.name,
                current.args[0],
                alias_targets=alias_targets,
                ignored_aliases=bound_aliases,
                invalid_aliases=invalid_aliases,
            )
        ):
            _raise(f"Cypher {current.name}() cannot consume the statically invalid operand type")
        if isinstance(current, (ListComprehension, QuantifierExpr)):
            _validate_conversion_scope(current.source, bound_aliases, invalid_aliases)
            nested_aliases = bound_aliases | {current.var}
            nested_invalid_aliases = {(alias, function) for alias, function in invalid_aliases if alias != current.var}
            if isinstance(current, ListComprehension) and isinstance(current.source, ListLiteral):
                nested_invalid_aliases |= {
                    (current.var, function_name)
                    for function_name in _CYPHER_CONVERSION_FUNCTIONS
                    if any(
                        _conversion_operand_statically_invalid(
                            function_name, item, alias_targets=alias_targets, ignored_aliases=bound_aliases
                        )
                        for item in current.source.items
                    )
                }
            children: Tuple[ExprNode, ...]
            if isinstance(current, QuantifierExpr):
                children = (current.predicate,)
            else:
                children = tuple(
                    child
                    for child in (current.predicate, current.projection)
                    if child is not None
                )
            for child in children:
                _validate_conversion_scope(child, nested_aliases, nested_invalid_aliases)
        else:
            for child in iter_expr_children(current):
                _validate_conversion_scope(child, bound_aliases, invalid_aliases)

    _validate_conversion_scope(node, frozenset(), frozenset())


def _rewrite_expr_identifiers(node: ExprNode, replacements: Mapping[str, str]) -> ExprNode:
    if isinstance(node, Identifier):
        return Identifier(replacements.get(node.name, node.name), quoted=node.quoted)
    if isinstance(node, CaseWhen):
        return CaseWhen(
            _rewrite_expr_identifiers(node.condition, replacements),
            _rewrite_expr_identifiers(node.when_true, replacements),
            _rewrite_expr_identifiers(node.when_false, replacements),
        )
    if isinstance(node, QuantifierExpr):
        shadowed = {
            name: replacement
            for name, replacement in replacements.items()
            if name != node.var and not name.startswith(f"{node.var}.")
        }
        return QuantifierExpr(
            node.fn,
            node.var,
            _rewrite_expr_identifiers(node.source, shadowed),
            _rewrite_expr_identifiers(node.predicate, shadowed),
        )
    if isinstance(node, ListComprehension):
        shadowed = {
            name: replacement
            for name, replacement in replacements.items()
            if name != node.var and not name.startswith(f"{node.var}.")
        }
        return ListComprehension(
            node.var,
            _rewrite_expr_identifiers(node.source, shadowed),
            predicate=None if node.predicate is None else _rewrite_expr_identifiers(node.predicate, shadowed),
            projection=None if node.projection is None else _rewrite_expr_identifiers(node.projection, shadowed),
        )
    return _rebuild_expr_node(
        node,
        rewrite=lambda child: _rewrite_expr_identifiers(child, replacements),
        error_context="identifier rewrite",
    )


def _expr_is_cypher_integer_like(node: ExprNode, *, integer_identifiers: AbstractSet[str]) -> bool:
    if isinstance(node, Identifier):
        return node.name in integer_identifiers
    if isinstance(node, ExprLiteral):
        return isinstance(node.value, int) and not isinstance(node.value, bool)
    if isinstance(node, UnaryOp):
        return node.op in {"+", "-"} and _expr_is_cypher_integer_like(node.operand, integer_identifiers=integer_identifiers)
    if isinstance(node, BinaryOp):
        return node.op in {"+", "-", "*", "%", "/"} and _expr_is_cypher_integer_like(
            node.left,
            integer_identifiers=integer_identifiers,
        ) and _expr_is_cypher_integer_like(
            node.right,
            integer_identifiers=integer_identifiers,
        )
    if isinstance(node, FunctionCall):
        return node.name.lower() == "tointeger" and len(node.args) == 1
    return False


def _rewrite_cypher_integer_division_ast(
    node: ExprNode,
    *,
    integer_identifiers: AbstractSet[str],
) -> ExprNode:
    if isinstance(node, BinaryOp):
        left = _rewrite_cypher_integer_division_ast(node.left, integer_identifiers=integer_identifiers)
        right = _rewrite_cypher_integer_division_ast(node.right, integer_identifiers=integer_identifiers)
        rewritten = BinaryOp(node.op, left, right)
        if node.op == "/" and _expr_is_cypher_integer_like(left, integer_identifiers=integer_identifiers) and _expr_is_cypher_integer_like(
            right,
            integer_identifiers=integer_identifiers,
        ):
            return FunctionCall("toInteger", (rewritten,))
        return rewritten
    return _rebuild_expr_node(
        node,
        rewrite=lambda child: _rewrite_cypher_integer_division_ast(child, integer_identifiers=integer_identifiers),
        error_context="cypher integer division rewrite",
    )


def _rewrite_alias_properties_to_outputs(
    expr_text: str,
    *,
    source_alias: str,
    property_outputs: Mapping[str, str],
    params: Optional[Mapping[str, object]],
    alias_targets: Mapping[str, ASTObject],
    field: str,
    line: int,
    column: int,
) -> str:
    from graphistry.compute.gfql.cypher import projection_planning as _projection

    from graphistry.compute.gfql.cypher.lowering import _parse_row_expr

    node = _parse_row_expr(
        expr_text,
        params=params,
        alias_targets=alias_targets,
        field=field,
        line=line,
        column=column,
    )

    def _rewrite(node_in: ExprNode, shadowed_aliases: AbstractSet[str]) -> ExprNode:
        if isinstance(node_in, PropertyAccessExpr) and isinstance(node_in.value, Identifier):
            alias_name, prop = _projection._qualified_ref_from_node(  # type: ignore[misc]  # Optional result
                node_in,
                field=field,
                value=expr_text,
                line=line,
                column=column,
            )
            if alias_name not in shadowed_aliases and alias_name == source_alias and prop is not None:
                output_name = property_outputs.get(prop)
                if output_name is not None:
                    return Identifier(output_name)
            return PropertyAccessExpr(
                _rewrite(node_in.value, shadowed_aliases), node_in.property
            )
        if isinstance(node_in, QuantifierExpr):
            nested_shadowed_aliases = shadowed_aliases | {node_in.var}
            return QuantifierExpr(
                node_in.fn,
                node_in.var,
                _rewrite(node_in.source, shadowed_aliases),
                _rewrite(node_in.predicate, nested_shadowed_aliases),
            )
        if isinstance(node_in, ListComprehension):
            nested_shadowed_aliases = shadowed_aliases | {node_in.var}
            return ListComprehension(
                node_in.var,
                _rewrite(node_in.source, shadowed_aliases),
                predicate=None if node_in.predicate is None else _rewrite(
                    node_in.predicate, nested_shadowed_aliases
                ),
                projection=None if node_in.projection is None else _rewrite(
                    node_in.projection, nested_shadowed_aliases
                ),
            )
        return _rebuild_expr_node(
            node_in,
            rewrite=lambda child: _rewrite(child, shadowed_aliases),
            error_context="alias property rewrite",
        )

    return _render_expr_node(_rewrite(node, frozenset()))


def _rewrite_expr_to_output_names(
    expr_text: str,
    *,
    available_columns: AbstractSet[str],
    replacements: Mapping[str, str],
    params: Optional[Mapping[str, object]],
    field: str,
    line: int,
    column: int,
) -> str:
    from graphistry.compute.gfql.cypher.lowering import _parse_row_expr

    node = _parse_row_expr(
        expr_text,
        params=params,
        field=field,
        line=line,
        column=column,
    )

    def _rewrite(node_in: ExprNode) -> ExprNode:
        if isinstance(node_in, Identifier):
            if node_in.name in available_columns:
                return Identifier(node_in.name, quoted=node_in.quoted)
            replacement = replacements.get(node_in.name)
            if replacement is not None:
                return Identifier(replacement, quoted=node_in.quoted)
        rendered = _render_expr_node(node_in)
        replacement = replacements.get(rendered)
        if replacement is not None:
            return Identifier(replacement, quoted=True)
        return _rebuild_expr_node(node_in, rewrite=_rewrite, error_context="output rewrite")

    return _render_expr_node(_rewrite(node))

