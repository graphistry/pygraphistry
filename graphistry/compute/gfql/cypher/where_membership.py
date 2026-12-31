"""``WHERE alias.prop IN [scalar literals]`` seeds the MATCH pattern.

A literal equality on a MATCH alias lowers onto the pattern's filter dict; a literal list did
not, so the seed reached the executor as a post-join row filter. Each top-level AND conjunct of
that shape becomes ``is_in([...])`` on the node or edge alias and leaves the row WHERE. Lists
holding null keep their three-valued evaluation; OR, NOT and nested lists stay in the WHERE.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, List, Mapping, Optional, Sequence, Tuple, Union

from graphistry.compute.ast import ASTEdge, ASTNode, ASTObject
from graphistry.compute.exceptions import GFQLValidationError
from graphistry.compute.gfql.expr_parser import (
    BinaryOp, ExprNode, FunctionCall, Identifier, ListLiteral, Literal as ExprLiteral, PropertyAccessExpr, SubscriptExpr,
    iter_expr_children)
from graphistry.compute.predicates.is_in import is_in

if TYPE_CHECKING:
    from graphistry.compute.gfql.cypher.ast import ExpressionText, PropertyRef, SourceSpan

Scalar = Union[str, int, float]


def _relationship_type_test(node: ExprNode) -> Optional[Tuple[str, List[str]]]:
    """``type(r)`` / ``r.type`` ``=``/``IN`` text literals, or an OR of them over one ``r``; else None."""
    if not isinstance(node, BinaryOp):
        return None
    if node.op == "or":
        left, right = _relationship_type_test(node.left), _relationship_type_test(node.right)
        if left is None or right is None or left[0] != right[0]:
            return None
        return left[0], left[1] + [value for value in right[1] if value not in left[1]]
    if node.op not in {"=", "in"}:
        return None
    subject = node.left
    if isinstance(subject, FunctionCall) and subject.name == "type" and len(subject.args) == 1:
        subject = subject.args[0]
    elif isinstance(subject, PropertyAccessExpr) and subject.property == "type":
        subject = subject.value
    else:
        return None
    if not isinstance(subject, Identifier):
        return None
    if node.op == "=":
        items: List[ExprNode] = [node.right]
    elif isinstance(node.right, ListLiteral):
        items = list(node.right.items)
    else:
        return None
    values = [item.value for item in items if isinstance(item, ExprLiteral) and isinstance(item.value, str)]
    if not values or len(values) != len(items):
        return None
    return subject.name, values


def _foldable_edge(target: Optional[ASTObject]) -> bool:
    """A fixed-length relationship with no type filter yet: two filters on one key cannot be merged for flags."""
    return (isinstance(target, ASTEdge) and "type" not in (target.edge_match or {})
            and target.min_hops is None and target.max_hops is None and not target.to_fixed_point)


def _tests_type(node: ExprNode, alias: str) -> bool:
    """``type(alias)``, ``alias.type``, ``alias[...]`` or ``properties(alias)`` anywhere in a parsed expression."""
    if isinstance(node, SubscriptExpr) and isinstance(node.value, Identifier) and node.value.name == alias:
        return True
    if isinstance(node, FunctionCall) and node.name.lower() in {"type", "properties"} and any(
        isinstance(arg, Identifier) and arg.name == alias for arg in node.args
    ):
        return True
    if isinstance(node, PropertyAccessExpr) and node.property == "type" and isinstance(node.value, Identifier) and node.value.name == alias:
        return True
    return any(_tests_type(child, alias) for child in iter_expr_children(node))


def _literal_membership_seed(
    text: str,
    *,
    span: "SourceSpan",
    alias_targets: Mapping[str, ASTObject],
    params: Optional[Mapping[str, Any]],  # hygiene-ok: explicit-any -- Cypher params are heterogeneous JSON scalars
    other_conjuncts: Sequence[str] = (),
) -> Optional[Tuple["PropertyRef", List[Scalar]]]:
    """``alias.prop IN [scalar literals]`` as (property, values), else None."""
    from graphistry.compute.gfql.cypher.ast import PropertyRef
    from graphistry.compute.gfql.cypher.lowering import _ZONED_ISO_TEMPORAL_TEXT_RE, _parse_row_expr

    try:
        node = _parse_row_expr(
            text, params=params, alias_targets=alias_targets, field="where", line=span.line, column=span.column,
        )
    except GFQLValidationError:
        return None  # the row evaluator reports it, with its own wording
    types = _relationship_type_test(node)
    # a WHERE that is exactly one `type(r) = 'x'` is folded later, as a scalar
    folds_later = (
        isinstance(node, BinaryOp) and node.op == "=" and not other_conjuncts and isinstance(node.left, FunctionCall)
    )
    if types is not None and not folds_later and _foldable_edge(alias_targets.get(types[0])):
        try:
            others = [
                _parse_row_expr(other, params=params, alias_targets=alias_targets, field="where", line=span.line, column=span.column)
                for other in other_conjuncts
            ]
        except GFQLValidationError:
            others = None
        # a second type condition on the same relationship skips this fold, not the property path below
        if others is not None and not any(_tests_type(other, types[0]) for other in others):
            return PropertyRef(alias=types[0], property="type", span=span), list(types[1])
    if not isinstance(node, BinaryOp) or node.op != "in":
        return None
    if not (isinstance(node.left, PropertyAccessExpr) and isinstance(node.left.value, Identifier)):
        return None
    alias, prop = node.left.value.name, node.left.property
    if not isinstance(node.right, ListLiteral):
        return None  # a list held in a property or a parameter row is not a constant
    values: List[Scalar] = []
    for item in node.right.items:  # ExprLiteral.value is untyped; this loop is the type check
        value = item.value if isinstance(item, ExprLiteral) else None
        if isinstance(value, bool) or not isinstance(value, (str, int, float)) or (isinstance(value, float) and math.isnan(value)):
            return None  # null and NaN carry three-valued verdicts; a nested list is structural; `true == 1` is not every engine's isin
        if isinstance(value, str) and _ZONED_ISO_TEMPORAL_TEXT_RE.match(value) is not None:
            return None  # datetime('...') lowers to zoned ISO text; the row path compares it as an instant, like `=` keeps it
        values.append(value)
    if not values:
        return None  # `x IN []` is false for every row; NeverMatch has no wire form for the bindings op, so the WHERE keeps it
    if any(isinstance(v, str) for v in values) and not all(isinstance(v, str) for v in values):
        return None  # a list mixing text and numbers is compared element-wise by the row path; isin would coerce
    if not isinstance(alias_targets.get(alias), (ASTNode, ASTEdge)):
        return None
    return PropertyRef(alias=alias, property=prop, span=span), values


def _type_scalar_membership_is_implied(
    prop: str,
    existing: Any,  # hygiene-ok: explicit-any -- filter values are heterogeneous by contract
    values: List[Scalar],
) -> bool:
    """Whether ``prop == existing AND prop IN values`` reduces to ``prop == existing``.

    Fires only for a raw scalar str on ``type`` contained in the list. Keeping the raw scalar
    instead of merging into ``AllOf`` matters because the label__ mirror rewrite in
    ``resolve_filter_column`` resolves raw str values onto ``label__<TYPE>`` flag columns,
    while a merged predicate would look for a scalar ``type`` column flag tables do not have.
    """
    return prop == "type" and isinstance(existing, str) and existing in values


def _apply_membership_where(targets: Mapping[str, ASTObject], *, left: "PropertyRef", values: List[Scalar]) -> None:
    from graphistry.compute.gfql.cypher.lowering import (
        _merge_filter_predicates, _set_target_filter_dict, _target_filter_dict,
    )

    target = targets[left.alias]
    filter_dict = dict(_target_filter_dict(target) or {})
    new_filter = is_in(list(values))
    existing_filter = filter_dict.get(left.property)
    if existing_filter is None or left.property not in filter_dict:
        filter_dict[left.property] = new_filter
    elif not _type_scalar_membership_is_implied(left.property, existing_filter, values):
        filter_dict[left.property] = _merge_filter_predicates(
            existing_filter,
            new_filter,
            field=f"where.{left.alias}.{left.property}",
            line=left.span.line,
            column=left.span.column,
        )
    _set_target_filter_dict(target, filter_dict)


def peel_literal_membership_where(
    expr: "ExpressionText",
    *,
    alias_targets: Mapping[str, ASTObject],
    params: Optional[Mapping[str, Any]],  # hygiene-ok: explicit-any -- Cypher params are heterogeneous JSON scalars
) -> Optional["ExpressionText"]:
    """Move each ``alias.prop IN [scalar literals]`` conjunct onto the pattern as an ``is_in``
    filter and return the WHERE that is left (None when nothing is). The pattern filter and the
    row WHERE agree on these: a row whose property is in the list is kept, every other row is
    dropped.
    """
    from graphistry.compute.gfql.cypher.ast import ExpressionText
    from graphistry.compute.gfql.cypher.row_pushdown import _flatten_and_conjuncts

    conjuncts = _flatten_and_conjuncts(expr.text)
    kept: List[str] = []
    for position, text in enumerate(conjuncts):
        seed = _literal_membership_seed(
            text, span=expr.span, alias_targets=alias_targets, params=params,
            other_conjuncts=conjuncts[:position] + conjuncts[position + 1:])
        if seed is None:
            kept.append(text)
            continue
        left, values = seed
        _apply_membership_where(alias_targets, left=left, values=values)
    if len(kept) == len(conjuncts):
        return expr
    if not kept:
        return None
    return ExpressionText(text=" and ".join(f"({text})" for text in kept), span=expr.span)
