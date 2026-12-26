"""Connected comma-pattern MATCH join lowering and filter pushdown."""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union, cast
from typing_extensions import Literal

from graphistry.compute.ast import ASTNode, ASTObject, where_rows
from graphistry.compute.chain import Chain
from graphistry.compute.exceptions import GFQLValidationError
from graphistry.compute.gfql.cypher.ast import (
    BooleanExpr,
    CypherLiteral,
    CypherQuery,
    ExpressionText,
    LabelRef,
    MatchClause,
    NodePattern,
    OrderByClause,
    PatternElement,
    ProjectionStage,
    PropertyRef,
    RelationshipPattern,
    ReturnClause,
    SourceSpan,
    WhereClause,
    WhereOp,
    WherePredicate,
)
from graphistry.compute.gfql.cypher.expression_text import render_expr_node as _render_expr_node
from graphistry.compute.gfql.cypher.lowering_aggregates import (
    _aggregate_spec,
    _post_aggregate_expr_plan,
)
from graphistry.compute.gfql.cypher.lowering_common import (
    _ZONED_ISO_TEMPORAL_TEXT_RE,
    _unsupported,
)
from graphistry.compute.gfql.cypher.lowering_expr_validation import (
    _CYPHER_INT64_MAX,
    _CYPHER_INT64_MIN,
)
from graphistry.compute.gfql.cypher.lowering_expressions import (
    _expr_match_alias_usage,
    _parse_row_expr,
    _resolve_literal,
    _row_expr_arg,
    _row_where_predicate_text,
)
from graphistry.compute.gfql.cypher.lowering_logical_plan import _logical_plan_from_query_graph
from graphistry.compute.gfql.cypher.lowering_patterns import (
    _alias_target,
    _dynamic_property_entry_constraints,
    _is_node_connected_multi_pattern_clause,
    _lower_match_clause_with_alias_equalities,
    _target_filter_dict,
)
from graphistry.compute.gfql.cypher.lowering_row_stages import _lower_row_column_stage
from graphistry.compute.gfql.cypher.lowering_types import (
    CompiledCypherExecutionExtras,
    CompiledCypherQuery,
    ConnectedMatchJoinPlan,
    _StageScope,
    _normalize_execution_extras,
)
from graphistry.compute.gfql.cypher.lowering_where import (
    _apply_label_where,
    _apply_literal_where,
    _where_clause_expr_text,
)
from graphistry.compute.gfql.cypher.pattern_where_properties import (
    expr_property_access_node_aliases as _expr_property_access_node_aliases,
)
from graphistry.compute.gfql.expr_parser import (
    BinaryOp,
    ExprNode,
    Identifier,
    Literal as ExprLiteral,
    PropertyAccessExpr,
    UnaryOp,
    _rebuild_expr_node,
)
from graphistry.compute.gfql.ir.query_graph import ConnectedComponent, QueryGraph
from graphistry.compute.gfql.same_path_types import EDGE_IDENTITY_COLUMN, NODE_IDENTITY_COLUMN
from graphistry.compute.predicates.ASTPredicate import ASTPredicate
from graphistry.compute.typing import DType, NodeDtypes


def _connected_join_alias_identity_expr(
    expr_text: str,
    *,
    alias_targets: Mapping[str, ASTObject],
    params: Optional[Mapping[str, Any]],
    field: str,
    line: int,
    column: int,
) -> str:
    node = _parse_row_expr(
        expr_text,
        params=params,
        alias_targets=alias_targets,
        field=field,
        line=line,
        column=column,
    )

    def _rewrite(node_in: ExprNode) -> ExprNode:
        if isinstance(node_in, PropertyAccessExpr) and isinstance(node_in.value, Identifier):
            if "." not in node_in.value.name and node_in.value.name in alias_targets:
                return node_in
            return PropertyAccessExpr(_rewrite(node_in.value), node_in.property)
        if isinstance(node_in, Identifier) and "." not in node_in.name and node_in.name in alias_targets:
            target = alias_targets[node_in.name]
            prop = NODE_IDENTITY_COLUMN if isinstance(target, ASTNode) else EDGE_IDENTITY_COLUMN
            return PropertyAccessExpr(Identifier(node_in.name), prop)
        return _rebuild_expr_node(node_in, rewrite=_rewrite, error_context="connected join identity rewrite")

    return _render_expr_node(_rewrite(node))


def _rewrite_connected_join_return_clause(
    clause: ReturnClause,
    *,
    alias_targets: Mapping[str, ASTObject],
    params: Optional[Mapping[str, Any]],
) -> ReturnClause:
    return replace(
        clause,
        items=tuple(
            replace(
                item,
                expression=ExpressionText(
                    text=_connected_join_alias_identity_expr(
                        item.expression.text,
                        alias_targets=alias_targets,
                        params=params,
                        field=clause.kind,
                        line=item.span.line,
                        column=item.span.column,
                    ),
                    span=item.expression.span,
                ),
            )
            for item in clause.items
        ),
    )


def _rewrite_connected_join_order_by_clause(
    clause: Optional[OrderByClause],
    *,
    alias_targets: Mapping[str, ASTObject],
    params: Optional[Mapping[str, Any]],
) -> Optional[OrderByClause]:
    if clause is None:
        return None
    return replace(
        clause,
        items=tuple(
            replace(
                item,
                expression=ExpressionText(
                    text=_connected_join_alias_identity_expr(
                        item.expression.text,
                        alias_targets=alias_targets,
                        params=params,
                        field="order_by",
                        line=item.span.line,
                        column=item.span.column,
                    ),
                    span=item.expression.span,
                ),
            )
            for item in clause.items
        ),
    )


def _rewrite_connected_join_expr(
    expr: Optional[ExpressionText],
    *,
    alias_targets: Mapping[str, ASTObject],
    params: Optional[Mapping[str, Any]],
    field: str,
    line: int,
    column: int,
) -> Optional[ExpressionText]:
    if expr is None:
        return None
    return ExpressionText(
        text=_connected_join_alias_identity_expr(
            expr.text,
            alias_targets=alias_targets,
            params=params,
            field=field,
            line=line,
            column=column,
        ),
        span=expr.span,
    )


def _reject_unsupported_connected_join_clause_shapes(
    clause: ReturnClause,
    *,
    alias_targets: Mapping[str, ASTObject],
    params: Optional[Mapping[str, Any]],
) -> None:
    for item in clause.items:
        if item.expression.text == "*":
            raise _unsupported(
                f"Cypher {clause.kind.upper()} * is not yet supported for connected comma-pattern join lowering",
                field=clause.kind,
                value="*",
                line=item.span.line,
                column=item.span.column,
            )
        agg_spec = _aggregate_spec(item, params=params, alias_targets=alias_targets)
        if agg_spec is not None and agg_spec.func == "collect" and agg_spec.expr_text in alias_targets:
            raise _unsupported(
                "Cypher collect(alias) is not yet supported for connected comma-pattern join lowering",
                field=clause.kind,
                value=item.expression.text,
                line=item.span.line,
                column=item.span.column,
            )
        if agg_spec is None and item.expression.text in alias_targets:
            raise _unsupported(
                "Cypher whole-row alias projection is not yet supported for connected comma-pattern join lowering",
                field=clause.kind,
                value=item.expression.text,
                line=item.span.line,
                column=item.span.column,
            )


def _connected_join_alias_targets(
    clause: MatchClause,
    *,
    params: Optional[Mapping[str, Any]],
) -> Mapping[str, ASTObject]:
    combined_alias_targets: Dict[str, ASTObject] = {}
    for idx, pattern in enumerate(clause.patterns):
        single_clause = replace(
            clause,
            patterns=(pattern,),
            pattern_aliases=(None,),
            pattern_alias_kinds=(clause.resolved_pattern_alias_kinds[idx],),
        )
        ops, _ = _lower_match_clause_with_alias_equalities(single_clause, params=params)
        for alias, target in _alias_target(ops).items():
            if alias not in combined_alias_targets:
                combined_alias_targets[alias] = target
    return combined_alias_targets


def _clause_has_connected_join_whole_row_alias_passthrough(
    clause: ReturnClause,
    *,
    alias_targets: Mapping[str, ASTObject],
    params: Optional[Mapping[str, Any]],
) -> bool:
    for item in clause.items:
        agg_spec = _aggregate_spec(item, params=params, alias_targets=alias_targets)
        if agg_spec is None and item.expression.text in alias_targets:
            return True
    return False


def _query_requires_general_lowering_for_connected_join(
    query: CypherQuery,
    *,
    params: Optional[Mapping[str, Any]],
) -> bool:
    if len(query.matches) != 1 or not _is_node_connected_multi_pattern_clause(query.matches[0]):
        return False
    alias_targets = _connected_join_alias_targets(query.matches[0], params=params)
    return any(
        _clause_has_connected_join_whole_row_alias_passthrough(
            stage.clause,
            alias_targets=alias_targets,
            params=params,
        )
        for stage in query.with_stages
    ) or _clause_has_connected_join_whole_row_alias_passthrough(
        query.return_,
        alias_targets=alias_targets,
        params=params,
    )


def _query_has_aggregate_stage(
    query: CypherQuery,
    *,
    params: Optional[Mapping[str, Any]],
) -> bool:
    clauses = [stage.clause for stage in query.with_stages] + [query.return_]
    for clause in clauses:
        for item in clause.items:
            if _aggregate_spec(item, params=params, alias_targets={}) is not None:
                return True
            if _post_aggregate_expr_plan(item, params=params, alias_targets={}) is not None:
                return True
    return False


def _pattern_alias_lists(pattern: Sequence[PatternElement]) -> Tuple[List[str], List[str]]:
    node_aliases: List[str] = []
    edge_aliases: List[str] = []
    for element in pattern:
        alias = getattr(element, "variable", None)
        if alias is None:
            continue
        if isinstance(element, NodePattern):
            node_aliases.append(alias)
        elif isinstance(element, RelationshipPattern):
            edge_aliases.append(alias)
    return node_aliases, edge_aliases


def _connected_component_from_pattern(
    pattern: Sequence[PatternElement],
    *,
    entry_points: Sequence[str],
) -> ConnectedComponent:
    node_aliases, edge_aliases = _pattern_alias_lists(pattern)
    return ConnectedComponent(
        node_aliases=node_aliases,
        edge_aliases=edge_aliases,
        entry_points=list(entry_points),
        hop_order=list(range(len(edge_aliases))),
    )


def _connected_join_literal_op(op: str, *, reverse: bool = False) -> Optional[WhereOp]:
    normalized = "==" if op == "=" else op
    if normalized not in {"==", "!=", "<", "<=", ">", ">="}:
        return None
    if not reverse:
        return cast(WhereOp, normalized)
    return cast(WhereOp, {
        "==": "==",
        "!=": "!=",
        "<": ">",
        "<=": ">=",
        ">": "<",
        ">=": "<=",
    }[normalized])


def _connected_join_expr_property_ref(
    node: ExprNode,
    *,
    span: SourceSpan,
) -> Optional[PropertyRef]:
    if isinstance(node, PropertyAccessExpr) and isinstance(node.value, Identifier):
        if "." in node.value.name:
            return None
        return PropertyRef(alias=node.value.name, property=node.property, span=span)
    if isinstance(node, Identifier):
        parts = node.name.split(".")
        if len(parts) == 2 and all(parts):
            return PropertyRef(alias=parts[0], property=parts[1], span=span)
    return None


def _connected_join_expr_literal_value(node: ExprNode) -> Tuple[bool, Optional[CypherLiteral]]:
    # `NUMBER` carries an optional sign as a lexer terminal, so a signed literal only
    # folds when the sign is lexically adjacent (`-1`). With a space or parens
    # (`- 1`, `-(1)`) the unary survives as a node and must be folded here, or the
    # comparison silently falls back to a row residual instead of pushing down.
    if isinstance(node, ExprLiteral):
        return True, cast(Optional[CypherLiteral], node.value)
    if isinstance(node, UnaryOp) and node.op in {"+", "-"} and isinstance(node.operand, ExprLiteral):
        value = node.operand.value
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return True, cast(CypherLiteral, value if node.op == "+" else -value)
    return False, None


_CONNECTED_JOIN_STRING_OPS = frozenset({"contains", "starts_with", "ends_with", "regex"})


_CONNECTED_JOIN_ORDERING_OPS = frozenset({"!=", "<", "<=", ">", ">="})


def _connected_join_dtype_classes(dtype: Any) -> Tuple[bool, bool]:
    """Classify `dtype` as (numeric, string) using the validator's own helpers, verbatim.

    `_node_dtypes_for_pushdown` hands us the dtype the executor will actually filter on, so
    asking `filter_by_dict`'s helpers is asking the executor itself -- planner and validator
    agree by construction, and anything they both decline fails closed at the caller.

    Deliberately no kind/text fallback. `pd.api.types.is_numeric_dtype` returns False without
    raising both for a dtype pandas cannot parse and for one it authoritatively knows is not
    numeric, so a "both False" fallback cannot tell those apart -- and overriding the
    authoritative answer is what made Arrow bool/dictionary columns raise where the residual
    answers.
    """
    from graphistry.compute.filter_by_dict import _is_numeric_dtype_safe, _is_string_dtype_safe

    return bool(_is_numeric_dtype_safe(dtype)), bool(_is_string_dtype_safe(dtype))


def _connected_join_dtype_widens(dtype: Any) -> bool:
    """Whether the join can change `dtype`'s class before the filter runs.

    The gate reads the source nodes frame, but the executor filters a joined one, and an
    unmatched row introduces NaN. `bool` cannot hold NaN so pandas widens it to `object` --
    numeric to the gate, string to the validator. `int64` widens to `float64`, which stays
    numeric and is harmless; `bool` is the only common dtype that crosses the boundary.
    """
    import pandas as _pd

    try:
        return bool(_pd.api.types.is_bool_dtype(dtype)) and not bool(_pd.api.types.is_extension_array_dtype(dtype))
    except Exception:
        return False


def _connected_join_dtype_admits(op: WhereOp, value: Optional[Union[str, int, float, bool]], dtype: DType) -> bool:
    """Whether pushing `op`/`value` onto a column of `dtype` matches residual semantics.

    A pushed `filter_dict` is schema-validated against the real column, while the row
    residual evaluates leniently (Cypher 3-valued logic yields no rows). Pushing a
    type-incompatible atom therefore turns a correct empty result into a hard error, so
    those atoms have to stay residual.

    Mirrors the validator that actually runs, `compute/filter_by_dict.py`, and reuses its
    dtype helpers: they agree by construction (`bool` counts as numeric there) and stay
    correct on non-pandas dtypes. `compute/validate_schema.py` looks similar but is dead
    code -- only a docs test imports it -- and it disagrees on `bool`.
    """
    if _connected_join_dtype_widens(dtype):
        return False
    is_numeric_col, is_string_col = _connected_join_dtype_classes(dtype)
    if not is_numeric_col and not is_string_col:
        # Unrecognized dtype: fail closed. Pushing on a guess is how a correct empty
        # result becomes a type error.
        return False
    if op in _CONNECTED_JOIN_STRING_OPS:
        return is_string_col
    if op in _CONNECTED_JOIN_ORDERING_OPS:
        # These lower to NumericASTPredicate, rejected on a non-numeric column.
        return is_numeric_col
    if isinstance(value, str):
        return not is_numeric_col
    if isinstance(value, bool):
        return True
    if isinstance(value, (int, float)):
        return not is_string_col
    return True


def _connected_join_pushable_value(
    op: WhereOp,
    value: Optional[CypherLiteral],
    *,
    params: Optional[Mapping[str, Any]],
    column: Optional[str] = None,
    node_dtypes: Optional[NodeDtypes] = None,
) -> bool:
    """Whether `op`/`value` survives the trip into a node `filter_dict`.

    Pushdown is an optimization: anything not exactly representable must stay a
    `where_rows` residual rather than push a filter that means something else.

    - `None` pushes down to a `filter_dict` equality, not to the three-valued-logic
      comparison Cypher specifies for `nick = null`; the residual owns that meaning.
    - Ordering/inequality ops lower to `NumericASTPredicate`, which admits only int/float
      (`bool` is an `int` subclass but is not a numeric column predicate), so pushing a
      string or bool would raise where the residual answers correctly.

    Parameters must be resolved first: `$v` arrives as an unresolved `ParameterRef`, and
    judging that ref instead of its value is how `nick = $v`/`{'v': None}` slipped through.
    An unresolvable ref stays a residual, which reports the missing parameter itself.
    """
    try:
        resolved = _resolve_literal(cast(CypherLiteral, value), params=params, field="where") if value is not None else None
    except GFQLValidationError:
        return False
    if resolved is None:
        return False
    if isinstance(resolved, (dict, list, tuple, set)):
        # A dict survives `_filter_dict_to_json` verbatim and `maybe_filter_dict_from_json`
        # revives it via `predicates_from_json`, so a param like {'type': 'GT', 'val': 26}
        # would execute as `> 26` instead of an equality against a map.
        return False
    if (
        isinstance(resolved, int)
        and not isinstance(resolved, bool)
        and not (_CYPHER_INT64_MIN <= resolved <= _CYPHER_INT64_MAX)
    ):
        # The 64-bit literal guard lives on the row-expr path, so pushing an out-of-range
        # int would evade it and reach pandas, which overflows with a raw OverflowError.
        return False
    if isinstance(resolved, str) and _ZONED_ISO_TEMPORAL_TEXT_RE.match(resolved) is not None:
        # tz-suffixed ISO temporal text string-compares wrongly when pushed; the residual compares instants.
        return False
    if op in _CONNECTED_JOIN_STRING_OPS:
        if not isinstance(resolved, str):
            return False
    elif op == "==":
        if not isinstance(resolved, (str, int, float, bool)):
            return False
    elif not (isinstance(resolved, (int, float)) and not isinstance(resolved, bool)):
        return False
    if node_dtypes is None:
        # No schema (e.g. bare `compile_cypher()` with no graph). Keep the value-type
        # decision; execution always goes through `gfql()`, which supplies dtypes.
        return True
    if column is None or column not in node_dtypes:
        return False
    return _connected_join_dtype_admits(op, resolved, node_dtypes[column])


def _connected_join_mergeable_filter(target: ASTNode, prop: str, *, op: WhereOp, resolved: Optional[Union[str, int, float, bool]]) -> bool:
    """Whether pushing `op`/`resolved` onto `prop` can merge with what is already there.

    `_merge_filter_predicates` wraps raw scalars with `comparison.eq`, which serializes to
    `{'type': 'EQ'}` -- but `predicates/from_json.py` binds that tag to `predicates.numeric.EQ`,
    which admits only int/float. Merging a non-numeric scalar on EITHER side therefore builds
    a filter that raises when the executor rehydrates it. That write/read split is not ours to
    fix here; just don't create it.

    Both sides must be checked. `filter_dict` is mutated as earlier atoms in the same WHERE
    push, so the existing value may be an inline scalar OR a predicate a previous push left
    behind -- checking only the existing side made this order-dependent
    (`= 'a' AND CONTAINS 'x'` blocked, `CONTAINS 'x' AND = 'a'` not).
    """
    existing_filter = _target_filter_dict(target) or {}
    if prop not in existing_filter:
        return True
    existing = existing_filter[prop]
    if not (isinstance(existing, ASTPredicate) or (isinstance(existing, (int, float)) and not isinstance(existing, bool))):
        return False
    # `_predicate_value` keeps `==` as a raw value; every other supported op builds a real
    # predicate, which round-trips on its own tag.
    if op == "==" and not isinstance(resolved, (int, float)):
        return False
    return True


def _apply_connected_join_node_filter(
    alias_targets_by_pattern: Sequence[Mapping[str, ASTObject]],
    *,
    prop_ref: PropertyRef,
    op: WhereOp,
    value: Optional[CypherLiteral],
    params: Optional[Mapping[str, Any]],
    node_dtypes: Optional[NodeDtypes] = None,
) -> bool:
    if not _connected_join_pushable_value(
        op, value, params=params, column=prop_ref.property, node_dtypes=node_dtypes
    ):
        return False
    try:
        resolved_value = (
            _resolve_literal(cast(CypherLiteral, value), params=params, field="where")
            if value is not None
            else None
        )
    except GFQLValidationError:
        return False
    for alias_targets in alias_targets_by_pattern:
        target = alias_targets.get(prop_ref.alias)
        if not isinstance(target, ASTNode):
            continue
        if not _connected_join_mergeable_filter(target, prop_ref.property, op=op, resolved=resolved_value):
            return False
    pushed = False
    for alias_targets in alias_targets_by_pattern:
        target = alias_targets.get(prop_ref.alias)
        if not isinstance(target, ASTNode):
            continue
        _apply_literal_where(
            cast(Dict[str, ASTObject], alias_targets),
            left=prop_ref,
            op=op,
            right=value,
            params=params,
        )
        pushed = True
    return pushed


def _pushdown_connected_join_atom_filter(
    expr: ExpressionText,
    alias_targets_by_pattern: Sequence[Mapping[str, ASTObject]],
    alias_targets: Mapping[str, ASTObject],
    *,
    params: Optional[Mapping[str, Any]],
    node_dtypes: Optional[NodeDtypes] = None,
) -> bool:
    try:
        node = _parse_row_expr(
            expr.text,
            params=params,
            alias_targets=alias_targets,
            field="where",
            line=expr.span.line,
            column=expr.span.column,
        )
    except GFQLValidationError:
        return False
    if not isinstance(node, BinaryOp):
        return False

    op = _connected_join_literal_op(node.op)
    if op is not None:
        left_ref = _connected_join_expr_property_ref(node.left, span=expr.span)
        right_is_literal, right_value = _connected_join_expr_literal_value(node.right)
        if left_ref is not None and right_is_literal:
            return _apply_connected_join_node_filter(
                alias_targets_by_pattern,
                prop_ref=left_ref,
                op=op,
                value=right_value,
                params=params,
                node_dtypes=node_dtypes,
            )
        reverse_op = _connected_join_literal_op(node.op, reverse=True)
        right_ref = _connected_join_expr_property_ref(node.right, span=expr.span)
        left_is_literal, left_value = _connected_join_expr_literal_value(node.left)
        if right_ref is not None and left_is_literal and reverse_op is not None:
            return _apply_connected_join_node_filter(
                alias_targets_by_pattern,
                prop_ref=right_ref,
                op=reverse_op,
                value=left_value,
                params=params,
                node_dtypes=node_dtypes,
            )

    return False


def _pushdown_connected_join_where_filters(
    where: Optional[WhereClause],
    alias_targets_by_pattern: Sequence[Mapping[str, ASTObject]],
    alias_targets: Mapping[str, ASTObject],
    *,
    params: Optional[Mapping[str, Any]],
    node_dtypes: Optional[NodeDtypes] = None,
) -> Optional[List[ExpressionText]]:
    if where is None:
        return []

    # Push structured predicates on the expr_tree parser path. When no expr_tree is
    # present, the residual loop below treats predicates as an implicit AND list and
    # applies pushdown exactly once.
    if where.expr_tree is not None:
        for predicate in where.predicates:
            if not isinstance(predicate, WherePredicate):
                continue
            if isinstance(predicate.left, LabelRef):
                for pattern_targets in alias_targets_by_pattern:
                    target = pattern_targets.get(predicate.left.alias)
                    if isinstance(target, ASTNode):
                        _apply_label_where(cast(Dict[str, ASTObject], pattern_targets), left=predicate.left)
                continue
            if isinstance(predicate.right, PropertyRef):
                continue
            if not isinstance(predicate.left, PropertyRef):
                continue
            _apply_connected_join_node_filter(
                alias_targets_by_pattern,
                prop_ref=predicate.left,
                op=predicate.op,
                value=cast(Optional[CypherLiteral], predicate.right),
                params=params,
                node_dtypes=node_dtypes,
            )

    residuals: List[ExpressionText] = []

    def _walk(expr_node: BooleanExpr) -> None:
        if expr_node.op == "and" and expr_node.left is not None and expr_node.right is not None:
            _walk(expr_node.left)
            _walk(expr_node.right)
            return
        if expr_node.op == "atom" and expr_node.atom_text is not None:
            atom = ExpressionText(text=expr_node.atom_text, span=expr_node.atom_span or expr_node.span)
            pushed = _pushdown_connected_join_atom_filter(
                atom,
                alias_targets_by_pattern,
                alias_targets,
                params=params,
                node_dtypes=node_dtypes,
            )
            if not pushed:
                residuals.append(atom)
            return
        synthesized = _where_clause_expr_text(where)
        if synthesized is not None:
            residuals.append(synthesized)

    if where.expr_tree is not None:
        _walk(where.expr_tree)
        return residuals

    for predicate in where.predicates:
        if not isinstance(predicate, WherePredicate):
            return None
        pushed = False
        if isinstance(predicate.left, LabelRef):
            for pattern_targets in alias_targets_by_pattern:
                target = pattern_targets.get(predicate.left.alias)
                if isinstance(target, ASTNode):
                    _apply_label_where(cast(Dict[str, ASTObject], pattern_targets), left=predicate.left)
                    pushed = True
        elif isinstance(predicate.left, PropertyRef) and not isinstance(predicate.right, PropertyRef):
            pushed = _apply_connected_join_node_filter(
                alias_targets_by_pattern,
                prop_ref=predicate.left,
                op=predicate.op,
                value=cast(Optional[CypherLiteral], predicate.right),
                params=params,
                node_dtypes=node_dtypes,
            )
        if pushed:
            continue
        row_text = _row_where_predicate_text(predicate)
        if row_text is None:
            return None
        residuals.append(ExpressionText(text=row_text, span=where.span))
    return residuals


def _connected_join_required_property_aliases(
    query: CypherQuery,
    *,
    alias_targets: Mapping[str, ASTObject],
    residual_filters: Sequence[ExpressionText],
    params: Optional[Mapping[str, Any]],
) -> Optional[Set[str]]:
    if query.with_stages:
        return None
    node_aliases = {alias for alias, target in alias_targets.items() if isinstance(target, ASTNode)}
    required: Set[str] = set()

    exprs: List[Tuple[str, int, int, str]] = []
    for expr in residual_filters:
        exprs.append((expr.text, expr.span.line, expr.span.column, "where"))
    for item in query.return_.items:
        exprs.append((item.expression.text, item.span.line, item.span.column, query.return_.kind))
    if query.order_by is not None:
        for order_item in query.order_by.items:
            exprs.append((order_item.expression.text, order_item.span.line, order_item.span.column, "order_by"))

    for text, line, column, field_name in exprs:
        if text == "*":
            continue
        try:
            non_aggregate_aliases, _aggregate_aliases = _expr_match_alias_usage(
                text,
                alias_targets=alias_targets,
                params=params,
                field=field_name,
                line=line,
                column=column,
            )
            prop_aliases = _expr_property_access_node_aliases(
                text,
                parse_row_expr=_parse_row_expr,
                alias_targets=alias_targets,
                params=params,
                field=field_name,
                line=line,
                column=column,
            )
        except GFQLValidationError:
            return None
        required.update(alias for alias in non_aggregate_aliases if alias in node_aliases)
        required.update(alias for alias in prop_aliases if alias in node_aliases)
        # A bare node alias used *inside* an aggregate (e.g. ``count(p)`` /
        # ``count(DISTINCT p)``) is rewritten by _connected_join_alias_identity_expr to
        # ``p.__gfql_node_id__``, so its identity column must still be attached even though
        # it is neither a non-aggregate use nor a property access. Attaching by alias here
        # is a no-op when the alias is already required via a property access (e.g.
        # ``count(p.age)``); it only adds the otherwise-missing bare-aggregate case.
        required.update(alias for alias in _aggregate_aliases if alias in node_aliases)
    return required


def _compile_connected_match_join(
    query: CypherQuery,
    *,
    params: Optional[Mapping[str, Any]] = None,
    semantic_entity_kinds: Optional[Mapping[str, Literal["node", "edge", "scalar"]]] = None,
    node_dtypes: Optional[NodeDtypes] = None,
) -> CompiledCypherQuery:
    clause = query.matches[0]
    pattern_chains: List[Chain] = []
    pattern_node_aliases: List[Set[str]] = []
    alias_targets_by_pattern: List[Mapping[str, ASTObject]] = []
    combined_alias_targets: Dict[str, ASTObject] = {}
    pre_join_filters: List[ExpressionText] = []

    for idx, pattern in enumerate(clause.patterns):
        single_clause = MatchClause(
            patterns=(pattern,),
            optional=clause.optional,
            span=clause.span,
            pattern_aliases=(None,),
            pattern_alias_kinds=(clause.resolved_pattern_alias_kinds[idx],),
        )
        ops, duplicate_alias_where = _lower_match_clause_with_alias_equalities(single_clause, params=params)
        alias_targets = _alias_target(ops)
        alias_targets_by_pattern.append(alias_targets)
        dynamic_where_out, dynamic_row_preds = _dynamic_property_entry_constraints(
            single_clause,
            alias_targets=alias_targets,
            params=params,
        )
        pattern_chains.append(Chain(ops, where=duplicate_alias_where + dynamic_where_out))
        pattern_node_aliases.append({alias for alias, target in alias_targets.items() if isinstance(target, ASTNode)})
        for alias, target in alias_targets.items():
            if alias not in combined_alias_targets:
                combined_alias_targets[alias] = target
        pre_join_filters.extend(
            ExpressionText(text=expr, span=single_clause.span)
            for expr in dynamic_row_preds
        )

    shared_aliases_per_pattern: List[Tuple[str, ...]] = []
    accumulated_aliases = set(pattern_node_aliases[0])
    for node_aliases in pattern_node_aliases[1:]:
        shared = tuple(sorted(accumulated_aliases & node_aliases))
        if not shared:
            raise _unsupported(
                "Cypher connected comma-pattern join lowering requires each additional pattern to share a node alias with the accumulated join graph",
                field="match",
                value=None,
                line=clause.span.line,
                column=clause.span.column,
            )
        shared_aliases_per_pattern.append(shared)
        accumulated_aliases.update(node_aliases)

    if query.where is not None:
        residual_filters = _pushdown_connected_join_where_filters(
            query.where,
            alias_targets_by_pattern,
            combined_alias_targets,
            params=params,
            node_dtypes=node_dtypes,
        )
        if residual_filters is None:
            raise _unsupported(
                "Cypher connected comma-pattern join lowering cannot render this WHERE clause "
                "to a row filter; use engine='pandas' with a supported WHERE shape",
                field="where",
                value=None,
                line=clause.span.line,
                column=clause.span.column,
            )
        pre_join_filters.extend(residual_filters)

    required_prop_aliases = _connected_join_required_property_aliases(
        query,
        alias_targets=combined_alias_targets,
        residual_filters=pre_join_filters,
        params=params,
    )
    pattern_attach_prop_aliases: List[Optional[Tuple[str, ...]]] = []
    for pattern_alias_targets in alias_targets_by_pattern:
        if required_prop_aliases is None:
            pattern_attach_prop_aliases.append(None)
        else:
            pattern_attach_prop_aliases.append(tuple(sorted(required_prop_aliases & set(pattern_alias_targets.keys()))))

    for projection_clause in [stage.clause for stage in query.with_stages] + [query.return_]:
        _reject_unsupported_connected_join_clause_shapes(
            projection_clause,
            alias_targets=combined_alias_targets,
            params=params,
        )

    row_steps: List[ASTObject] = []
    for expr in pre_join_filters:
        rewritten = _rewrite_connected_join_expr(
            expr,
            alias_targets=combined_alias_targets,
            params=params,
            field="where",
            line=expr.span.line,
            column=expr.span.column,
        )
        if rewritten is None:
            continue
        row_steps.append(
            where_rows(
                expr=_row_expr_arg(
                    rewritten,
                    params=params,
                    alias_targets={},
                    field="where",
                )
            )
        )

    scope = _StageScope(
        mode="row_columns",
        alias_targets={},
        active_alias=None,
        row_columns=set(),
        projected_columns={},
        seed_rows=False,
        relationship_count=0,
        allowed_match_aliases=set(),
    )

    for stage in query.with_stages:
        rewritten_stage = replace(
            stage,
            clause=_rewrite_connected_join_return_clause(
                stage.clause,
                alias_targets=combined_alias_targets,
                params=params,
            ),
            where=_rewrite_connected_join_expr(
                stage.where,
                alias_targets=combined_alias_targets,
                params=params,
                field="with.where",
                line=stage.span.line,
                column=stage.span.column,
            ),
            order_by=_rewrite_connected_join_order_by_clause(
                stage.order_by,
                alias_targets=combined_alias_targets,
                params=params,
            ),
        )
        stage_steps, scope = _lower_row_column_stage(rewritten_stage, scope=scope, params=params)
        row_steps.extend(stage_steps)

    final_stage = ProjectionStage(
        clause=_rewrite_connected_join_return_clause(
            query.return_,
            alias_targets=combined_alias_targets,
            params=params,
        ),
        where=None,
        order_by=_rewrite_connected_join_order_by_clause(
            query.order_by,
            alias_targets=combined_alias_targets,
            params=params,
        ),
        skip=query.skip,
        limit=query.limit,
        span=query.return_.span,
    )
    final_steps, _ = _lower_row_column_stage(final_stage, scope=scope, params=params)
    row_steps.extend(final_steps)
    query_graph = QueryGraph(
        components=[
            _connected_component_from_pattern(
                pattern,
                entry_points=() if idx == 0 else shared_aliases_per_pattern[idx - 1],
            )
            for idx, pattern in enumerate(clause.patterns)
        ],
        boundary_aliases={},
        optional_arms=[],
    )
    logical_plan = _logical_plan_from_query_graph(query_graph, optional=False)

    return CompiledCypherQuery(
        chain=Chain([]),
        seed_rows=False,
        execution_extras=_normalize_execution_extras(
            CompiledCypherExecutionExtras(
                connected_match_join=ConnectedMatchJoinPlan(
                    pattern_chains=tuple(pattern_chains),
                    pattern_shared_node_aliases=tuple(shared_aliases_per_pattern),
                    post_join_chain=Chain(row_steps),
                    pattern_attach_prop_aliases=tuple(pattern_attach_prop_aliases),
                ),
                query_graph=query_graph,
                logical_plan=logical_plan,
            )
        ),
    )
