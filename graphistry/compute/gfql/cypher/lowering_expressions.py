"""Row-expression parsing, rewriting, literal resolution and predicate text."""
from __future__ import annotations

import math
import re
from typing import AbstractSet, Any, Dict, Iterable, List, Mapping, Optional, Set, Tuple, Union

from graphistry.compute.ast import ASTEdge, ASTNode, ASTObject
from graphistry.compute.exceptions import ErrorCode, GFQLValidationError
from graphistry.compute.gfql.cypher.ast import (
    CypherLiteral,
    CypherScalar,
    ExpressionText,
    LabelRef,
    ParameterRef,
    PropertyRef,
    WherePredicate,
)
from graphistry.compute.gfql.cypher.entity_identity import _rewrite_collection_alias_entities
from graphistry.compute.gfql.cypher.expression_text import (
    cypher_literal_expr_text as _cypher_literal_expr_text,
    render_expr_node as _render_expr_node,
)
from graphistry.compute.gfql.cypher.lowering_common import (
    _CYPHER_BARE_LABEL_PREDICATE_RE,
    _CYPHER_CHAINED_COMPARISON_RE,
    _CYPHER_ENTITY_KEYS_RE,
    _CYPHER_LABEL_PREDICATE_RE,
    _CYPHER_PARAM_RE,
    _CYPHER_PARAM_TOKEN_RE,
    _ZONED_ISO_TEMPORAL_TEXT_RE,
    _rewrite_unquoted_expr_segments,
    _unsupported,
)
from graphistry.compute.gfql.cypher.lowering_expr_validation import (
    _CYPHER_AGGREGATES,
    _contains_aggregate_call,
    _rewrite_cypher_integer_division_ast,
    _rewrite_expr_identifiers,
    _validate_cypher_boolean_literal_constraints,
    _validate_cypher_expr_constraints,
)
from graphistry.compute.gfql.cypher.lowering_types import _StageColumnBinding
from graphistry.compute.gfql.cypher.reentry import naming as _reentry_naming
from graphistry.compute.gfql.expr_const_fold import fold_constants
from graphistry.compute.gfql.expr_parser import (
    BinaryOp,
    CaseWhen,
    ExprNode,
    FunctionCall,
    GFQLExprParseError,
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
    Wildcard,
    collect_identifiers,
    parse_expr,
)
from graphistry.compute.gfql.identifiers import render_cypher_identifier
from graphistry.compute.gfql.string_literals import render_cypher_string_literal
from graphistry.compute.gfql.temporal.durations import resolve_duration_text_property
from graphistry.compute.gfql.temporal.folding import (
    fold_temporal_constructor_ast,
    rewrite_temporal_constructors_in_expr,
)


def _rewrite_label_predicate_expr(
    expr_text: str,
    *,
    alias_targets: Optional[Mapping[str, ASTObject]] = None,
) -> str:
    def _render(alias: str, labels_text: str) -> str:
        labels = [label for label in labels_text.split(":") if label]
        if alias_targets is not None:
            target = alias_targets.get(alias)
            if isinstance(target, ASTEdge):
                return " and ".join(f"{alias}.type = '{label}'" for label in labels)
        return " and ".join(f"{alias}.label__{label} = true" for label in labels)

    stripped = expr_text.strip()
    full_match = _CYPHER_LABEL_PREDICATE_RE.fullmatch(stripped)
    if full_match is not None:
        alias = full_match.group("alias")
        if alias_targets is None or alias in alias_targets:
            return _render(alias, full_match.group(2))

    def _rewrite_segment(segment: str) -> str:
        def _replace(match: re.Match[str]) -> str:
            alias = match.group("alias")
            if alias_targets is not None and alias not in alias_targets:
                return match.group(0)
            return _render(alias, match.group(2))

        return _CYPHER_BARE_LABEL_PREDICATE_RE.sub(_replace, segment)

    return _rewrite_unquoted_expr_segments(expr_text, rewrite=_rewrite_segment)


def _rewrite_chained_comparison_expr(expr_text: str) -> str:
    def _rewrite_match_text(text: str) -> str:
        match = _CYPHER_CHAINED_COMPARISON_RE.fullmatch(text)
        if match is None:
            return text
        left = match.group("left").strip()
        middle = match.group("middle").strip()
        right = match.group("right").strip()
        if any(token in segment.upper() for token in {" AND", " OR", " XOR"} for segment in (left, middle, right)):
            return text
        return f"({left} {match.group('op1')} {middle}) AND ({middle} {match.group('op2')} {right})"

    def _replace_case_condition(match: re.Match[str]) -> str:
        condition = match.group("condition")
        return match.group(0) if (rewritten_condition := _rewrite_match_text(condition)) == condition else f"{match.group('prefix')}{rewritten_condition}{match.group('suffix')}"

    case_rewritten = _rewrite_unquoted_expr_segments(expr_text, rewrite=lambda segment: re.sub(r"(?P<prefix>\bWHEN\s+)(?P<condition>.*?)(?P<suffix>\s+THEN\b)", _replace_case_condition, segment, flags=re.IGNORECASE | re.DOTALL))
    return case_rewritten if case_rewritten != expr_text or expr_text.lstrip().upper().startswith("CASE ") else _rewrite_match_text(expr_text)


def _parse_validated_row_expr_node(
    expr_text: str,
    *,
    alias_targets: Optional[Mapping[str, ASTObject]],
    field: str,
    line: int,
    column: int,
) -> ExprNode:
    node = fold_temporal_constructor_ast(parse_expr(expr_text))
    _validate_cypher_boolean_literal_constraints(
        node,
        field=field,
        value=expr_text,
        line=line,
        column=column,
    )
    if alias_targets:
        node = _rewrite_collection_alias_entities(node, alias_targets=alias_targets)
    _validate_cypher_expr_constraints(
        node,
        alias_targets=alias_targets,
        field=field,
        value=expr_text,
        line=line,
        column=column,
    )
    return node


def _parse_row_expr(
    expr_text: str,
    *,
    params: Optional[Mapping[str, object]] = None,
    alias_targets: Optional[Mapping[str, ASTObject]] = None,
    allow_missing_params: bool = False,
    field: str,
    line: int,
    column: int,
) -> Any:
    prepared = _rewrite_param_expr(
        expr_text,
        params=params,
        field=field,
        line=line,
        column=column,
        allow_missing=allow_missing_params,
    )
    prepared = _rewrite_entity_keys_expr(prepared, alias_targets=alias_targets)
    prepared = _rewrite_label_predicate_expr(prepared, alias_targets=alias_targets)
    prepared = rewrite_temporal_constructors_in_expr(prepared)
    try:
        return _parse_validated_row_expr_node(
            prepared,
            alias_targets=alias_targets,
            field=field,
            line=line,
            column=column,
        )
    except (GFQLExprParseError, ImportError) as exc:
        rewritten = _rewrite_chained_comparison_expr(prepared)
        if rewritten != prepared:
            try:
                return _parse_validated_row_expr_node(
                    rewritten,
                    alias_targets=alias_targets,
                    field=field,
                    line=line,
                    column=column,
                )
            except (GFQLExprParseError, ImportError):
                pass
        raise GFQLValidationError(
            ErrorCode.E108,
            "Cypher expression is outside the currently supported local GFQL subset",
            field=field,
            value=prepared,
            suggestion="Use column references, supported GFQL scalar expressions, or supported aggregate functions.",
            line=line,
            column=column,
            language="cypher",
        ) from exc


def _rewrite_param_expr(
    expr_text: str,
    *,
    params: Optional[Mapping[str, Any]],
    field: str,
    line: int,
    column: int,
    allow_missing: bool,
) -> str:
    out: List[str] = []
    idx = 0
    in_single = False
    in_double = False
    while idx < len(expr_text):
        ch = expr_text[idx]
        if ch == "'" and not in_double and (idx == 0 or expr_text[idx - 1] != "\\"):
            in_single = not in_single
            out.append(ch)
            idx += 1
            continue
        if ch == '"' and not in_single and (idx == 0 or expr_text[idx - 1] != "\\"):
            in_double = not in_double
            out.append(ch)
            idx += 1
            continue
        if not in_single and not in_double and ch == "$":
            match = _CYPHER_PARAM_TOKEN_RE.match(expr_text, idx)
            if match is not None:
                name = match.group(1)
                if params is None or name not in params:
                    if allow_missing:
                        out.append("null")
                    else:
                        raise GFQLValidationError(
                            ErrorCode.E105,
                            f"Missing Cypher parameter '${name}'",
                            field=field,
                            value=name,
                            suggestion=f"Pass params={{'{name}': ...}} when compiling or executing the query.",
                            line=line,
                            column=column,
                            language="cypher",
                        )
                else:
                    out.append(_cypher_literal_expr_text(params[name]))
                idx = match.end()
                continue
        out.append(ch)
        idx += 1
    return "".join(out)


def _rewrite_entity_keys_expr(
    expr_text: str,
    *,
    alias_targets: Optional[Mapping[str, ASTObject]],
) -> str:
    if not alias_targets:
        return expr_text

    alias_names = list(alias_targets.keys())

    def _rewrite_segment(segment: str) -> str:
        def _replace(match: re.Match[str]) -> str:
            alias = match.group(1)
            target = alias_targets.get(alias)
            if target is None:
                return match.group(0)
            fn = "__node_keys__" if isinstance(target, ASTNode) else "__edge_keys__"
            ordered_aliases = [alias] + [name for name in alias_names if name != alias]
            return f"{fn}({', '.join(ordered_aliases)})"

        return _CYPHER_ENTITY_KEYS_RE.sub(_replace, segment)

    return _rewrite_unquoted_expr_segments(expr_text, rewrite=_rewrite_segment)


def _expr_match_alias_usage(
    expr_text: str,
    *,
    alias_targets: Mapping[str, ASTObject],
    params: Optional[Mapping[str, object]] = None,
    field: str,
    line: int,
    column: int,
) -> Tuple[Set[str], Set[str]]:
    node = _parse_row_expr(
        expr_text,
        params=params,
        alias_targets=alias_targets,
        allow_missing_params=True,
        field=field,
        line=line,
        column=column,
    )
    non_aggregate_aliases: Set[str] = set()
    aggregate_aliases: Set[str] = set()

    def _visit(node_in: ExprNode, *, inside_aggregate: bool = False) -> None:
        if isinstance(node_in, Identifier):
            root = node_in.name.split(".", 1)[0]
            if root in alias_targets:
                if inside_aggregate:
                    aggregate_aliases.add(root)
                else:
                    non_aggregate_aliases.add(root)
            return
        if isinstance(node_in, ExprLiteral):
            return
        if isinstance(node_in, UnaryOp):
            _visit(node_in.operand, inside_aggregate=inside_aggregate)
            return
        if isinstance(node_in, BinaryOp):
            _visit(node_in.left, inside_aggregate=inside_aggregate)
            _visit(node_in.right, inside_aggregate=inside_aggregate)
            return
        if isinstance(node_in, IsNullOp):
            _visit(node_in.value, inside_aggregate=inside_aggregate)
            return
        if isinstance(node_in, FunctionCall):
            child_aggregate = inside_aggregate or node_in.name in _CYPHER_AGGREGATES
            args = node_in.args[:1] if node_in.name in {"__node_keys__", "__edge_keys__"} else node_in.args
            for arg in args:
                _visit(arg, inside_aggregate=child_aggregate)
            return
        if isinstance(node_in, Wildcard):
            return
        if isinstance(node_in, CaseWhen):
            _visit(node_in.condition, inside_aggregate=inside_aggregate)
            _visit(node_in.when_true, inside_aggregate=inside_aggregate)
            _visit(node_in.when_false, inside_aggregate=inside_aggregate)
            return
        if isinstance(node_in, QuantifierExpr):
            _visit(node_in.source, inside_aggregate=inside_aggregate)
            _visit(node_in.predicate, inside_aggregate=inside_aggregate)
            return
        if isinstance(node_in, ListComprehension):
            _visit(node_in.source, inside_aggregate=inside_aggregate)
            if node_in.predicate is not None:
                _visit(node_in.predicate, inside_aggregate=inside_aggregate)
            if node_in.projection is not None:
                _visit(node_in.projection, inside_aggregate=inside_aggregate)
            return
        if isinstance(node_in, ListLiteral):
            for item in node_in.items:
                _visit(item, inside_aggregate=inside_aggregate)
            return
        if isinstance(node_in, MapLiteral):
            for _key, value in node_in.items:
                _visit(value, inside_aggregate=inside_aggregate)
            return
        if isinstance(node_in, SubscriptExpr):
            _visit(node_in.value, inside_aggregate=inside_aggregate)
            _visit(node_in.key, inside_aggregate=inside_aggregate)
            return
        if isinstance(node_in, SliceExpr):
            _visit(node_in.value, inside_aggregate=inside_aggregate)
            if node_in.start is not None:
                _visit(node_in.start, inside_aggregate=inside_aggregate)
            if node_in.stop is not None:
                _visit(node_in.stop, inside_aggregate=inside_aggregate)
            return
        if isinstance(node_in, PropertyAccessExpr):
            if _reentry_naming._is_hidden_reentry_property(node_in.property):
                return
            _visit(node_in.value, inside_aggregate=inside_aggregate)
            return

    _visit(node)
    return non_aggregate_aliases, aggregate_aliases


def _expr_match_aliases(
    expr_text: str,
    *,
    alias_targets: Mapping[str, ASTObject],
    params: Optional[Mapping[str, Any]] = None,
    field: str,
    line: int,
    column: int,
) -> Set[str]:
    non_aggregate_aliases, aggregate_aliases = _expr_match_alias_usage(
        expr_text,
        alias_targets=alias_targets,
        params=params,
        field=field,
        line=line,
        column=column,
    )
    return non_aggregate_aliases | aggregate_aliases


def _expr_non_aggregate_match_aliases(
    expr_text: str,
    *,
    alias_targets: Mapping[str, ASTObject],
    params: Optional[Mapping[str, Any]] = None,
    field: str,
    line: int,
    column: int,
) -> Set[str]:
    non_aggregate_aliases, _aggregate_aliases = _expr_match_alias_usage(
        expr_text,
        alias_targets=alias_targets,
        params=params,
        field=field,
        line=line,
        column=column,
    )
    return non_aggregate_aliases


def _validate_row_expr_scope(
    expr_text: str,
    *,
    alias_targets: Mapping[str, ASTObject],
    active_match_alias: Optional[str],
    allowed_match_aliases: Optional[AbstractSet[str]] = None,
    unwind_aliases: Iterable[str],
    params: Optional[Mapping[str, Any]] = None,
    field: str,
    line: int,
    column: int,
) -> None:
    allowed_roots = set(unwind_aliases)
    if allowed_match_aliases is not None:
        allowed_roots.update(allowed_match_aliases)
    for root in _expr_match_aliases(
        expr_text,
        alias_targets=alias_targets,
        params=params,
        field=field,
        line=line,
        column=column,
    ):
        if active_match_alias is None and root not in allowed_roots:
            raise _unsupported(
                "Cypher row expressions cannot reference MATCH aliases when no row source is active",
                field=field,
                value=expr_text,
                line=line,
                column=column,
            )
        if active_match_alias is not None and root != active_match_alias and root not in allowed_roots:
            raise _unsupported(
                "Cypher row lowering currently supports one MATCH source alias at a time; "
                "for remaining multi-source residuals see issue #1273",
                field=field,
                value=expr_text,
                line=line,
                column=column,
            )


def _whole_param_name(expr_text: str) -> Optional[str]:
    match = _CYPHER_PARAM_RE.match(expr_text.strip())
    if match is None:
        return None
    return match.group(1)


def _row_expr_arg(
    expr: ExpressionText,
    *,
    params: Optional[Mapping[str, Any]],
    alias_targets: Optional[Mapping[str, ASTObject]] = None,
    field: str,
) -> Any:
    param_name = _whole_param_name(expr.text)
    if param_name is not None:
        value = _resolve_literal(
            ParameterRef(name=param_name, span=expr.span),
            params=params,
            field=field,
        )
        if isinstance(value, str):
            return _cypher_literal_expr_text(value)  # a string parameter is a literal, never a column name or expression text
        return value
    node = _parse_row_expr(
        expr.text,
        params=params,
        alias_targets=alias_targets,
        field=field,
        line=expr.span.line,
        column=expr.span.column,
    )
    if _contains_aggregate_call(node):
        raise _unsupported(
            "Cypher aggregate functions must be top-level RETURN/WITH projections or valid post-aggregate expressions",
            field=field,
            value=expr.text,
            line=expr.span.line,
            column=expr.span.column,
        )
    # openCypher integer division truncates when both operands are integer-like.
    # Runtime row expressions do not carry stable identifier type metadata here,
    # so this pass currently rewrites literal-only integer divisions.
    rewritten = _rewrite_cypher_integer_division_ast(
        node,
        integer_identifiers=frozenset(),
    )
    # Plan-time constant folding, so ONE canonical predicate text reaches the row
    # evaluators and the residual translator whichever equivalent spelling was
    # written. Runs AFTER the integer-division rewrite (order is load-bearing) and
    # only where every engine provably agrees — see expr_const_fold, criterion (E).
    folded = fold_constants(rewritten)
    rendered = _render_expr_node(folded)
    if isinstance(folded, ExprLiteral) and not isinstance(folded.value, str):
        # Bare number/bool/null text can equal a column name; parentheses keep it an expression.
        return f"({rendered})"
    return rendered


def _projected_source_replacement(binding: _StageColumnBinding) -> str:
    source = binding.source_name
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*", source):
        return source
    if source in {"null", "true", "false"}:
        return source
    if re.fullmatch(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", source):
        return source
    if source.startswith(("'", "[", "{")):
        return source
    return f"({source})"


def _rewrite_expr_to_projected_sources(
    expr: ExpressionText,
    *,
    projected_columns: Optional[Mapping[str, _StageColumnBinding]],
    params: Optional[Mapping[str, Any]],
    alias_targets: Mapping[str, ASTObject],
    field: str,
) -> ExpressionText:
    if not projected_columns:
        return expr
    from graphistry.compute.gfql.cypher import projection_planning as _projection

    prepared = _rewrite_param_expr(
        expr.text,
        params=params,
        field=field,
        line=expr.span.line,
        column=expr.span.column,
        allow_missing=False,
    )
    prepared = _rewrite_entity_keys_expr(prepared, alias_targets=alias_targets)
    try:
        node = parse_expr(prepared)
    except (GFQLExprParseError, ImportError) as exc:
        raise GFQLValidationError(
            ErrorCode.E108,
            "Cypher expression is outside the currently supported local GFQL subset",
            field=field,
            value=prepared,
            suggestion="Use column references, supported GFQL scalar expressions, or supported aggregate functions.",
            line=expr.span.line,
            column=expr.span.column,
            language="cypher",
        ) from exc
    replacements: Dict[str, str] = {}
    for ident in collect_identifiers(node):
        binding = projected_columns.get(ident)
        if binding is not None:
            replacements[ident] = _projected_source_replacement(binding)
            continue
        alias_name, prop = _projection._split_qualified_name(ident, line=expr.span.line, column=expr.span.column)
        if prop is None:
            continue
        base_binding = projected_columns.get(alias_name)
        if base_binding is None or base_binding.kind != "expr":
            continue
        try:
            source_node = fold_temporal_constructor_ast(parse_expr(base_binding.source_name))
        except (GFQLExprParseError, ImportError):
            continue
        if not isinstance(source_node, ExprLiteral) or not isinstance(source_node.value, str):
            continue
        replacement = resolve_duration_text_property(source_node.value, prop)
        if replacement is None:
            continue
        replacements[ident] = replacement
    if not replacements:
        return ExpressionText(text=prepared, span=expr.span)
    return ExpressionText(
        text=_render_expr_node(_rewrite_expr_identifiers(node, replacements)),
        span=expr.span,
    )


def _resolve_literal(
    value: CypherLiteral,
    *,
    params: Optional[Mapping[str, Any]],
    field: str,
) -> Any:
    if isinstance(value, ParameterRef):
        if params is None or value.name not in params:
            raise GFQLValidationError(
                ErrorCode.E105,
                f"Missing Cypher parameter '${value.name}'",
                field=field,
                value=value.name,
                suggestion=f"Pass params={{'{value.name}': ...}} when compiling or executing the query.",
                line=value.span.line,
                column=value.span.column,
                language="cypher",
            )
        return params[value.name]
    return value


def _resolve_page_value(
    value: Any,
    *,
    params: Optional[Mapping[str, Any]],
    field: str,
    line: int,
    column: int,
) -> int:
    if isinstance(value, ParameterRef):
        resolved = _resolve_literal(value, params=params, field=field)
    elif isinstance(value, ExpressionText):
        resolved = _eval_constant_int_expr(value, params=params, field=field, line=line, column=column)
    else:
        resolved = value
    if isinstance(resolved, bool) or not isinstance(resolved, int):
        raise GFQLValidationError(
            ErrorCode.E108,
            "Cypher SKIP/LIMIT values must be integers",
            field=field,
            value=resolved,
            suggestion="Use a non-negative integer literal or parameter.",
            line=line,
            column=column,
            language="cypher",
        )
    if resolved < 0:
        raise GFQLValidationError(
            ErrorCode.E108,
            "Cypher SKIP/LIMIT values must be non-negative",
            field=field,
            value=resolved,
            suggestion="Use 0 or a positive integer.",
            line=line,
            column=column,
            language="cypher",
        )
    return resolved


def _eval_constant_int_expr(
    expr: ExpressionText,
    *,
    params: Optional[Mapping[str, Any]],
    field: str,
    line: int,
    column: int,
) -> int:
    node = _parse_row_expr(
        expr.text,
        params=params,
        field=field,
        line=line,
        column=column,
    )
    if collect_identifiers(node):
        raise GFQLValidationError(
            ErrorCode.E108,
            "Cypher SKIP/LIMIT expressions cannot depend on row variables in the local compiler",
            field=field,
            value=expr.text,
            suggestion="Use a constant expression or parameter for SKIP/LIMIT.",
            line=line,
            column=column,
            language="cypher",
        )

    def _eval(node: ExprNode) -> Any:
        if isinstance(node, ExprLiteral):
            return node.value
        if isinstance(node, UnaryOp):
            value = _eval(node.operand)
            if node.op == "+":
                return +value
            if node.op == "-":
                return -value
            if node.op == "not":
                return not value
            raise GFQLValidationError(
                ErrorCode.E108,
                "Unsupported unary function in Cypher SKIP/LIMIT expression",
                field=field,
                value=expr.text,
                line=line,
                column=column,
                language="cypher",
            )
        if isinstance(node, BinaryOp):
            left = _eval(node.left)
            right = _eval(node.right)
            if node.op == "+":
                return left + right
            if node.op == "-":
                return left - right
            if node.op == "*":
                return left * right
            if node.op == "/":
                if (
                    isinstance(left, int)
                    and not isinstance(left, bool)
                    and isinstance(right, int)
                    and not isinstance(right, bool)
                ):
                    return int(left / right)
                return left / right
            if node.op == "%":
                return left % right
            raise GFQLValidationError(
                ErrorCode.E108,
                "Cypher SKIP/LIMIT expressions currently support arithmetic constants only",
                field=field,
                value=expr.text,
                line=line,
                column=column,
                language="cypher",
            )
        if isinstance(node, FunctionCall):
            args = tuple(_eval(arg) for arg in node.args)
            if node.name == "ceil" and len(args) == 1:
                return math.ceil(args[0])
            if node.name == "floor" and len(args) == 1:
                return math.floor(args[0])
            if node.name == "abs" and len(args) == 1:
                return abs(args[0])
            if node.name == "tointeger" and len(args) == 1:
                return int(args[0])
            if node.name == "tofloat" and len(args) == 1:
                return float(args[0])
            raise GFQLValidationError(
                ErrorCode.E108,
                "Cypher SKIP/LIMIT expression uses an unsupported function",
                field=field,
                value=expr.text,
                suggestion="Use arithmetic constants, parameters, ceil/floor/abs, or toInteger/toFloat.",
                line=line,
                column=column,
                language="cypher",
            )
        raise GFQLValidationError(
            ErrorCode.E108,
            "Cypher SKIP/LIMIT expression uses an unsupported construct",
            field=field,
            value=expr.text,
            suggestion="Use arithmetic constants or supported numeric functions.",
            line=line,
            column=column,
            language="cypher",
        )

    resolved = _eval(node)
    if isinstance(resolved, bool) or not isinstance(resolved, int):
        raise GFQLValidationError(
            ErrorCode.E108,
            "Cypher SKIP/LIMIT values must resolve to integers",
            field=field,
            value=resolved,
            suggestion="Use a constant integer expression or parameter.",
            line=line,
            column=column,
            language="cypher",
        )
    return resolved


def _render_row_where_operand_text(value: Union[PropertyRef, CypherLiteral]) -> str:
    if isinstance(value, PropertyRef):
        return f"{render_cypher_identifier(value.alias)}.{render_cypher_identifier(value.property)}"
    if isinstance(value, ParameterRef):
        return f"${value.name}"
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return render_cypher_string_literal(value)
    return str(value)


def _is_zoned_iso_temporal_comparison(
    predicate: WherePredicate, *, params: Optional[Mapping[str, CypherScalar]] = None
) -> bool:
    """Keep tz-suffixed ISO temporal TEXT comparisons in ``where_rows``."""
    if predicate.op not in {"==", "!=", "<>", "<", "<=", ">", ">="}:
        return False
    right = predicate.right
    if isinstance(right, ParameterRef):
        if params is None or right.name not in params:
            return False
        right = params[right.name]
    return isinstance(right, str) and _ZONED_ISO_TEMPORAL_TEXT_RE.match(right) is not None


def _row_where_predicate_text(
    predicate: WherePredicate, *, params: Optional[Mapping[str, CypherScalar]] = None
) -> Optional[str]:
    if isinstance(predicate.left, LabelRef):
        return None
    if predicate.op in {"is_null", "is_not_null"}:
        if predicate.right is not None:
            return None
        rendered_op = "IS NOT NULL" if predicate.op == "is_not_null" else "IS NULL"
        return f"{_render_row_where_operand_text(predicate.left)} {rendered_op}"
    if predicate.right is None:
        return None
    op_map = {"==": "=", "<>": "!="}
    rendered_op = op_map.get(predicate.op, predicate.op)
    if rendered_op not in {"=", "!=", "<", "<=", ">", ">="}:
        return None
    right_operand: Union[PropertyRef, CypherLiteral] = predicate.right
    if isinstance(right_operand, ParameterRef) and params is not None and right_operand.name in params:
        right_operand = params[right_operand.name]
    return (
        f"{_render_row_where_operand_text(predicate.left)} "
        f"{rendered_op} "
        f"{_render_row_where_operand_text(right_operand)}"
    )
