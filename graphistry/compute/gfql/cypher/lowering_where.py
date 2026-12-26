"""WHERE, pattern-predicate, searchAny and MATCH query lowering."""
from __future__ import annotations

import re
from dataclasses import replace
from typing import (
    AbstractSet,
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    cast,
)
from typing_extensions import Literal

from graphistry.compute.ast import (
    ASTCall,
    ASTEdge,
    ASTNode,
    ASTObject,
    anti_semi_apply,
    search_any,
    semi_apply_mark,
    serialize_binding_ops,
    where_rows,
)
from graphistry.compute.exceptions import ErrorCode, GFQLValidationError
from graphistry.compute.gfql.cypher._boolean_expr_text import boolean_expr_to_text
from graphistry.compute.gfql.cypher.ast import (
    BooleanExpr,
    CypherLiteral,
    CypherQuery,
    ExpressionText,
    LabelRef,
    MatchClause,
    PropertyRef,
    SourceSpan,
    WhereClause,
    WherePatternPredicate,
    WherePredicate,
)
from graphistry.compute.gfql.cypher.ast_normalizer import ASTNormalizer
from graphistry.compute.gfql.cypher.lowering_alias_guards import (
    _reject_named_path_alias_references,
    _reject_with_rebind_onto_live_alias,
)
from graphistry.compute.gfql.cypher.lowering_common import (
    _CYPHER_BARE_WHERE_GROUPED_ALIAS_RE,
    _fresh_temp_name,
    _unsupported,
    _unsupported_at_span,
)
from graphistry.compute.gfql.cypher.lowering_expressions import (
    _is_zoned_iso_temporal_comparison,
    _parse_row_expr,
    _resolve_literal,
    _row_expr_arg,
    _row_where_predicate_text,
    _validate_row_expr_scope,
)
from graphistry.compute.gfql.cypher.lowering_patterns import (
    _alias_target,
    _binding_row_aliases_for_match,
    _cartesian_node_only_patterns,
    _dynamic_property_entry_constraints,
    _lower_match_clause_with_alias_equalities,
    _merged_match_clause,
    _predicate_value,
    _query_has_shortest_path_patterns,
    _set_target_filter_dict,
    _target_filter_dict,
    lower_match_clause,
)
from graphistry.compute.gfql.cypher.lowering_types import LoweredCypherMatch
from graphistry.compute.gfql.cypher.parser import _mask_quoted_backticked_and_commented_for_scan
from graphistry.compute.gfql.cypher.pattern_where_properties import (
    where_pattern_property_columns as _where_pattern_property_columns,
)
from graphistry.compute.gfql.cypher.shortest_path_aliases import _shortest_path_alias_specs
from graphistry.compute.gfql.cypher.shortest_path_guards import (
    reject_shortest_path_alias_references_after_follow_on_match,
)
from graphistry.compute.gfql.cypher.where_membership import peel_literal_membership_where
from graphistry.compute.gfql.expr_parser import (
    BinaryOp,
    ExprNode,
    FunctionCall,
    Identifier,
    Literal as ExprLiteral,
)
from graphistry.compute.gfql.same_path_types import (
    WhereComparison,
    col,
    compare,
    where_to_row_expr,
)
from graphistry.compute.predicates.ASTPredicate import ASTPredicate
from graphistry.compute.predicates.comparison import eq
from graphistry.compute.predicates.logical import all_of


_SEARCH_ANY_CALL_RE = re.compile(
    r"\bsearchAny\s*\(\s*([A-Za-z_]\w*)\s*,\s*"
    r"('(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\")"
    r"\s*(?:,\s*\{([^{}]*)\})?\s*\)",
    re.IGNORECASE,
)


_SEARCH_ANY_OPT_KEYS = {"casesensitive": "case_sensitive", "regex": "regex", "columns": "columns"}


_SEARCH_ANY_COLUMNS_RE = re.compile(
    r"^\[\s*(?:'[^']*'|\"[^\"]*\")(?:\s*,\s*(?:'[^']*'|\"[^\"]*\"))*\s*\]$")


_SEARCH_ANY_COL_ITEM_RE = re.compile(r"'([^']*)'|\"([^\"]*)\"")


def _parse_search_any_opts(opts_text: str, *, line: int, column: int) -> Dict[str, Any]:
    """Parse searchAny's option map literal — strict: unknown keys error listing the
    valid ones (persona pass: predictable options beat silent typo-tolerance)."""
    out: Dict[str, Any] = {}
    if not opts_text.strip():
        return out
    depth = 0
    parts: List[str] = []
    cur = ""
    for ch in opts_text:
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    for part in parts:
        m = re.match(r"\s*([A-Za-z_]\w*)\s*:\s*(.+?)\s*$", part)
        key = m.group(1) if m else part.strip()
        canon = _SEARCH_ANY_OPT_KEYS.get(key.lower()) if m else None
        if m is None or canon is None:
            raise _unsupported(
                f"searchAny got an unsupported option {key!r}",
                field="where",
                value=opts_text,
                line=line,
                column=column,
            )
        val_text = m.group(2)
        if canon in ("case_sensitive", "regex"):
            low = val_text.lower()
            if low not in ("true", "false"):
                raise _unsupported(
                    f"searchAny option {key!r} must be true or false",
                    field="where", value=val_text, line=line, column=column,
                )
            out[canon] = low == "true"
        else:
            if not _SEARCH_ANY_COLUMNS_RE.match(val_text):
                raise _unsupported(
                    "searchAny option 'columns' must be a list of string literals",
                    field="where", value=val_text, line=line, column=column,
                )
            out[canon] = [a or b for a, b in _SEARCH_ANY_COL_ITEM_RE.findall(val_text)]
    return out


def _lift_search_any_from_row_where(
    expr: ExpressionText,
    *,
    alias_targets: Mapping[str, ASTObject],
    existing_cols: AbstractSet[str],
) -> Tuple[str, List[ASTCall]]:
    """viz-filter L2-b: rewrite each ``searchAny(alias, 'term'[, {opts}])`` in the
    WHERE row-expression into a fresh boolean MARKER column + a ``search_any`` row
    pre-filter (exactly the pattern-predicate marker mechanism), so the remaining
    boolean expression composes through AND/OR/NOT unchanged.

    Matches are found against a literal/comment-masked copy of the text so a
    ``searchAny(...)`` occurring INSIDE a string literal is data, not a call
    (wave-1 B1: the bare ``.sub`` rewrote literal contents — silent wrong answer)."""
    calls: List[ASTCall] = []
    used: set = set(existing_cols)

    def _sub(m: "re.Match[str]") -> str:
        alias, term_lit, opts_text = m.group(1), m.group(2), m.group(3) or ""
        if alias not in alias_targets:
            raise _unsupported(
                f"searchAny references alias {alias!r} not bound in the active MATCH scope",
                field="where", value=alias,
                line=expr.span.line, column=expr.span.column,
            )
        term = term_lit[1:-1].replace("\\'", "'").replace('\\"', '"')
        opts = _parse_search_any_opts(
            opts_text, line=expr.span.line, column=expr.span.column)
        base = f"__gfql_search_any_{expr.span.line}_{expr.span.column}_{len(calls)}__"
        out_col = _fresh_temp_name(used, base)
        used.add(out_col)
        calls.append(search_any(alias=alias, term=term, out_col=out_col, **opts))
        return out_col

    masked = _mask_quoted_backticked_and_commented_for_scan(expr.text)
    parts: List[str] = []
    last = 0
    pos = 0
    while True:
        m = _SEARCH_ANY_CALL_RE.search(expr.text, pos)
        if m is None:
            break
        if masked[m.start()] != expr.text[m.start()]:
            # starts inside a string literal / comment: data, not a call — resume
            # just past the START (not the end: an in-literal pseudo-match can span
            # across quotes and swallow a real call inside its span; wave-2 S1)
            pos = m.start() + 1
            continue
        parts.append(expr.text[last:m.start()])
        parts.append(_sub(m))
        last = m.end()
        pos = m.end()
    parts.append(expr.text[last:])
    new_text = "".join(parts)
    # Anything still spelled searchAny( outside literals is a form the lift can't
    # parse (e.g. a $param term — the persona-pass signature is literal-only): fail
    # loudly here instead of leaking an unknown function downstream (wave-1 I5).
    masked_new = _mask_quoted_backticked_and_commented_for_scan(new_text)
    if re.search(r"\bsearchAny\s*\(", masked_new, re.IGNORECASE):
        raise _unsupported(
            "searchAny requires a string-literal term and literal options, e.g. "
            "searchAny(n, 'term', {caseSensitive: false}) — parameters ($p) and "
            "expressions are not supported",
            field="where", value=expr.text,
            line=expr.span.line, column=expr.span.column,
        )
    return new_text, calls


def _append_shortest_path_plain_match_filter(
    row_steps: List[ASTObject],
    *,
    query: CypherQuery,
    params: Optional[Mapping[str, Any]],  # hygiene-ok: explicit-any -- Cypher params mapping, module-wide idiom
    binding_rows_active: bool,
) -> None:
    """openCypher: a PLAIN-MATCH shortestPath with no path drops the row; only
    OPTIONAL MATCH null-extends. The SP binding runtime left-joins (per-pair
    null hops), so plain MATCH filters null-hop rows out here."""
    if not binding_rows_active or not _query_has_shortest_path_patterns(query):
        return
    if any(clause.optional for clause in query.matches):
        return
    for spec in _shortest_path_alias_specs(query).values():
        if spec.end_alias is None:
            continue
        expr_text = f"{spec.end_alias}.{spec.hop_column} IS NOT NULL"
        row_steps.append(
            where_rows(
                expr=_row_expr_arg(
                    ExpressionText(text=expr_text, span=query.return_.span),
                    params=params,
                    alias_targets={},
                    field="where",
                )
            )
        )


def _append_match_row_where(
    row_steps: List[ASTObject],
    *,
    lowered: LoweredCypherMatch,
    alias_targets: Mapping[str, ASTObject],
    active_alias: Optional[str],
    allowed_match_aliases: Optional[AbstractSet[str]],
    params: Optional[Mapping[str, Any]],
) -> None:
    if lowered.row_pre_filters:
        row_steps.extend(lowered.row_pre_filters)
    if allowed_match_aliases is not None:
        row_steps.extend(where_rows(expr=where_to_row_expr(clause)) for clause in lowered.where)
    expr = lowered.row_where
    if expr is None:
        return
    _validate_row_expr_scope(
        expr.text,
        alias_targets=alias_targets,
        active_match_alias=active_alias,
        allowed_match_aliases=allowed_match_aliases,
        unwind_aliases=set(),
        params=params,
        field="where",
        line=expr.span.line,
        column=expr.span.column,
    )
    row_steps.append(
        where_rows(
            expr=_row_expr_arg(
                expr,
                params=params,
                alias_targets=alias_targets,
                field="where",
            )
        )
    )


def _apply_literal_where(
    targets: Dict[str, ASTObject],
    *,
    left: PropertyRef,
    op: str,
    right: Optional[CypherLiteral],
    params: Optional[Mapping[str, Any]],
    ) -> None:
    if left.alias not in targets:
        raise GFQLValidationError(
            ErrorCode.E108,
            f"Unknown Cypher alias '{left.alias}' in WHERE clause",
            field="where.left.alias",
            value=left.alias,
            suggestion="Reference an alias declared in the MATCH pattern.",
            line=left.span.line,
            column=left.span.column,
            language="cypher",
        )
    target = targets[left.alias]
    filter_dict = dict(_target_filter_dict(target) or {})
    resolved = None if right is None else _resolve_literal(
        right,
        params=params,
        field=f"where.{left.alias}.{left.property}",
    )
    new_filter = _predicate_value(op, resolved)
    existing_filter = filter_dict.get(left.property)
    if existing_filter is None or left.property not in filter_dict:
        filter_dict[left.property] = new_filter
    else:
        filter_dict[left.property] = _merge_filter_predicates(
            existing_filter,
            new_filter,
            field=f"where.{left.alias}.{left.property}",
            line=left.span.line,
            column=left.span.column,
        )
    _set_target_filter_dict(target, filter_dict)


def _as_ast_predicate(value: Any) -> Any:
    if isinstance(value, ASTPredicate):
        return value
    if value is None:
        return None
    return eq(value)


def _merge_filter_predicates(existing: Any, new: Any, *, field: str, line: int, column: int) -> Any:
    existing_predicate = _as_ast_predicate(existing)
    new_predicate = _as_ast_predicate(new)
    if existing_predicate is None or new_predicate is None:
        raise GFQLValidationError(
            ErrorCode.E108,
            "Duplicate null-equality filtering on the same property is not supported in the local Cypher compiler",
            field=field,
            value=None,
            suggestion="Rewrite the filter using IS NULL / IS NOT NULL or avoid repeated null equality on the same property.",
            line=line,
            column=column,
            language="cypher",
        )
    return all_of(existing_predicate, new_predicate)


def _apply_label_where(
    targets: Dict[str, ASTObject],
    *,
    left: LabelRef,
) -> None:
    if left.alias not in targets:
        raise GFQLValidationError(
            ErrorCode.E108,
            f"Unknown Cypher alias '{left.alias}' in WHERE clause",
            field="where.left.alias",
            value=left.alias,
            suggestion="Reference an alias declared in the MATCH pattern.",
            line=left.span.line,
            column=left.span.column,
            language="cypher",
        )

    target = targets[left.alias]
    if not isinstance(target, ASTNode):
        raise _unsupported(
            "Cypher label predicates in WHERE currently support node aliases only",
            field="where",
            value=left.alias,
            line=left.span.line,
            column=left.span.column,
        )

    filter_dict = dict(target.filter_dict or {})
    for label in left.labels:
        filter_dict[f"label__{label}"] = True
    target.filter_dict = filter_dict


def _where_clause_expr_text(where: WhereClause) -> Optional[ExpressionText]:
    """Synthesize an ``ExpressionText`` from ``where.expr_tree`` for callers
    that historically read ``where.expr``.

    Used by the #1213 sub-PR C reader migration so that ExpressionText-shaped
    consumers (rewrite helpers, error reporters, downstream filter pipelines)
    can continue to receive an ``ExpressionText`` while the source-of-truth
    moves to ``WhereClause.expr_tree``.  Uses ``where.span`` (which equals
    the original ``where.expr.span`` for parser-produced WhereClauses, both
    derived from the same ``_span_from_meta(meta)`` of the
    ``generic_where_clause`` rule) to preserve error-position semantics.
    """
    if where.expr_tree is not None:
        return ExpressionText(text=boolean_expr_to_text(where.expr_tree), span=where.span)

    # Structured-predicate WHERE clauses can still require downstream rewrite
    # (for example, multi-alias re-entry secondary carry demotion).  Synthesize
    # equivalent row-expression text when all predicates are row-renderable.
    if where.predicates:
        predicate_texts: List[str] = []
        for predicate in where.predicates:
            if not isinstance(predicate, WherePredicate):
                return None
            row_text = _row_where_predicate_text(predicate)
            if row_text is None:
                return None
            predicate_texts.append(row_text)
        if predicate_texts:
            return ExpressionText(text=" and ".join(predicate_texts), span=where.span)
    return None


def _rewrite_where_clause_and_resync(
    where: WhereClause,
    rewrite: Callable[[ExpressionText, str], ExpressionText],
    field: str = "where",
) -> WhereClause:
    """Rewrite the WHERE expression and resynchronize ``expr_tree`` to match
    the rewritten text via single-atom synthesis (#1213 sub-PR C, Option B).

    Caveat: collapses any boolean structure in ``expr_tree`` to a single atom
    carrying the rewritten text.  Acceptable for current consumers (the
    binder's ``boolean_expr_to_text`` round-trips a single-atom tree to its
    ``atom_text``, identical to the legacy text path).

    Fixes the latent staleness bug present on master post-#1214: the prior
    pattern ``replace(where, expr=rewrite(where.expr, field))`` left
    ``expr_tree`` pointing at the pre-rewrite text.  Sub-PR D+E dropped the
    ``expr`` field; only ``expr_tree`` survives.
    """
    synthesized = _where_clause_expr_text(where)
    if synthesized is None:
        return where
    rewritten = rewrite(synthesized, field)
    new_tree = BooleanExpr(
        op="atom",
        span=rewritten.span,
        atom_text=rewritten.text,
        atom_span=rewritten.span,
    )
    rewritten_where = replace(where, expr_tree=new_tree)
    if where.expr_tree is None and where.predicates:
        rewritten_where = replace(rewritten_where, predicates=())
    return rewritten_where


def _extract_relationship_type_where(
    expr: ExpressionText,
    *,
    alias_targets: Mapping[str, ASTObject],
    params: Optional[Mapping[str, Any]],
) -> Optional[Tuple[PropertyRef, Literal["==", "!="], CypherLiteral]]:
    from graphistry.compute.gfql.cypher import projection_planning as _projection

    node = _parse_row_expr(
        expr.text,
        params=params,
        alias_targets=alias_targets,
        field="where",
        line=expr.span.line,
        column=expr.span.column,
    )
    if not isinstance(node, BinaryOp) or node.op not in {"=", "!="}:
        return None

    def _relationship_alias(node_in: ExprNode) -> Optional[str]:
        if not isinstance(node_in, FunctionCall) or node_in.name != "type" or len(node_in.args) != 1:
            return None
        arg = node_in.args[0]
        if not isinstance(arg, Identifier):
            return None
        alias_name, prop = _projection._split_qualified_name(arg.name, line=expr.span.line, column=expr.span.column)
        if prop is not None:
            return None
        if not isinstance(alias_targets.get(alias_name), ASTEdge):
            return None
        return alias_name

    left_alias = _relationship_alias(node.left)
    right_alias = _relationship_alias(node.right)
    op = cast(Literal["==", "!="], "==" if node.op == "=" else "!=")
    if left_alias is not None and isinstance(node.right, ExprLiteral) and isinstance(node.right.value, str):
        return PropertyRef(alias=left_alias, property="type", span=expr.span), op, node.right.value
    if right_alias is not None and isinstance(node.left, ExprLiteral) and isinstance(node.left.value, str):
        return PropertyRef(alias=right_alias, property="type", span=expr.span), op, node.left.value
    return None


def _reject_unsupported_where_expr_forms(query: CypherQuery) -> None:
    if query.where is None or query.where.expr_tree is None:
        return
    expr_text = boolean_expr_to_text(query.where.expr_tree).strip()
    if _CYPHER_BARE_WHERE_GROUPED_ALIAS_RE.fullmatch(expr_text) is not None:
        raise _unsupported(
            "Cypher WHERE pattern predicates must include a relationship",
            field="where",
            value=expr_text,
            line=query.where.span.line,
            column=query.where.span.column,
        )


def _predicate_pattern_aliases(predicate: WherePatternPredicate) -> List[str]:
    aliases: List[str] = []
    seen: Set[str] = set()
    for element in predicate.pattern:
        alias = getattr(element, "variable", None)
        if alias is None:
            continue
        alias_name = cast(str, alias)
        if alias_name in seen:
            continue
        seen.add(alias_name)
        aliases.append(alias_name)
    return aliases


def _where_expr_tree_pattern_predicates(expr: BooleanExpr) -> List[WherePatternPredicate]:
    out: List[WherePatternPredicate] = []
    stack: List[BooleanExpr] = [expr]
    while stack:
        cur = stack.pop()
        if cur.op == "pattern":
            if cur.pattern is None:
                raise _unsupported(
                    "Cypher WHERE pattern predicates must include a relationship",
                    field="where",
                    value=cur.atom_text,
                    line=cur.span.line,
                    column=cur.span.column,
                )
            out.append(WherePatternPredicate(
                pattern=cur.pattern, span=cur.span, negated=False,
                pattern_origin=cur.pattern_origin, pattern_neq=cur.pattern_neq))
            continue
        if cur.left is not None:
            stack.append(cur.left)
        if cur.right is not None:
            stack.append(cur.right)
    return out


def _lower_pattern_predicate_to_row_marker(
    predicate: WherePatternPredicate,
    *,
    alias_targets: Mapping[str, ASTObject],
    params: Optional[Mapping[str, Any]],
    out_col: str,
    requested_property_columns: Optional[Mapping[str, Sequence[str]]] = None,
) -> ASTCall:
    if len(predicate.pattern) < 3:
        raise _unsupported(
            "Cypher WHERE pattern predicates must include a relationship",
            field="where",
            value=None,
            line=predicate.span.line,
            column=predicate.span.column,
        )

    predicate_aliases = _predicate_pattern_aliases(predicate)
    if not predicate_aliases:
        raise _unsupported(
            "Cypher WHERE pattern predicates currently require at least one shared bound alias",
            field="where",
            value=None,
            line=predicate.span.line,
            column=predicate.span.column,
        )

    introduced_aliases = sorted(alias for alias in predicate_aliases if alias not in alias_targets)
    if introduced_aliases and predicate.pattern_origin != "exists":
        # EXISTS { } subquery aliases are EXISTENTIALLY quantified (locals) — the
        # bindings table projects them away; bare pattern predicates keep the
        # conservative guard (viz-filter L1).
        raise _unsupported(
            "Cypher WHERE pattern predicates cannot introduce new aliases in this phase",
            field="where",
            value=introduced_aliases,
            line=predicate.span.line,
            column=predicate.span.column,
        )

    shared_aliases = [alias for alias in predicate_aliases if alias in alias_targets]
    if not shared_aliases:
        raise _unsupported(
            "Cypher WHERE pattern predicates currently require at least one shared bound alias",
            field="where",
            value=predicate_aliases,
            line=predicate.span.line,
            column=predicate.span.column,
        )

    pattern_clause = MatchClause(
        patterns=(predicate.pattern,),
        span=predicate.span,
        optional=False,
        pattern_aliases=(None,),
        pattern_alias_kinds=("pattern",),
    )
    pattern_ops = lower_match_clause(pattern_clause, params=params)
    return semi_apply_mark(
        binding_ops=serialize_binding_ops(pattern_ops),
        join_aliases=shared_aliases,
        out_col=out_col,
        neq=predicate.pattern_neq,
        requested_property_columns=requested_property_columns,
    )


def _rewrite_where_expr_patterns_to_markers(
    *,
    where: WhereClause,
    alias_targets: Mapping[str, ASTObject],
    params: Optional[Mapping[str, Any]],
    requested_property_columns: Optional[Mapping[str, Sequence[str]]] = None,
) -> Tuple[Optional[ExpressionText], List[ASTCall]]:
    if where.expr_tree is None:
        return None, []

    pattern_preds = _where_expr_tree_pattern_predicates(where.expr_tree)
    if not pattern_preds:
        return _where_clause_expr_text(where), []

    marker_ops: List[ASTCall] = []
    marker_counter = 0

    def _fresh_marker_col(span: SourceSpan) -> str:
        nonlocal marker_counter
        marker_counter += 1
        return (
            "__gfql_where_pattern_"
            f"{span.line}_{span.column}_{span.end_line}_{span.end_column}_{marker_counter}__"
        )

    def _rewrite(expr: BooleanExpr) -> BooleanExpr:
        if expr.op == "pattern":
            if expr.pattern is None:
                raise _unsupported(
                    "Cypher WHERE pattern predicates must include a relationship",
                    field="where",
                    value=expr.atom_text,
                    line=expr.span.line,
                    column=expr.span.column,
                )
            marker_col = _fresh_marker_col(expr.span)
            marker_ops.append(
                _lower_pattern_predicate_to_row_marker(
                    WherePatternPredicate(
                        pattern=expr.pattern, span=expr.span, negated=False,
                        pattern_origin=expr.pattern_origin, pattern_neq=expr.pattern_neq),
                    alias_targets=alias_targets,
                    params=params,
                    out_col=marker_col,
                    requested_property_columns=requested_property_columns,
                )
            )
            return BooleanExpr(
                op="atom",
                span=expr.span,
                atom_text=marker_col,
                atom_span=expr.atom_span or expr.span,
            )
        if expr.op in {"atom"}:
            return expr
        if expr.op == "not":
            return replace(expr, left=_rewrite(cast(BooleanExpr, expr.left)))
        if expr.op in {"and", "or", "xor"}:
            return replace(
                expr,
                left=_rewrite(cast(BooleanExpr, expr.left)),
                right=_rewrite(cast(BooleanExpr, expr.right)),
            )
        return expr

    rewritten = _rewrite(where.expr_tree)
    return ExpressionText(text=boolean_expr_to_text(rewritten), span=where.span), marker_ops


def _where_pattern_predicate_marker_col(
    span: SourceSpan,
    *,
    existing: Set[str],
) -> str:
    base = (
        "__gfql_where_pattern_"
        f"{span.line}_{span.column}_{span.end_line}_{span.end_column}__"
    )
    return _fresh_temp_name(existing, base)


def _lower_negated_pattern_predicate_to_row_filter(
    predicate: WherePatternPredicate,
    *,
    alias_targets: Mapping[str, ASTObject],
    params: Optional[Mapping[str, Any]],
    requested_property_columns: Optional[Mapping[str, Sequence[str]]] = None,
) -> ASTCall:
    if len(predicate.pattern) < 3:
        raise _unsupported(
            "Cypher WHERE pattern predicates must include a relationship",
            field="where",
            value=None,
            line=predicate.span.line,
            column=predicate.span.column,
        )

    predicate_aliases = _predicate_pattern_aliases(predicate)
    if not predicate_aliases:
        raise _unsupported(
            "Cypher WHERE NOT (pattern) currently requires at least one shared bound alias",
            field="where",
            value=None,
            line=predicate.span.line,
            column=predicate.span.column,
        )

    introduced_aliases = sorted(alias for alias in predicate_aliases if alias not in alias_targets)
    if introduced_aliases and predicate.pattern_origin != "exists":
        # EXISTS { } subquery aliases are EXISTENTIALLY quantified (locals) — the
        # bindings table projects them away; bare pattern predicates keep the
        # conservative guard (viz-filter L1).
        raise _unsupported(
            "Cypher WHERE pattern predicates cannot introduce new aliases in this phase",
            field="where",
            value=introduced_aliases,
            line=predicate.span.line,
            column=predicate.span.column,
        )

    shared_aliases = [alias for alias in predicate_aliases if alias in alias_targets]
    if not shared_aliases:
        raise _unsupported(
            "Cypher WHERE NOT (pattern) currently requires at least one shared bound alias",
            field="where",
            value=predicate_aliases,
            line=predicate.span.line,
            column=predicate.span.column,
        )

    pattern_clause = MatchClause(
        patterns=(predicate.pattern,),
        span=predicate.span,
        optional=False,
        pattern_aliases=(None,),
        pattern_alias_kinds=("pattern",),
    )
    pattern_ops = lower_match_clause(pattern_clause, params=params)
    return anti_semi_apply(
        binding_ops=serialize_binding_ops(pattern_ops),
        join_aliases=shared_aliases,
        neq=predicate.pattern_neq,
        requested_property_columns=requested_property_columns,
    )


def lower_match_query(
    query: CypherQuery,
    *,
    params: Optional[Mapping[str, Any]] = None,
    allow_cross_relationship_row_where: bool = True,
) -> LoweredCypherMatch:
    reject_shortest_path_alias_references_after_follow_on_match(query, params=params)

    normalizer = ASTNormalizer()
    query = normalizer.rewrite_shortest_path(query)
    _reject_unsupported_where_expr_forms(query)
    _reject_named_path_alias_references(query, params=params)
    _reject_with_rebind_onto_live_alias(query)
    merged_match = _merged_match_clause(query)
    if merged_match is None:
        raise _unsupported(
            "Cypher MATCH lowering requires a MATCH clause",
            field="match",
            value=None,
            line=query.return_.span.line,
            column=query.return_.span.column,
        )
    scope_boundaries = [match.span for match in query.matches] if len(query.matches) > 1 else []
    ops, duplicate_alias_where = _lower_match_clause_with_alias_equalities(
        merged_match, params=params, scope_boundaries=scope_boundaries
    )
    alias_targets = _alias_target(ops)
    where_out: List[WhereComparison] = list(duplicate_alias_where)
    dynamic_where_out, dynamic_row_where_predicates = _dynamic_property_entry_constraints(
        merged_match,
        alias_targets=alias_targets,
        params=params,
    )
    where_out.extend(dynamic_where_out)
    row_pre_filters: List[ASTCall] = []

    where_projection_expressions: List[Tuple[str, SourceSpan]] = []
    if query.return_ is not None:
        where_projection_expressions.extend((item.expression.text, item.expression.span) for item in query.return_.items)
    if query.order_by is not None:
        where_projection_expressions.extend((item.expression.text, item.expression.span) for item in query.order_by.items)
    requested_property_columns = (
        None if query.where is None else _where_pattern_property_columns(
            query.where, parse_row_expr=_parse_row_expr, alias_targets=alias_targets, params=params,
                                             extra_expressions=where_projection_expressions)
    )

    row_where: Optional[ExpressionText] = None
    row_where_predicates: List[str] = list(dynamic_row_where_predicates)
    if query.where is not None:
        if _cartesian_node_only_patterns(merged_match) is not None and query.where.expr_tree is not None:
            where_expr_upper = boolean_expr_to_text(query.where.expr_tree).upper()
            stack: List[BooleanExpr] = [query.where.expr_tree]
            while stack:
                cur = stack.pop()
                expr_left = cur.left
                expr_right = cur.right
                if cur.op in {"or", "xor"} and ((expr_left is not None and _where_expr_tree_pattern_predicates(expr_left)) or (expr_right is not None and _where_expr_tree_pattern_predicates(expr_right))):
                    raise _unsupported_at_span("Cypher WHERE pattern predicates mixed with OR/XOR are not yet supported for cartesian MATCH patterns", field="where", value=where_expr_upper, span=query.where.span)
                if expr_left is not None:
                    stack.append(expr_left)
                if expr_right is not None:
                    stack.append(expr_right)
        where_expr, where_pattern_row_filters = _rewrite_where_expr_patterns_to_markers(
            where=query.where,
            alias_targets=alias_targets,
            params=params,
            requested_property_columns=requested_property_columns,
        )
        row_pre_filters.extend(where_pattern_row_filters)
        marker_cols_in_use: Set[str] = {
            cast(str, op.params.get("out_col"))
            for op in row_pre_filters
            if isinstance(op.params.get("out_col"), str)
        }
        if where_expr is not None:
            where_expr = peel_literal_membership_where(where_expr, alias_targets=alias_targets, params=params)
        if where_expr is not None:
            type_where = _extract_relationship_type_where(
                where_expr,
                alias_targets=alias_targets,
                params=params,
            )
            if type_where is None:
                row_where = where_expr
            else:
                left, op, right = type_where
                _apply_literal_where(
                    alias_targets,
                    left=left,
                    op=op,
                    right=right,
                    params=params,
                )
        use_row_where = bool(_binding_row_aliases_for_match(query.match, alias_targets=alias_targets)) or (
            allow_cross_relationship_row_where and any(
                isinstance(predicate, WherePredicate) and isinstance(predicate.left, PropertyRef) and isinstance(predicate.right, PropertyRef)
                and all(isinstance(alias_targets.get(alias), ASTEdge) for alias in (predicate.left.alias, predicate.right.alias))
                for predicate in query.where.predicates
            )
        )
        for predicate in query.where.predicates:
            if isinstance(predicate, WherePatternPredicate):
                if predicate.negated:
                    row_pre_filters.append(
                        _lower_negated_pattern_predicate_to_row_filter(
                            predicate,
                            alias_targets=alias_targets,
                            params=params,
                        requested_property_columns=requested_property_columns,
                        )
                    )
                    continue
                marker_col = _where_pattern_predicate_marker_col(
                    predicate.span,
                    existing=marker_cols_in_use,
                )
                row_pre_filters.append(
                    _lower_pattern_predicate_to_row_marker(
                        predicate,
                        alias_targets=alias_targets,
                        params=params,
                        out_col=marker_col,
                        requested_property_columns=requested_property_columns,
                    )
                )
                row_where_predicates.append(marker_col)
                continue
            if isinstance(predicate.left, LabelRef):
                _apply_label_where(alias_targets, left=predicate.left)
                continue
            if isinstance(predicate.right, PropertyRef):
                if use_row_where:
                    row_predicate_expr = _row_where_predicate_text(predicate)
                    if row_predicate_expr is not None:
                        row_where_predicates.append(row_predicate_expr)
                        continue
                from graphistry.compute.gfql.same_path_types import SUPPORTED_WHERE_OPS as _SP_OPS
                if predicate.op not in _SP_OPS:
                    # The same-path WHERE carries comparisons only; anything else declines.
                    raise _unsupported(
                        f"Cypher cross-property '{predicate.op}' predicates between two aliases are not yet supported in the local compiler",
                        field="where",
                        value=predicate.op,
                        line=predicate.span.line,
                        column=predicate.span.column,
                    )
                where_out.append(
                    compare(
                        col(cast(PropertyRef, predicate.left).alias, cast(PropertyRef, predicate.left).property),
                        cast(Any, predicate.op),
                        col(predicate.right.alias, predicate.right.property),
                    )
                )
                continue
            if _is_zoned_iso_temporal_comparison(predicate, params=params):
                zoned_row_expr = _row_where_predicate_text(predicate, params=params)
                if zoned_row_expr is not None:
                    row_where_predicates.append(zoned_row_expr)
                    continue
            _apply_literal_where(
                alias_targets,
                left=cast(PropertyRef, predicate.left),
                op=predicate.op,
                right=cast(Optional[CypherLiteral], predicate.right),
                params=params,
            )
    if row_where_predicates:
        combined_expr = " and ".join(row_where_predicates)
        row_where = ExpressionText(
            text=combined_expr if row_where is None else f"({row_where.text}) and ({combined_expr})",
            span=query.where.span if query.where is not None else merged_match.span,
        )

    if row_where is not None:
        # viz-filter L2-b: lift searchAny(...) calls into search_any pre-filters +
        # marker columns HERE (assembly level, like the pattern-predicate markers),
        # so every LoweredCypherMatch consumer sees the lifted form.
        lifted_text, search_calls = _lift_search_any_from_row_where(
            row_where, alias_targets=alias_targets, existing_cols=frozenset())
        if search_calls:
            row_pre_filters.extend(search_calls)
            row_where = ExpressionText(text=lifted_text, span=row_where.span)

    return LoweredCypherMatch(
        query=ops,
        where=where_out,
        row_where=row_where,
        row_pre_filters=tuple(row_pre_filters),
    )
