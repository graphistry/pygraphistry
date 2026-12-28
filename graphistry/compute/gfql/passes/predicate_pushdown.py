"""Predicate pushdown logical pass.

Rewrites ``Filter(input=PatternMatch(...))`` by moving safe predicate
conjuncts into ``PatternMatch.predicates`` while preserving optional-arm
null-extension semantics.
"""
from __future__ import annotations

import re
from dataclasses import replace
from typing import Any, FrozenSet, List, Optional, Sequence, Tuple, cast

from graphistry.compute.gfql.ir.compilation import PlanContext
from graphistry.compute.gfql.ir.logical_plan import CHILD_SLOTS, Filter, LogicalPlan, PatternMatch
from graphistry.compute.gfql.ir.pushdown_safety import is_null_rejecting, with_barrier_blocks_pushdown
from graphistry.compute.gfql.ir.bound_ir import ScopeFrame
from graphistry.compute.gfql.ir.types import BoundPredicate
from graphistry.compute.gfql.passes.manager import LogicalPass, PassResult


class PredicatePushdownPass(LogicalPass):
    """Push safe filter predicates into PatternMatch operators."""

    name = "predicate_pushdown"

    def run(self, plan: LogicalPlan, ctx: PlanContext) -> PassResult:
        rewritten, pushed, residual = _rewrite_tree(
            plan,
            scope_stack=ctx.scope_stack,
        )
        return PassResult(
            plan=rewritten,
            metadata={
                "pushed_predicates": pushed,
                "residual_predicates": residual,
            },
            changed=pushed > 0,
        )


# the words that decide whether a top-level AND splits the expression; not a property, label or longer name
_PRECEDENCE_WORD = re.compile(r"(?<![\w.$:`])(CASE|END|XOR|OR)(?![\w.`:])", re.IGNORECASE)


def split_top_level_and_conjuncts(expr: str) -> Tuple[str, ...]:
    """Split *expr* on whitespace-bounded top-level ``AND``.

    This routine is quote-aware (single, double, backtick), tracks
    bracket depth for ``()`` / ``[]`` / ``{}``, and preserves nested
    boolean groups and ``CASE ... END`` as opaque text.  AND binds tighter
    than OR and XOR, so with either at top level the whole expression is
    the one term.  Returns ``()`` for malformed chains
    (leading/trailing/consecutive AND) so callers can conservatively
    skip splitting.

    #1226 retirement note: this is the in-module replacement for the
    removed ``graphistry.compute.gfql.expr_split`` helper.
    """
    terms: list[str] = []
    term_start = 0
    paren_depth = 0
    bracket_depth = 0
    brace_depth = 0
    case_depth = 0
    string_quote: Optional[str] = None
    in_backtick = False
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if string_quote is not None:
            if ch == "\\":
                i += 2
                continue
            if ch == string_quote:
                string_quote = None
            i += 1
            continue
        if in_backtick:
            if ch == "`":
                in_backtick = False
            i += 1
            continue
        if ch in {"'", '"'}:
            string_quote = ch
            i += 1
            continue
        if ch == "`":
            in_backtick = True
            i += 1
            continue
        if ch == "(":
            paren_depth += 1
            i += 1
            continue
        if ch == ")":
            paren_depth = max(0, paren_depth - 1)
            i += 1
            continue
        if ch == "[":
            bracket_depth += 1
            i += 1
            continue
        if ch == "]":
            bracket_depth = max(0, bracket_depth - 1)
            i += 1
            continue
        if ch == "{":
            brace_depth += 1
            i += 1
            continue
        if ch == "}":
            brace_depth = max(0, brace_depth - 1)
            i += 1
            continue
        top_level = paren_depth == 0 and bracket_depth == 0 and brace_depth == 0
        word = _PRECEDENCE_WORD.match(expr, i) if top_level else None
        if word is not None:
            keyword = word.group(1).upper()
            if keyword == "CASE":
                case_depth += 1
            elif keyword == "END":
                case_depth = max(0, case_depth - 1)
            elif case_depth == 0:
                return (expr.strip(),)
            i = word.end()
            continue
        if (
            top_level
            and case_depth == 0
            and expr[i:i + 3].upper() == "AND"
            and (i == 0 or expr[i - 1].isspace())
            and (i + 3 == n or expr[i + 3].isspace())
        ):
            term = expr[term_start:i].strip()
            if term == "":
                return ()
            terms.append(term)
            i += 3
            while i < n and expr[i].isspace():
                i += 1
            term_start = i
            continue
        i += 1
    if case_depth:
        return (expr.strip(),)
    tail = expr[term_start:].strip()
    if tail == "":
        return ()
    terms.append(tail)
    return tuple(terms)


def _rewrite_tree(
    plan: LogicalPlan,
    *,
    scope_stack: Sequence[ScopeFrame] = (),
) -> Tuple[LogicalPlan, int, int]:
    pushed = 0
    residual = 0
    children_updates = {}
    for slot in CHILD_SLOTS:
        child = getattr(plan, slot, None)
        if isinstance(child, LogicalPlan):
            rewritten_child, child_pushed, child_residual = _rewrite_tree(
                child,
                scope_stack=scope_stack,
            )
            pushed += child_pushed
            residual += child_residual
            if rewritten_child is not child:
                children_updates[slot] = rewritten_child

    current = (
        cast(LogicalPlan, replace(cast(Any, plan), **children_updates))
        if children_updates
        else plan
    )
    if isinstance(current, Filter) and isinstance(current.input, PatternMatch):
        rewritten_filter, local_pushed, local_residual = _push_filter_into_pattern(
            current,
            scope_stack=scope_stack,
        )
        return rewritten_filter, pushed + local_pushed, residual + local_residual

    return current, pushed, residual


def _push_filter_into_pattern(
    filter_op: Filter,
    *,
    scope_stack: Sequence[ScopeFrame] = (),
) -> Tuple[LogicalPlan, int, int]:
    assert isinstance(filter_op.input, PatternMatch)
    pattern = cast(PatternMatch, filter_op.input)
    conjuncts = _split_conjuncts(filter_op.predicate)
    if not conjuncts:
        return filter_op, 0, 1

    null_extended_aliases = _optional_arm_aliases(pattern)
    candidate_aliases = frozenset(pattern.output_schema.columns.keys())
    pushable: List[BoundPredicate] = []
    kept: List[BoundPredicate] = []

    for conjunct in conjuncts:
        analysis_predicate = BoundPredicate(
            expression=conjunct.expression,
            references=_predicate_refs_for_analysis(conjunct, candidate_aliases),
        )
        if with_barrier_blocks_pushdown(scope_stack, analysis_predicate.references):
            kept.append(conjunct)
            continue
        if pattern.optional and is_null_rejecting(analysis_predicate, null_extended_aliases):
            kept.append(conjunct)
            continue
        pushable.append(conjunct)

    if not pushable:
        return filter_op, 0, len(kept)

    pushed_pattern = cast(
        PatternMatch,
        replace(pattern, predicates=[*pattern.predicates, *pushable]),
    )
    if not kept:
        return pushed_pattern, len(pushable), 0

    residual_predicate = _combine_conjuncts(kept)
    return replace(filter_op, input=pushed_pattern, predicate=residual_predicate), len(pushable), len(kept)


def _optional_arm_aliases(pattern: PatternMatch) -> FrozenSet[str]:
    """Approximate aliases introduced by this optional arm."""
    pattern_aliases = frozenset(pattern.output_schema.columns.keys())
    input_aliases = (
        frozenset(pattern.input.output_schema.columns.keys())
        if pattern.input is not None
        else frozenset()
    )
    return pattern_aliases - input_aliases


def _split_conjuncts(predicate: BoundPredicate) -> List[BoundPredicate]:
    """Split ``A AND B`` into top-level conjunct predicates.

    AND-only — splitting an OR here would be silently wrong because
    ``_combine_conjuncts`` (below) AND-joins residuals.  See
    ``split_top_level_and_conjuncts`` docstring for the full rationale.
    """
    expression = predicate.expression.strip()
    if not expression:
        return []
    parts = split_top_level_and_conjuncts(expression)
    if len(parts) <= 1:
        return [predicate]
    return [
        BoundPredicate(expression=part, references=_refs_for_segment(part, predicate.references))
        for part in parts
    ]


def _combine_conjuncts(predicates: List[BoundPredicate]) -> BoundPredicate:
    expression = " AND ".join(pred.expression.strip() for pred in predicates if pred.expression.strip())
    refs = frozenset().union(*(pred.references for pred in predicates))
    return BoundPredicate(expression=expression, references=refs)


def _refs_for_segment(segment: str, original_refs: FrozenSet[str]) -> FrozenSet[str]:
    detected = {
        alias
        for alias in original_refs
        if re.search(rf"\b{re.escape(alias)}\b", segment)
    }
    if detected:
        return frozenset(detected)
    # Conservative fallback for uncommon expressions where alias extraction fails.
    return original_refs


def _predicate_refs_for_analysis(
    predicate: BoundPredicate,
    candidate_aliases: FrozenSet[str],
) -> FrozenSet[str]:
    return (
        predicate.references
        if predicate.references
        else _infer_refs(predicate.expression, candidate_aliases)
    )


def _infer_refs(expression: str, candidate_aliases: FrozenSet[str]) -> FrozenSet[str]:
    dotted_refs = {
        alias
        for alias in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\.", expression)
        if alias in candidate_aliases
    }
    ast_alias_refs = {
        alias
        for alias in re.findall(r"alias='([A-Za-z_][A-Za-z0-9_]*)'", expression)
        if alias in candidate_aliases
    }
    bare_refs = {
        alias
        for alias in candidate_aliases
        if re.search(rf"\b{re.escape(alias)}\b", expression)
    }
    return frozenset(dotted_refs | ast_alias_refs | bare_refs)
