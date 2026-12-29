from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, AbstractSet, Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import pandas as pd

from graphistry.compute.exceptions import ErrorCode, GFQLValidationError
from graphistry.compute.gfql.cypher._boolean_expr_text import boolean_expr_to_text
from graphistry.compute.gfql.cypher.ast import (
    BooleanExpr,
    CypherQuery,
    ExpressionText,
    LabelRef,
    LimitClause,
    MatchClause,
    ReturnClause,
    ReturnItem,
    WhereClause,
    WherePatternPredicate,
    WherePredicate,
)
from graphistry.compute.ast import ASTCall, ASTNode, ASTObject
from graphistry.compute.gfql.cypher.shortest_path_aliases import _ShortestPathAliasSpec
from graphistry.compute.gfql.expr_parser import GFQLExprParseError, collect_identifiers, parse_expr
from graphistry.compute.gfql.strictness import placeholder_row_scope

if TYPE_CHECKING:
    from graphistry.compute.chain import Chain


@dataclass(frozen=True)
class RequiredBindingsExistencePlan:
    """Backend-native existence check for the required MATCH bindings.

    ``chain`` is the full required input compiled alone as
    ``RETURN 1 AS n LIMIT 1``: it yields a row iff the required MATCH
    clauses together (including every WHERE, correlated filters
    included) produced an incoming binding for an OPTIONAL MATCH to
    null-extend. The check runs through normal chain execution on the
    query's engine -- no node columns are materialized into Python.
    """

    chain: "Chain"
    independent_nodes: Tuple[ASTNode, ...] = ()


def required_match_aliases(
    query: CypherQuery,
    clause_aliases: Callable[[MatchClause], Set[str]],
) -> Set[str]:
    """Aliases bound by non-optional MATCH clauses (the incoming
    bindings an OPTIONAL MATCH null-extends on a miss)."""
    out: Set[str] = set()
    for clause in query.matches:
        if not clause.optional:
            out.update(clause_aliases(clause))
    return out


def required_bindings_existence_query(query: CypherQuery) -> Optional[CypherQuery]:
    """The required MATCH clauses alone, as an existence query.

    Returns None when there is no required clause: the single incoming
    empty row always null-extends, so no check is needed.
    """
    required = tuple(clause for clause in query.matches if not clause.optional)
    if not required:
        return None
    # One merged clause: separate clauses lose correlated filters.
    wheres = [clause.where for clause in required if clause.where is not None]
    # Optional WHERE stays optional: it gates optional bindings only.
    merged_where: Optional[WhereClause] = None
    if wheres:
        expr_tree: Optional[BooleanExpr] = None
        for where in wheres:
            if where.expr_tree is None:
                continue
            expr_tree = (
                where.expr_tree
                if expr_tree is None
                else BooleanExpr(op="and", span=where.span, left=expr_tree, right=where.expr_tree)
            )
        merged_where = WhereClause(
            predicates=tuple(p for where in wheres for p in where.predicates),
            span=wheres[-1].span,
            expr_tree=expr_tree,
        )
    pattern_kinds = tuple(
        kind for clause in required for kind in clause.resolved_pattern_alias_kinds
    )
    merged = MatchClause(
        patterns=tuple(p for clause in required for p in clause.patterns),
        span=required[-1].span,
        optional=False,
        pattern_aliases=tuple(
            alias
            for clause in required
            for alias in (
                clause.pattern_aliases
                if len(clause.pattern_aliases) == len(clause.patterns)
                else (None,) * len(clause.patterns)
            )
        ),
        where=merged_where,
        pattern_alias_kinds=pattern_kinds,
    )
    span = query.return_.span
    return replace(
        query,
        matches=(merged,),
        where=merged_where,
        call=None,
        unwinds=(),
        with_stages=(),
        row_sequence=(),
        reentry_matches=(),
        reentry_wheres=(),
        reentry_unwinds=(),
        order_by=None,
        skip=None,
        limit=LimitClause(value=1, span=span),
        return_=ReturnClause(
            items=(
                ReturnItem(
                    expression=ExpressionText(text="1", span=span),
                    alias="n",
                    span=span,
                ),
            ),
            distinct=False,
            kind="return",
            span=span,
        ),
    )


def shortest_path_empty_result_seed_df(
    *,
    specs: Mapping[str, _ShortestPathAliasSpec],
    alias_targets: Mapping[str, ASTObject],
    required_aliases: AbstractSet[str],
) -> pd.DataFrame:
    row: Dict[str, Any] = {}
    for spec in specs.values():
        row[spec.hop_column] = pd.NA
        if spec.end_alias is not None:
            row[f"{spec.end_alias}.{spec.hop_column}"] = pd.NA
    for alias, target in alias_targets.items():
        if not isinstance(target, ASTNode):
            continue
        if target.filter_dict is None:
            continue
        # Optional-only aliases null-extend: their pattern literals must not leak into the row.
        for key, value in target.filter_dict.items():
            row[f"{alias}.{key}"] = value if alias in required_aliases else pd.NA
    return pd.DataFrame([row])


def shortest_path_empty_result_row_for_row_steps(
    *,
    row_steps: Sequence[ASTObject],
    specs: Mapping[str, _ShortestPathAliasSpec],
    alias_targets: Mapping[str, ASTObject],
    required_aliases: AbstractSet[str],
    graph_factory: Callable[[pd.DataFrame], Any],  # hygiene-ok: explicit-any -- synthetic row-graph stand-in from lowering
) -> Optional[Dict[str, Any]]:  # hygiene-ok: explicit-any -- heterogeneous projected row values
    from graphistry.compute.gfql.row.pipeline import execute_row_pipeline_call

    seed_df = shortest_path_empty_result_seed_df(
        specs=specs,
        alias_targets=alias_targets,
        required_aliases=required_aliases,
    )
    graph: Any = graph_factory(seed_df)
    start_idx = 0
    if (
        row_steps
        and isinstance(row_steps[0], ASTCall)
        and row_steps[0].function == "rows"
        and "binding_ops" in row_steps[0].params
    ):
        start_idx = 1
    with placeholder_row_scope():
        for step in row_steps[start_idx:]:
            if not isinstance(step, ASTCall):
                return None
            graph = execute_row_pipeline_call(graph, step.function, step.params)
    if graph._nodes is None or len(graph._nodes) == 0:
        return None
    return graph._nodes.iloc[0].to_dict()


def _expr_mentions_alias(expr_text: str, aliases: Set[str]) -> bool:
    try:
        identifiers = collect_identifiers(parse_expr(expr_text))
    except GFQLExprParseError:
        return False
    return any(
        identifier == alias or identifier.startswith(f"{alias}.")
        for identifier in identifiers
        for alias in aliases
    )


def reject_shortest_path_alias_references_after_follow_on_match(
    query: CypherQuery,
    *,
    params: Optional[Mapping[str, Any]],
) -> None:
    _ = params
    if len(query.matches) < 2:
        return

    alias_match_index: Dict[str, int] = {}
    for match_index, clause in enumerate(query.matches):
        pattern_aliases = clause.pattern_aliases or tuple(None for _ in clause.patterns)
        pattern_kinds = clause.resolved_pattern_alias_kinds
        for alias, kind in zip(pattern_aliases, pattern_kinds):
            if alias is not None and kind == "shortestPath":
                alias_match_index[alias] = match_index

    aliases = {
        alias for alias, match_index in alias_match_index.items()
        if match_index < len(query.matches) - 1
    }
    if not aliases:
        return

    def _check_expr(expr_text: str, *, field: str, line: int, column: int) -> None:
        if not _expr_mentions_alias(expr_text, aliases):
            return
        raise GFQLValidationError(
            ErrorCode.E108,
            "Cypher shortestPath() named path aliases cannot yet be projected or used after a follow-on MATCH",
            field=field,
            value=expr_text,
            suggestion="Use a subset currently supported by the local Cypher compiler.",
            line=line,
            column=column,
            language="cypher",
        )

    for clause in query.matches:
        if clause.where is not None and clause.where.expr_tree is not None:
            _check_expr(
                boolean_expr_to_text(clause.where.expr_tree),
                field="where",
                line=clause.where.span.line,
                column=clause.where.span.column,
            )
    if query.where is not None and query.where.expr_tree is not None:
        _check_expr(
            boolean_expr_to_text(query.where.expr_tree),
            field="where",
            line=query.where.span.line,
            column=query.where.span.column,
        )
    for stage in query.with_stages:
        for projection_item in stage.clause.items:
            _check_expr(
                projection_item.expression.text,
                field=stage.clause.kind,
                line=projection_item.span.line,
                column=projection_item.span.column,
            )
        if stage.where is not None:
            _check_expr(
                stage.where.text,
                field="with.where",
                line=stage.where.span.line,
                column=stage.where.span.column,
            )
        if stage.order_by is not None:
            for order_item in stage.order_by.items:
                _check_expr(
                    order_item.expression.text,
                    field="order_by",
                    line=order_item.span.line,
                    column=order_item.span.column,
                )
    for return_item in query.return_.items:
        _check_expr(
            return_item.expression.text,
            field=query.return_.kind,
            line=return_item.span.line,
            column=return_item.span.column,
        )
    if query.order_by is not None:
        for order_item in query.order_by.items:
            _check_expr(
                order_item.expression.text,
                field="order_by",
                line=order_item.span.line,
                column=order_item.span.column,
            )


def _boolean_expr_has_pattern(expr: BooleanExpr) -> bool:
    stack: List[BooleanExpr] = [expr]
    while stack:
        cur = stack.pop()
        if cur.pattern is not None:
            return True
        if cur.left is not None:
            stack.append(cur.left)
        if cur.right is not None:
            stack.append(cur.right)
    return False


def _required_where_supported_for_row_filter(where: WhereClause) -> bool:
    if where.expr_tree is not None:
        return not _boolean_expr_has_pattern(where.expr_tree)
    for predicate in where.predicates:
        if isinstance(predicate, WherePatternPredicate) or isinstance(predicate.left, LabelRef):
            return False
    return True


def optional_shortest_path_required_where_expr(
    query: CypherQuery,
    render_predicate: Callable[[WherePredicate], Optional[str]],
) -> Optional[ExpressionText]:
    """Combine non-optional MATCH WHERE clauses into one row-filter expression."""
    wheres = [clause.where for clause in query.matches if not clause.optional and clause.where is not None]
    if not wheres:
        return None
    parts: List[str] = []
    for where in wheres:
        if where.expr_tree is not None:
            if _boolean_expr_has_pattern(where.expr_tree):
                return None
            text = boolean_expr_to_text(where.expr_tree).strip()
            if text:
                parts.append(text)
            continue
        for predicate in where.predicates:
            if isinstance(predicate, WherePatternPredicate):
                return None
            rendered = render_predicate(predicate)
            if rendered is None:
                return None
            parts.append(rendered)
    if not parts:
        return None
    combined = parts[0] if len(parts) == 1 else " and ".join(f"({p})" for p in parts)
    return ExpressionText(text=combined, span=wheres[-1].span)


def optional_shortest_path_where_hop_columns(
    query: CypherQuery,
    clause_aliases: Callable[[MatchClause], Set[str]],
    shortest_path_specs: Callable[[CypherQuery], Dict[str, _ShortestPathAliasSpec]],
) -> Tuple[str, ...]:
    """Hop columns to null-extend instead of filtering rows when an OPTIONAL MATCH
    shortestPath carries a WHERE over already-bound required endpoints."""
    required = [clause for clause in query.matches if not clause.optional]
    if not required:
        return ()
    if any(clause.where is not None and not _required_where_supported_for_row_filter(clause.where) for clause in required):
        return ()
    optional_sp_with_where = [
        clause
        for clause in query.matches
        if clause.optional
        and clause.where is not None
        and "shortestPath" in clause.resolved_pattern_alias_kinds
    ]
    if len(optional_sp_with_where) != 1:
        return ()
    opt_clause = optional_sp_with_where[0]
    opt_where = opt_clause.where
    if opt_where is None or query.where is None or query.where.span != opt_where.span:
        return ()
    if any(kind != "shortestPath" for kind in opt_clause.resolved_pattern_alias_kinds):
        return ()
    required_aliases = required_match_aliases(query, clause_aliases)
    specs = shortest_path_specs(query)
    opt_aliases = {
        alias
        for alias, kind in zip(
            opt_clause.pattern_aliases or tuple(None for _ in opt_clause.patterns),
            opt_clause.resolved_pattern_alias_kinds,
        )
        if alias is not None and kind == "shortestPath"
    }
    cols: List[str] = []
    for alias in sorted(opt_aliases):
        spec = specs.get(alias)
        if (
            spec is None
            or spec.start_alias is None
            or spec.end_alias is None
            or spec.start_alias not in required_aliases
            or spec.end_alias not in required_aliases
        ):
            return ()
        cols.append(f"{spec.end_alias}.{spec.hop_column}")
    return tuple(cols)


def append_shortest_path_where_step(
    row_steps: List[ASTObject],
    *,
    expr: ExpressionText,
    optional_sp_hop_columns: Tuple[str, ...],
    render_expr: Callable[[ExpressionText], object],
    with_fn: Callable[..., ASTObject],
    where_rows_fn: Callable[..., ASTObject],
    required_where_expr: Optional[ExpressionText] = None,
    validate_scope: Optional[Callable[[ExpressionText], None]] = None,
) -> None:
    """Append required WHERE row filter (if any) plus null-extending with_() for OPTIONAL shortestPath WHERE."""
    if optional_sp_hop_columns:
        if required_where_expr is not None:
            if validate_scope is not None:
                validate_scope(required_where_expr)
            row_steps.append(where_rows_fn(expr=render_expr(required_where_expr)))
        row_steps.append(
            with_fn(
                [
                    (
                        col,
                        render_expr(
                            ExpressionText(
                                text=f"CASE WHEN ({expr.text}) THEN {col} ELSE NULL END",
                                span=expr.span,
                            )
                        ),
                    )
                    for col in optional_sp_hop_columns
                ],
                extend=True,
            )
        )
        return
    row_steps.append(where_rows_fn(expr=render_expr(expr)))


def append_shortest_path_plain_match_filter(
    row_steps: List[ASTObject],
    *,
    query: CypherQuery,
    binding_rows_active: bool,
    has_shortest_path: Callable[[CypherQuery], bool],
    shortest_path_specs: Callable[[CypherQuery], Dict[str, _ShortestPathAliasSpec]],
    render_expr: Callable[[ExpressionText], object],
    where_rows_fn: Callable[..., ASTObject],
) -> None:
    """openCypher: a PLAIN-MATCH shortestPath with no path drops the row; only
    OPTIONAL MATCH null-extends."""
    if not binding_rows_active or not has_shortest_path(query):
        return
    if any(clause.optional for clause in query.matches):
        return
    for spec in shortest_path_specs(query).values():
        if spec.end_alias is None:
            continue
        expr_text = f"{spec.end_alias}.{spec.hop_column} IS NOT NULL"
        row_steps.append(where_rows_fn(expr=render_expr(ExpressionText(text=expr_text, span=query.return_.span))))

