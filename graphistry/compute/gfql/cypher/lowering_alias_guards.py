"""Rejections for unsupported alias, path and variable-length references."""
from __future__ import annotations

from typing import Any, Callable, Dict, Mapping, Optional, Set, cast

from graphistry.compute.ast import ASTEdge, ASTNode, ASTObject
from graphistry.compute.exceptions import ErrorCode, GFQLValidationError
from graphistry.compute.gfql.cypher._boolean_expr_text import boolean_expr_to_text
from graphistry.compute.gfql.cypher.ast import CypherQuery, RelationshipPattern, ReturnClause
from graphistry.compute.gfql.cypher.lowering_common import _unsupported
from graphistry.compute.gfql.cypher.lowering_expressions import _expr_match_aliases
from graphistry.compute.gfql.cypher.shortest_path_aliases import (
    _is_variable_length_relationship_pattern,
)


def _variable_length_relationship_aliases(
    alias_targets: Mapping[str, ASTObject],
) -> Set[str]:
    out: Set[str] = set()
    for alias, target in alias_targets.items():
        if not isinstance(target, ASTEdge):
            continue
        if target.min_hops is not None or target.max_hops is not None or target.to_fixed_point:
            out.add(alias)
    return out


def _named_path_aliases(query: CypherQuery, *, variable_length_only: bool = False) -> Set[str]:
    out: Set[str] = set()
    for clause in query.matches + query.reentry_matches:
        pattern_aliases = clause.pattern_aliases or tuple(None for _ in clause.patterns)
        pattern_kinds = clause.resolved_pattern_alias_kinds
        for alias, pattern, kind in zip(pattern_aliases, clause.patterns, pattern_kinds):
            if alias is None or kind != "pattern":
                continue
            if not variable_length_only or any(
                isinstance(element, RelationshipPattern)
                and _is_variable_length_relationship_pattern(element)
                for element in pattern
            ):
                out.add(alias)
    return out


def _reentry_carried_aliases(query: CypherQuery) -> Set[str]:
    if not query.reentry_matches or not query.with_stages:
        return set()
    from graphistry.compute.gfql.cypher.reentry.lowering_support import _is_bare_carry_with_item

    names = (_is_bare_carry_with_item(item) for item in query.with_stages[0].clause.items)
    return {name for name in names if name is not None}


def _check_query_projection_exprs(
    query: CypherQuery,
    *,
    check_expr: Callable[[str, str, int, int], None],
    include_reentry_wheres: bool = False,
) -> None:
    if query.where is not None and query.where.expr_tree is not None:
        check_expr(
            boolean_expr_to_text(query.where.expr_tree),
            "where",
            query.where.span.line,
            query.where.span.column,
        )
    if include_reentry_wheres:
        for reentry_where in query.reentry_wheres:
            if reentry_where is not None and reentry_where.expr_tree is not None:
                check_expr(
                    boolean_expr_to_text(reentry_where.expr_tree),
                    "where",
                    reentry_where.span.line,
                    reentry_where.span.column,
                )

    def _check_projection_clause(clause: ReturnClause) -> None:
        for item in clause.items:
            if item.expression.text == "*":
                continue
            check_expr(
                item.expression.text,
                clause.kind,
                item.span.line,
                item.span.column,
            )

    _check_projection_clause(query.return_)

    if query.order_by is not None:
        for item in query.order_by.items:
            check_expr(
                item.expression.text,
                "order_by",
                item.span.line,
                item.span.column,
            )

    for stage in query.with_stages:
        _check_projection_clause(stage.clause)
        if stage.where is not None:
            check_expr(
                stage.where.text,
                "with.where",
                stage.span.line,
                stage.span.column,
            )
        if stage.order_by is not None:
            for item in stage.order_by.items:
                check_expr(
                    item.expression.text,
                    "order_by",
                    item.span.line,
                    item.span.column,
                )


def _reject_named_path_alias_references(
    query: CypherQuery,
    *,
    params: Optional[Mapping[str, Any]],
) -> None:
    # Re-entry compilation rejects carried path aliases with a more specific message.
    named_path_aliases = _named_path_aliases(query) - _reentry_carried_aliases(query)
    if not named_path_aliases:
        return
    # A fixed-length path carried bare through WITH is left to the WITH lowering.
    bare_carry_allowed = named_path_aliases - _named_path_aliases(query, variable_length_only=True)

    alias_targets = {
        alias: cast(ASTObject, ASTNode(name=alias))
        for alias in named_path_aliases
    }

    def _check_expr(expr_text: str, *, field: str, line: int, column: int) -> None:
        if field == "with" and expr_text.strip() in bare_carry_allowed:
            return
        if not (_expr_match_aliases(
            expr_text,
            alias_targets=alias_targets,
            params=params,
            field=field,
            line=line,
            column=column,
        ) & named_path_aliases):
            return
        raise _unsupported(
            "Cypher named path aliases cannot yet be projected or used in row expressions in the local compiler",
            field=field,
            value=expr_text,
            line=line,
            column=column,
        )

    _check_query_projection_exprs(
        query,
        check_expr=lambda expr_text, field, line, column: _check_expr(
            expr_text,
            field=field,
            line=line,
            column=column,
        ),
        include_reentry_wheres=True,
    )


def _pattern_entity_alias_kinds(query: CypherQuery) -> Dict[str, str]:
    """Leading-MATCH alias -> entity kind ("node" / "edge" / "path").

    Deliberately excludes ``reentry_matches``: those run AFTER the WITH stages, so a
    reentry pattern alias is a CONSUMER of a WITH output (``WITH a AS x MATCH (x)-->(b)``),
    not a competing binding the WITH could shadow.
    """
    kinds: Dict[str, str] = {}
    for clause in query.matches:
        for alias in clause.pattern_aliases or ():
            if isinstance(alias, str):
                kinds[alias] = "path"
        for pattern in clause.patterns:
            for element in pattern:
                variable = getattr(element, "variable", None)
                if not isinstance(variable, str):
                    continue
                kinds[variable] = "edge" if isinstance(element, RelationshipPattern) else "node"
    return kinds


def _entity_alias_kinds_not_shadowed_by_unwind(query: CypherQuery) -> Dict[str, str]:
    """Pattern entity aliases, minus those an UNWIND rebinds to a scalar."""
    pattern_aliases = _pattern_entity_alias_kinds(query)
    for unwind_clause in query.unwinds:
        pattern_aliases.pop(unwind_clause.alias, None)
    return pattern_aliases


def _reject_with_rebind_onto_live_alias(query: CypherQuery) -> None:
    """Decline ``WITH x AS y`` when ``y`` also names a MATCH pattern alias.

    openCypher WITH projections are SIMULTANEOUS and open a new scope, so ``WITH a AS b``
    rebinds ``b`` to ``a``'s entity and ``WITH a AS b, b AS a`` swaps them. Local lowering
    has no whole-entity alias renaming at all -- ``WITH a AS fresh`` already declines with
    "Unknown Cypher alias 'fresh'" -- but when the target name is also a pattern alias,
    nothing declined: downstream resolution reads the query-global pattern binding, so the
    renamed alias took its ROWS from the source and its PROPERTIES from the shadowed
    pattern alias. Decline rather than answer wrongly, as the fresh-name case already does.

    Scope-narrowing does NOT re-open the name: ``WITH a WITH a AS b`` is legal openCypher
    (the first WITH drops ``b``) but lowering's ``alias_targets`` is query-global, so ``b``
    still resolves to the pattern binding there too -- hence the guard keys off the pattern
    aliases of the whole query, not the per-stage live set.
    """
    pattern_aliases = _entity_alias_kinds_not_shadowed_by_unwind(query)
    if not pattern_aliases:
        return
    for stage in query.with_stages:
        clause = stage.clause
        if clause.kind != "with":
            continue
        for item in clause.items:
            source = item.expression.text.strip()
            if source not in pattern_aliases:
                # Not a bare entity alias: a scalar column, which openCypher lets shadow freely.
                continue
            if item.alias is None or item.alias == source:
                continue
            if item.alias not in pattern_aliases:
                continue
            raise GFQLValidationError(
                ErrorCode.E108,
                "Cypher WITH cannot yet rebind an entity alias onto another alias bound by the "
                "MATCH pattern in the local compiler",
                field=f"{clause.kind}.items",
                value=f"{source} AS {item.alias}",
                suggestion=(
                    f"openCypher WITH projections are simultaneous, so '{source} AS {item.alias}' "
                    f"would rebind '{item.alias}' to '{source}'. Carry the alias unrenamed "
                    f"(WITH {source}) and project its properties, or rename to a name that no "
                    f"MATCH pattern binds."
                ),
                line=item.span.line,
                column=item.span.column,
                language="cypher",
            )


def _reject_variable_length_relationship_alias_path_carriers(
    query: CypherQuery,
    *,
    alias_targets: Mapping[str, ASTObject],
    params: Optional[Mapping[str, Any]],
) -> None:
    variable_length_aliases = _variable_length_relationship_aliases(alias_targets)
    if not variable_length_aliases:
        return

    def _check_expr(expr_text: str, *, field: str, line: int, column: int) -> None:
        if not (_expr_match_aliases(
            expr_text,
            alias_targets=alias_targets,
            params=params,
            field=field,
            line=line,
            column=column,
        ) & variable_length_aliases):
            return
        raise _unsupported(
            "Cypher variable-length relationship aliases cannot yet be projected or aggregated as path/list carriers in the local compiler",
            field=field,
            value=expr_text,
            line=line,
            column=column,
        )

    _check_query_projection_exprs(
        query,
        check_expr=lambda expr_text, field, line, column: _check_expr(
            expr_text,
            field=field,
            line=line,
            column=column,
        ),
    )
