"""Aggregate specs, post-aggregate expressions and aggregate soundness checks."""
from __future__ import annotations

import pandas as pd
import re
from typing import (
    AbstractSet,
    Any,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    cast,
)

from graphistry.Engine import ShortestPathBackend
from graphistry.compute.ast import ASTCall, ASTEdge, ASTNode, ASTObject
from graphistry.compute.exceptions import ErrorCode, GFQLValidationError
from graphistry.compute.gfql.cypher.aggregate_bindings import (
    is_multiplicity_sensitive_aggregate as _is_multiplicity_sensitive_aggregate,
)
from graphistry.compute.gfql.cypher.aggregate_identity import aggregate_identity_value
from graphistry.compute.gfql.cypher.ast import (
    CypherParams,
    CypherQuery,
    ExpressionText,
    LabelRef,
    MatchClause,
    NodePattern,
    OrderByClause,
    RelationshipPattern,
    ReturnClause,
    ReturnItem,
    UnwindClause,
    WherePredicate,
)
from graphistry.compute.gfql.cypher.expression_text import render_expr_node as _render_expr_node
from graphistry.compute.gfql.cypher.lowering_common import _fresh_temp_name, _unsupported
from graphistry.compute.gfql.cypher.lowering_expr_validation import (
    _CYPHER_AGGREGATES,
    _rewrite_cypher_integer_division_ast,
)
from graphistry.compute.gfql.cypher.lowering_expressions import (
    _expr_match_alias_usage,
    _expr_match_aliases,
    _parse_row_expr,
    _validate_row_expr_scope,
)
from graphistry.compute.gfql.cypher.lowering_patterns import (
    _first_allowed_alias,
    _match_clause_aliases_raw,
    _match_pattern_elements,
    _merged_match_clause,
)
from graphistry.compute.gfql.cypher.lowering_types import _AggregateSpec, _PostAggregateExprPlan
from graphistry.compute.gfql.cypher.pattern_where_properties import (
    expr_property_access_node_aliases as _expr_property_access_node_aliases,
)
from graphistry.compute.gfql.expr_parser import (
    ExprNode,
    FunctionCall,
    Identifier,
    Wildcard,
    _rebuild_expr_node,
    is_expr_node,
)


def _aggregate_spec(
    item: ReturnItem,
    *,
    params: Optional[Mapping[str, Any]] = None,
    alias_targets: Optional[Mapping[str, ASTObject]] = None,
) -> Optional[_AggregateSpec]:
    if item.expression.text == "*":
        return None
    node = _parse_row_expr(
        item.expression.text,
        params=params,
        alias_targets=alias_targets,
        field="return.item",
        line=item.span.line,
        column=item.span.column,
    )
    if not isinstance(node, FunctionCall) or node.name not in _CYPHER_AGGREGATES:
        return None

    if len(node.args) == 0:
        raise _unsupported(
            "Cypher aggregate functions require an argument or '*'",
            field="return.item",
            value=item.expression.text,
            line=item.span.line,
            column=item.span.column,
        )
    if len(node.args) != 1:
        raise _unsupported(
            "Cypher local aggregate lowering currently supports single-argument aggregate functions only",
            field="return.item",
            value=item.expression.text,
            line=item.span.line,
            column=item.span.column,
        )

    arg = node.args[0]
    if isinstance(arg, Wildcard):
        if node.name != "count":
            raise _unsupported(
                "Only count(*) supports '*' in the local Cypher aggregate subset",
                field="return.item",
                value=item.expression.text,
                line=item.span.line,
                column=item.span.column,
            )
        if node.distinct:
            raise _unsupported(
                "count(DISTINCT *) is not supported in the local Cypher aggregate subset",
                field="return.item",
                value=item.expression.text,
                line=item.span.line,
                column=item.span.column,
            )
        expr_text: Optional[str] = None
    else:
        open_paren = item.expression.text.find("(")
        close_paren = item.expression.text.rfind(")")
        if open_paren < 0 or close_paren <= open_paren:
            raise _unsupported(
                "Invalid Cypher aggregate function syntax",
                field="return.item",
                value=item.expression.text,
                line=item.span.line,
                column=item.span.column,
            )
        expr_text = item.expression.text[open_paren + 1:close_paren].strip()
        if node.distinct:
            distinct_match = re.match(r"(?is)^distinct\s+(.+)$", expr_text)
            if distinct_match is None:
                raise _unsupported(
                    "Cypher DISTINCT aggregate syntax requires a non-empty argument",
                    field="return.item",
                    value=item.expression.text,
                    line=item.span.line,
                    column=item.span.column,
                )
            expr_text = distinct_match.group(1).strip()
        if expr_text == "":
            raise _unsupported(
                "Cypher aggregate functions require a non-empty argument",
                field="return.item",
                value=item.expression.text,
                line=item.span.line,
                column=item.span.column,
            )

    return _AggregateSpec(
        source_text=item.expression.text,
        output_name=item.alias or item.expression.text,
        func=node.name,
        expr_text=expr_text,
        distinct=node.distinct,
        span_line=item.span.line,
        span_column=item.span.column,
    )


def _aggregate_spec_from_function_call(
    node: FunctionCall,
    *,
    source_text: str,
    output_name: str,
    span_line: int,
    span_column: int,
) -> _AggregateSpec:
    if node.name not in _CYPHER_AGGREGATES:
        raise _unsupported(
            "Only supported Cypher aggregate functions may appear in aggregate expressions",
            field="return.item",
            value=source_text,
            line=span_line,
            column=span_column,
        )
    if len(node.args) == 0:
        raise _unsupported(
            "Cypher aggregate functions require an argument or '*'",
            field="return.item",
            value=source_text,
            line=span_line,
            column=span_column,
        )
    if len(node.args) != 1:
        raise _unsupported(
            "Cypher local aggregate lowering currently supports single-argument aggregate functions only",
            field="return.item",
            value=source_text,
            line=span_line,
            column=span_column,
        )
    arg = node.args[0]
    if isinstance(arg, Wildcard):
        if node.name != "count":
            raise _unsupported(
                "Only count(*) supports '*' in the local Cypher aggregate subset",
                field="return.item",
                value=source_text,
                line=span_line,
                column=span_column,
            )
        if node.distinct:
            raise _unsupported(
                "count(DISTINCT *) is not supported in the local Cypher aggregate subset",
                field="return.item",
                value=source_text,
                line=span_line,
                column=span_column,
            )
        expr_text: Optional[str] = None
    else:
        expr_text = _render_expr_node(arg)
        if expr_text == "":
            raise _unsupported(
                "Cypher aggregate functions require a non-empty argument",
                field="return.item",
                value=source_text,
                line=span_line,
                column=span_column,
            )

    return _AggregateSpec(
        source_text=source_text,
        output_name=output_name,
        func=node.name,
        expr_text=expr_text,
        distinct=node.distinct,
        span_line=span_line,
        span_column=span_column,
    )


def _post_aggregate_expr_plan(
    item: ReturnItem,
    *,
    params: Optional[Mapping[str, Any]] = None,
    alias_targets: Optional[Mapping[str, ASTObject]] = None,
    reserved_temp_names: Optional[Set[str]] = None,
) -> Optional[Tuple[List[_AggregateSpec], _PostAggregateExprPlan]]:
    if item.expression.text == "*":
        return None

    node = _parse_row_expr(
        item.expression.text,
        params=params,
        alias_targets=alias_targets,
        field="return.item",
        line=item.span.line,
        column=item.span.column,
    )

    temp_names: Set[str] = reserved_temp_names if reserved_temp_names is not None else set()
    aggregate_specs: List[_AggregateSpec] = []
    aggregate_temp_by_source: Dict[str, str] = {}

    def _rewrite(node_in: ExprNode) -> ExprNode:
        if isinstance(node_in, FunctionCall) and node_in.name in _CYPHER_AGGREGATES:
            source_text = _render_expr_node(node_in)
            temp_name = aggregate_temp_by_source.get(source_text)
            if temp_name is None:
                temp_name = _fresh_temp_name(temp_names, "__cypher_postagg__")
                aggregate_temp_by_source[source_text] = temp_name
                aggregate_specs.append(
                    _aggregate_spec_from_function_call(
                        node_in,
                        source_text=source_text,
                        output_name=temp_name,
                        span_line=item.span.line,
                        span_column=item.span.column,
                    )
                )
            return Identifier(temp_name)
        return _rebuild_expr_node(node_in, rewrite=_rewrite, error_context="aggregate rewrite")

    rewritten = _rewrite(node)
    if not aggregate_specs:
        return None
    integer_aggregate_names = {
        spec.output_name
        for spec in aggregate_specs
        if spec.func == "count"
    }
    rewritten = _rewrite_cypher_integer_division_ast(
        rewritten,
        integer_identifiers=integer_aggregate_names,
    )

    return aggregate_specs, _PostAggregateExprPlan(
        output_name=item.alias or item.expression.text,
        expr=ExpressionText(text=_render_expr_node(rewritten), span=item.expression.span),
        span_line=item.span.line,
        span_column=item.span.column,
    )


def _empty_aggregate_row(aggregate_specs: Sequence[_AggregateSpec], *, query: CypherQuery) -> Dict[str, object]:
    return {
        spec.output_name: 1 if spec.func == "count" and spec.expr_text is None and _starts_from_one_empty_row(query)
        else aggregate_identity_value(spec.func)
        for spec in aggregate_specs
    }


class _SyntheticRowGraph:
    def __init__(self, table_df: Any) -> None:
        self._nodes = table_df
        self._edges = table_df.iloc[0:0].copy()
        self._node = None
        self._source = None
        self._destination = None
        self._edge = None
        self._g = self
        # Full GFQL execution context (see Plottable): this stand-in flows through
        # the same row pipeline, so every field must exist or typed access breaks.
        self._gfql_start_nodes = None
        self._gfql_rows_base_graph = None
        self._gfql_rows_edge_aliases = self._gfql_rows_node_aliases = None
        self._gfql_indexed_bindings_handoff = None
        self._gfql_index_policy = "use"
        self._gfql_index_registry = None
        self._gfql_shortest_path_backend: ShortestPathBackend = "auto"

    def bind(self) -> "_SyntheticRowGraph":
        return _SyntheticRowGraph(self._nodes.copy())


def _evaluate_empty_projection_row(
    row: Mapping[str, Any],
    *,
    projection_items: Sequence[Tuple[str, Any]],
) -> Optional[Dict[str, Any]]:
    from graphistry.compute.gfql.row.pipeline import _RowPipelineAdapter

    adapter = _RowPipelineAdapter(cast(Any, _SyntheticRowGraph(pd.DataFrame([dict(row)]))))
    projection = adapter.select(items=list(projection_items))
    if projection._nodes is None or len(projection._nodes) == 0:
        return None
    return projection._nodes.iloc[0].to_dict()


def _active_match_alias_for_stage(
    *,
    unwinds: Sequence[UnwindClause],
    clause: ReturnClause,
    order_by_clause: Optional[OrderByClause],
    alias_targets: Mapping[str, ASTObject],
    allowed_match_aliases: Optional[AbstractSet[str]] = None,
    params: Optional[Mapping[str, Any]] = None,
) -> Optional[str]:
    if not alias_targets:
        return None

    expr_texts: List[Tuple[str, int, int, str]] = []
    for unwind_clause in unwinds:
        expr_texts.append(
            (
                unwind_clause.expression.text,
                unwind_clause.span.line,
                unwind_clause.span.column,
                "unwind",
            )
        )
    for return_item in clause.items:
        expr_texts.append(
            (
                return_item.expression.text,
                return_item.span.line,
                return_item.span.column,
                clause.kind,
            )
        )
    if order_by_clause is not None:
        for order_item in order_by_clause.items:
            expr_texts.append(
                (
                    order_item.expression.text,
                    order_item.span.line,
                    order_item.span.column,
                    "order_by",
                )
            )

    referenced: Set[str] = set()
    aggregate_only_referenced: Set[str] = set()
    for expr_text, line, column, field_name in expr_texts:
        if expr_text == "*":
            continue
        non_aggregate_aliases, aggregate_aliases = _expr_match_alias_usage(
            expr_text,
            alias_targets=alias_targets,
            params=params,
            field=field_name,
            line=line,
            column=column,
        )
        referenced.update(non_aggregate_aliases)
        aggregate_only_referenced.update(aggregate_aliases - non_aggregate_aliases)

    if len(referenced) > 1:
        if allowed_match_aliases is not None and referenced <= allowed_match_aliases:
            return _first_allowed_alias(alias_targets, allowed_match_aliases, referenced)
        raise _unsupported(
            "Cypher row lowering currently supports one MATCH source alias at a time; "
            "for remaining multi-source residuals see issue #1273",
            field="return",
            value=sorted(referenced),
            line=clause.span.line,
            column=clause.span.column,
        )
    if len(referenced) == 1:
        return next(iter(referenced))
    if len(aggregate_only_referenced) > 1:
        if allowed_match_aliases is not None and aggregate_only_referenced <= allowed_match_aliases:
            return _first_allowed_alias(alias_targets, allowed_match_aliases, aggregate_only_referenced)
        raise _unsupported(
            "Cypher row lowering currently supports one MATCH source alias at a time; "
            "for remaining multi-source residuals see issue #1273",
            field="return",
            value=sorted(aggregate_only_referenced),
            line=clause.span.line,
            column=clause.span.column,
        )
    if len(aggregate_only_referenced) == 1:
        return next(iter(aggregate_only_referenced))
    if allowed_match_aliases is not None:
        allowed_alias = _first_allowed_alias(alias_targets, allowed_match_aliases, set())
        if allowed_alias is not None:
            return allowed_alias
    return next(iter(alias_targets))


def _projection_ref_from_expr_safe(
    expr_text: str, alias_targets: Mapping[str, ASTObject]
) -> Optional[Tuple[str, str]]:
    """(alias, prop) if ``expr_text`` is a bare ``alias.prop`` of a known alias, else None."""
    text = (expr_text or "").strip()
    if "." not in text:
        return None
    alias, _, prop = text.partition(".")
    alias = alias.strip()
    prop = prop.strip()
    if not alias or not prop or "." in prop:
        return None
    if alias not in alias_targets:
        return None
    if not prop.replace("_", "").isalnum():
        return None
    return alias, prop


def _clause_has_mixed_aggregate_item(
    query: CypherQuery,
    *,
    alias_targets: Mapping[str, ASTObject],
    params: Optional[Mapping[str, Any]],
) -> bool:
    """True if any RETURN / ORDER BY item mixes a non-aggregate alias reference with
    an aggregate in ONE expression (e.g. ``me.age + count(you.age)``). Such compound
    cross-source items have ambiguous multiplicity and must keep the conservative
    fail-fast; a clean split (``c.city`` and ``avg(p.age)`` as separate items) does
    not trip this (rejects-unsound-multi-source-overlap contract)."""
    return_clause = query.return_
    exprs: List[Tuple[str, int, int]] = []
    if return_clause is not None:
        for item in return_clause.items:
            exprs.append((item.expression.text, item.span.line, item.span.column))
    order_by = query.order_by  # top-level ORDER BY (not on ReturnClause)
    if order_by is not None:
        for order_item in order_by.items:
            exprs.append((order_item.expression.text, order_item.span.line, order_item.span.column))
    for text, line, column in exprs:
        if text == "*":
            continue
        try:
            node = _parse_row_expr(
                text, params=params, alias_targets=alias_targets,
                allow_missing_params=True, field="return", line=line, column=column,
            )
        except GFQLValidationError:
            return True  # can't analyze -> conservative (treat as mixed / fail-fast)
        # An aggregate nested inside a larger expression (arithmetic / function /
        # comparison) — e.g. ``me.age + count(you.age)`` or ``age + count(...)`` in
        # ORDER BY — is a compound cross-source item with ambiguous multiplicity.
        # A bare top-level aggregate call (``avg(p.age)``) or a pure group scalar
        # (``c.city``) is clean and does NOT trip this.
        if _expr_has_aggregate(node) and not _is_pure_aggregate_call(node):
            return True
    return False


def _is_pure_aggregate_call(node: ExprNode) -> bool:
    return isinstance(node, FunctionCall) and node.name.lower() in _CYPHER_AGGREGATES


def _expr_has_aggregate(node: ExprNode) -> bool:
    """True if the expression contains an aggregate function call anywhere."""
    if isinstance(node, FunctionCall) and node.name.lower() in _CYPHER_AGGREGATES:
        return True
    for child in getattr(node, "__dict__", {}).values():
        if is_expr_node(child):
            if _expr_has_aggregate(cast(ExprNode, child)):
                return True
        elif isinstance(child, (list, tuple)):
            for c in child:
                if is_expr_node(c) and _expr_has_aggregate(cast(ExprNode, c)):
                    return True
    return False


def _binding_prop_alias_set(
    query: CypherQuery,
    *,
    alias_targets: Mapping[str, ASTObject],
    params: Optional[Mapping[str, Any]],
) -> Optional[List[str]]:
    """Projection-pushdown: node aliases whose PROPERTIES are referenced by
    the RETURN/ORDER BY, so the binding builders can skip property joins for the
    rest (e.g. ``count(*)`` needs none; ``count(a)`` needs only a's bare id column).

    Returns a list of node-alias names to attach, or ``None`` = attach all (the
    conservative default). Deliberately CONSERVATIVE — only computed for the simple
    single-clause shape (no WITH stages, no WHERE anywhere): a WHERE predicate may
    run on the binding table and need a property column, and multi-stage pipelines
    carry hidden reentry/carry columns; both are hard to bound safely, so we decline
    to optimize them (they keep the current attach-all behavior). The referenced set
    itself is EXACT: ``_expr_match_alias_usage`` non-aggregate refs are precisely the
    property / whole-entity uses; aggregate-only refs (``count(a)``) are excluded.
    """
    if query.with_stages:
        return None
    if query.where is not None:
        return None
    matches = query.matches or ()
    if len(matches) != 1:
        return None  # multi-MATCH / cartesian — conservative
    match_clause = matches[0]
    if match_clause.where is not None or match_clause.optional:
        return None
    return_clause = query.return_
    if return_clause is None:
        return None

    # A repeated node alias (e.g. `MATCH (n)-[:LOOP]->(n)`) enforces n==n via hidden
    # bound-identity columns (`n.__gfql_node_id__`) that a RETURN-text walk can't see —
    # skipping n's property join would drop them. Bail on any repeat.
    try:
        node_vars = [
            el.variable
            for el in _match_pattern_elements(match_clause)
            if isinstance(el, NodePattern) and el.variable is not None
        ]
    except (GFQLValidationError, RuntimeError):
        return None
    if len(node_vars) != len(set(node_vars)):
        return None
    # `collect(...)` triggers the carry/reentry machinery (hidden columns) — bail (#1413).
    try:
        agg_specs = _collect_aggregate_specs_for_clause(
            return_clause, params=params, alias_targets=alias_targets
        )
    except (GFQLValidationError, RuntimeError):
        return None
    if any(spec.func == "collect" for spec in agg_specs):
        return None

    node_aliases = {a for a, t in alias_targets.items() if isinstance(t, ASTNode)}
    if not node_aliases:
        return None

    exprs: List[Tuple[str, int, int]] = []
    for item in return_clause.items:
        exprs.append((item.expression.text, item.span.line, item.span.column))
    order_by = query.order_by  # top-level ORDER BY (not on ReturnClause)
    if order_by is not None:
        for order_item in order_by.items:
            exprs.append((order_item.expression.text, order_item.span.line, order_item.span.column))

    referenced: Set[str] = set()
    for text, line, column in exprs:
        if text == "*":
            continue
        try:
            non_aggregate_aliases, _agg = _expr_match_alias_usage(
                text,
                alias_targets=alias_targets,
                params=params,
                field="return",
                line=line,
                column=column,
            )
            # Property accesses INSIDE aggregates need their columns too — e.g.
            # ``avg(p.age)`` requires ``p``'s property join even though ``p`` is only
            # referenced within the aggregate (#1273). ``non_aggregate_aliases`` alone
            # (which excludes aggregate context) would drop it -> a missing column.
            prop_aliases = _expr_property_access_node_aliases(
                text, parse_row_expr=_parse_row_expr, alias_targets=alias_targets,
                params=params, field="return", line=line, column=column,
            )
        except GFQLValidationError:
            return None  # can't analyze cleanly → conservative attach-all
        referenced.update(a for a in non_aggregate_aliases if a in node_aliases)
        referenced.update(a for a in prop_aliases if a in node_aliases)
    return sorted(referenced)


def _is_multi_source_match_alias_boundary_error(
    exc: GFQLValidationError,
    *,
    alias_targets: Mapping[str, ASTObject],
) -> bool:
    """Detect the #1273 one-source boundary using structured error data."""
    if exc.code != ErrorCode.E108:
        return False
    if exc.context.get("field") != "return":
        return False
    value = exc.context.get("value")
    if not isinstance(value, (list, tuple, set, frozenset)):
        return False
    alias_refs = {name for name in value if isinstance(name, str)}
    if len(alias_refs) < 2 or len(alias_refs) != len(value):
        return False
    return alias_refs <= set(alias_targets.keys())


def _validate_aggregate_expr_scope(
    agg_spec: _AggregateSpec,
    *,
    alias_targets: Mapping[str, ASTObject],
    active_match_alias: Optional[str],
    allowed_match_aliases: Optional[AbstractSet[str]] = None,
    unwind_aliases: Iterable[str],
    params: Optional[Mapping[str, Any]],
    field: str,
) -> None:
    if agg_spec.expr_text is None:
        return
    _validate_row_expr_scope(
        agg_spec.expr_text,
        alias_targets=alias_targets,
        active_match_alias=active_match_alias,
        allowed_match_aliases=allowed_match_aliases,
        unwind_aliases=unwind_aliases,
        params=params,
        field=field,
        line=agg_spec.span_line,
        column=agg_spec.span_column,
    )


def _collect_aggregate_specs_for_clause(
    clause: ReturnClause,
    *,
    params: Optional[Mapping[str, Any]],
    alias_targets: Mapping[str, ASTObject],
) -> List[_AggregateSpec]:
    aggregate_specs: List[_AggregateSpec] = []
    post_aggregate_temp_names: Set[str] = set()
    for item in clause.items:
        agg_spec = _aggregate_spec(item, params=params, alias_targets=alias_targets)
        if agg_spec is not None:
            aggregate_specs.append(agg_spec)
            continue
        post_agg_plan = _post_aggregate_expr_plan(
            item,
            params=params,
            alias_targets=alias_targets,
            reserved_temp_names=post_aggregate_temp_names,
        )
        if post_agg_plan is not None:
            nested_aggregate_specs, _ = post_agg_plan
            aggregate_specs.extend(nested_aggregate_specs)
    return aggregate_specs


def _match_relationship_count(clause: MatchClause) -> int:
    return sum(1 for element in _match_pattern_elements(clause) if isinstance(element, RelationshipPattern))


def _binds_one_route_per_pair_undirected(clause: MatchClause) -> bool:
    """Undirected unbounded arm under shortestPath/allShortestPaths, whose one-route-per-
    endpoint-pair cardinality binding rows cannot reproduce. Plain ``-[*]-`` is not one."""
    kinds = clause.resolved_pattern_alias_kinds
    for index, pattern in enumerate(clause.patterns):
        if index < len(kinds) and kinds[index] == "pattern":
            continue
        for element in pattern:
            if isinstance(element, RelationshipPattern) and (
                getattr(element, "to_fixed_point", False)
                and element.direction == "undirected"
            ):
                return True
    return False


def _sole_leading_optional_match(query: CypherQuery) -> bool:
    """One OPTIONAL MATCH with nothing bound before it: no row can go unmatched.

    Over the single empty incoming row, such a clause either matches (and is a plain
    MATCH, so binding rows are sound) or matches nothing (and the empty-result-row
    null extension emits the one null row, without ever consulting binding rows)."""
    return (
        len(query.matches) == 1
        and query.matches[0].optional
        and not query.reentry_matches
        and not query.with_stages
        and not query.unwinds
        and query.call is None
    )


def _starts_from_one_empty_row(query: CypherQuery) -> bool:
    """A sole leading OPTIONAL MATCH; after WITH, the reentry route null-extends each prefix row instead."""
    return _sole_leading_optional_match(query) and not query.is_reentry_suffix


def _forces_relationship_multiplicity_projection_bindings(
    query: CypherQuery,
    *,
    alias_targets: Mapping[str, ASTObject],
    relationship_count: int,
    items: Sequence[ReturnItem],
    order_by: Optional[OrderByClause],
    bag_preserving_whole_row_aliases: AbstractSet[str] = frozenset(),
) -> bool:
    """Non-aggregate projections over relationship patterns run on binding rows:
    the per-alias node table collapses row multiplicity (bag semantics).

    Scope: every projected/ordered expression must be either alias-free or a
    bare ``alias.prop`` ref -- whole-row refs and
    function-wrapped alias refs (``keys(r)``, entity markers) keep the
    conservative source-table path; variable-length arms are excluded."""
    if relationship_count <= 0 or not alias_targets:
        return False
    if any(clause.optional for clause in query.matches) and not _sole_leading_optional_match(query):
        return False
    if not all(isinstance(target, (ASTNode, ASTEdge)) for target in alias_targets.values()):
        return False
    if any(_binds_one_route_per_pair_undirected(clause) for clause in query.matches):
        return False
    texts = [item.expression.text for item in items]
    if order_by is not None:
        texts.extend(order_item.expression.text for order_item in order_by.items)
    saw_node_prop_ref = False
    referenced_aliases: Set[str] = set()
    for text in texts:
        stripped = text.strip()
        if stripped in bag_preserving_whole_row_aliases and isinstance(alias_targets.get(stripped), ASTNode):
            referenced_aliases.add(stripped)
            saw_node_prop_ref = True
            continue
        if stripped == "*" or stripped in alias_targets:
            return False
        tokens = {
            tok for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", stripped)
            if tok in alias_targets
        }
        if not tokens:
            continue
        bare = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)\.[A-Za-z_][A-Za-z0-9_]*", stripped)
        if bare is None or bare.group(1) not in alias_targets:
            return False
        if isinstance(alias_targets[bare.group(1)], ASTEdge) and relationship_count < 2:
            return False
        referenced_aliases.add(bare.group(1))
        saw_node_prop_ref = True
    if not saw_node_prop_ref:
        return False
    return True


def _is_pure_count_star_shortcircuit(
    *,
    aggregate_specs: Sequence[_AggregateSpec],
    pre_items: Sequence[Tuple[str, Any]],
    row_steps: Sequence[ASTObject],
    query: CypherQuery,
    binding_row_aliases: AbstractSet[str],
    relationship_count: int,
    active_match_alias: Optional[str],
    alias_targets: Mapping[str, ASTObject],
) -> bool:
    """True when a RETURN is exactly ``count(*)`` over a single node/edge scan.

    Guards the count_table fast path (skip the full-frame materialize + constant-
    key group_by): the count then equals the height (or source-mask sum) of the
    active table. Requires a lone non-DISTINCT ``count(*)`` with no group keys,
    row-level WHERE, UNWIND, or multi-relationship binding, and a plain
    ``rows(table=nodes|edges[, source])`` as the only prior step. Post-aggregate
    exprs (``count(*) + 1``) compose fine: the count lands in a temp column and
    the trailing ``select`` applies the expr, same as the group_by path.
    Sound only for a pure node scan (``relationship_count == 0``) or a single
    relationship counted on its edge alias (``relationship_count == 1`` with an
    ``ASTEdge`` active alias) — exactly the cases
    ``_reject_unsound_relationship_multiplicity_aggregates`` permits; any other
    shape (node-alias-over-relationship, multi-hop paths) falls through to the
    general aggregate path (which counts bindings or rejects as unsound).
    """
    if len(aggregate_specs) != 1:
        return False
    agg = aggregate_specs[0]
    if agg.func != "count" or agg.expr_text is not None or agg.distinct:
        return False
    if pre_items or binding_row_aliases or query.unwinds:
        return False
    # Exactly the initial rows() step: any row-level WHERE or UNWIND would have
    # appended further steps, so len == 1 proves the count is over the raw scan.
    if len(row_steps) != 1:
        return False
    base = row_steps[0]
    if not (isinstance(base, ASTCall) and base.function == "rows"):
        return False
    if base.params.get("table") not in ("nodes", "edges"):
        return False
    if base.params.get("binding_ops") is not None or base.params.get("alias_endpoints") is not None:
        return False
    if relationship_count == 0:
        return True
    if (
        relationship_count == 1
        and active_match_alias is not None
        and isinstance(alias_targets.get(active_match_alias), ASTEdge)
    ):
        return True
    return False


def _reject_unsound_relationship_multiplicity_aggregates_common(
    *,
    aggregate_specs: Sequence[_AggregateSpec],
    alias_targets: Mapping[str, ASTObject],
    active_match_alias: Optional[str],
    relationship_count: int,
    field: str,
    value: Any,
    line: int,
    column: int,
) -> None:
    if not any(_is_multiplicity_sensitive_aggregate(spec) for spec in aggregate_specs):
        return
    if relationship_count == 0:
        return
    if active_match_alias is not None:
        active_target = alias_targets.get(active_match_alias)
        if isinstance(active_target, ASTEdge) and relationship_count == 1:
            return
    raise _unsupported(
        "This Cypher aggregate would need repeated MATCH rows from a relationship pattern, but the current runtime collapses those rows before aggregation. Queries like MATCH (a)-[r]->(b) RETURN a, count(*) are not supported yet.",
        field=field,
        value=value,
        line=line,
        column=column,
    )


def _reject_unsound_relationship_multiplicity_aggregates(
    query: CypherQuery,
    *,
    aggregate_specs: Sequence[_AggregateSpec],
    alias_targets: Mapping[str, ASTObject],
    active_match_alias: Optional[str],
) -> None:
    merged_match = _merged_match_clause(query)
    if merged_match is None:
        return
    _reject_unsound_relationship_multiplicity_aggregates_common(
        aggregate_specs=aggregate_specs,
        alias_targets=alias_targets,
        active_match_alias=active_match_alias,
        relationship_count=_match_relationship_count(merged_match),
        field=query.return_.kind,
        value=[item.expression.text for item in query.return_.items],
        line=query.return_.span.line,
        column=query.return_.span.column,
    )


def _return_references_optional_only_alias(
    query: CypherQuery,
    *,
    alias_targets: Mapping[str, ASTObject],
    params: Optional[Mapping[str, Any]] = None,
    bound_nullable_aliases: Optional[AbstractSet[str]] = None,
) -> bool:
    if not any(clause.optional for clause in query.matches) or not any(not clause.optional for clause in query.matches):
        return False
    bound_aliases = {
        alias
        for clause in query.matches
        if not clause.optional
        for alias in _match_clause_aliases_raw(clause)
    }
    optional_only_aliases = {
        alias
        for clause in query.matches
        if clause.optional
        for alias in _match_clause_aliases_raw(clause)
        if alias not in bound_aliases
    }
    if bound_nullable_aliases:
        optional_only_aliases.update(alias for alias in bound_nullable_aliases if alias in alias_targets)
    if not optional_only_aliases:
        return False
    for item in query.return_.items:
        if item.expression.text == "*":
            return True
        referenced = _expr_match_aliases(
            item.expression.text,
            alias_targets=alias_targets,
            params=params,
            field=query.return_.kind,
            line=item.span.line,
            column=item.span.column,
        )
        if referenced & optional_only_aliases:
            return True
    return False


def _return_references_only_bound_aliases(
    query: CypherQuery,
    *,
    alias_targets: Mapping[str, ASTObject],
    params: Optional[CypherParams] = None,
    bound_nullable_aliases: Optional[AbstractSet[str]] = None,
) -> bool:
    """True when every RETURN item references only non-optional-bound aliases."""
    if not any(clause.optional for clause in query.matches) or not any(not clause.optional for clause in query.matches):
        return False
    bound_aliases = {
        alias
        for clause in query.matches
        if not clause.optional
        for alias in _match_clause_aliases_raw(clause)
    }
    if bound_nullable_aliases:
        bound_aliases -= set(bound_nullable_aliases)
    if not bound_aliases:
        return False
    for item in query.return_.items:
        if item.expression.text == "*":
            return False
        referenced = _expr_match_aliases(
            item.expression.text,
            alias_targets=alias_targets,
            params=params,
            field=query.return_.kind,
            line=item.span.line,
            column=item.span.column,
        )
        if not referenced or not referenced <= bound_aliases:
            return False
    return True


def _where_uses_optional_only_label_predicate(
    query: CypherQuery,
    *,
    bound_nullable_aliases: Optional[AbstractSet[str]] = None,
) -> bool:
    if query.where is None or not query.where.predicates:
        return False
    bound_aliases = {
        alias
        for clause in query.matches
        if not clause.optional
        for alias in _match_clause_aliases_raw(clause)
    }
    optional_only_aliases = {
        alias
        for clause in query.matches
        if clause.optional
        for alias in _match_clause_aliases_raw(clause)
        if alias not in bound_aliases
    }
    if bound_nullable_aliases:
        optional_only_aliases.update(bound_nullable_aliases)
    if not optional_only_aliases:
        return False
    for predicate in query.where.predicates:
        if not isinstance(predicate, WherePredicate):
            continue
        left = predicate.left
        if isinstance(left, LabelRef) and left.alias in optional_only_aliases:
            return True
    return False


def _active_match_alias(
    query: CypherQuery,
    *,
    alias_targets: Mapping[str, ASTObject],
    allowed_match_aliases: Optional[AbstractSet[str]] = None,
    params: Optional[Mapping[str, Any]] = None,
) -> Optional[str]:
    return _active_match_alias_for_stage(
        unwinds=query.unwinds,
        clause=query.return_,
        order_by_clause=query.order_by,
        alias_targets=alias_targets,
        allowed_match_aliases=allowed_match_aliases,
        params=params,
    )
