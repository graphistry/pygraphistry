"""MATCH pattern, node, relationship and hop lowering."""
from __future__ import annotations

import pandas as pd
from datetime import date, time
from typing import AbstractSet, Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, cast
from typing_extensions import Literal

from graphistry.compute.ast import ASTEdge, ASTNode, ASTObject, e_forward, e_reverse, e_undirected
from graphistry.compute.exceptions import ErrorCode, GFQLValidationError
from graphistry.compute.gfql.cypher.ast import (
    CypherQuery,
    ExpressionText,
    MatchClause,
    NodePattern,
    PathPatternKind,
    PatternElement,
    PropertyEntry,
    RelationshipPattern,
    ReturnClause,
    SourceSpan,
    WhereClause,
)
from graphistry.compute.gfql.cypher.lowering_common import (
    _CYPHER_ENTITY_METADATA_RE,
    _fresh_temp_name,
    _unsupported,
)
from graphistry.compute.gfql.cypher.lowering_expressions import (
    _expr_match_aliases,
    _parse_row_expr,
    _resolve_literal,
)
from graphistry.compute.gfql.cypher.reentry import (
    naming as _reentry_naming,
    scope as _reentry_scope,
)
from graphistry.compute.gfql.cypher.shortest_path_aliases import (
    _is_variable_length_relationship_pattern,
)
from graphistry.compute.gfql.expr_parser import Identifier, PropertyAccessExpr
from graphistry.compute.gfql.identifiers import shortest_path_hops_column
from graphistry.compute.gfql.same_path_types import (
    NODE_IDENTITY_COLUMN,
    WhereComparison,
    col,
    compare,
)
from graphistry.compute.predicates.comparison import eq, ge, gt, isna, le, lt, ne, notna
from graphistry.compute.predicates.is_in import is_in
from graphistry.compute.predicates.str import (
    always_null,
    contains as str_contains,
    endswith,
    fullmatch,
    never_match,
    startswith,
)


def _filter_dict_from_entries(
    *,
    discriminator_key: Optional[str],
    discriminator_values: Sequence[str],
    properties: Sequence[PropertyEntry],
    params: Optional[Mapping[str, Any]],
    field_prefix: str,
    line: int,
    column: int,
) -> Optional[Dict[str, Any]]:
    out: Dict[str, Any] = {}
    if discriminator_key is not None and len(discriminator_values) == 1:
        out[discriminator_key] = discriminator_values[0]
    elif discriminator_key is not None and len(discriminator_values) > 1:
        out[discriminator_key] = is_in(list(discriminator_values))
    for entry in properties:
        if isinstance(entry.value, ExpressionText):
            continue
        out[entry.key] = _predicate_value(
            "==",
            _resolve_literal(
                entry.value,
                params=params,
                field=f"{field_prefix}.{entry.key}",
            ),
        )
    return out or None


def _render_dynamic_property_entry_predicate(
    *,
    alias: str,
    key: str,
    expr: ExpressionText,
) -> str:
    return f"{alias}.{key} = ({expr.text})"


def _dynamic_property_entry_constraints(
    clause: MatchClause,
    *,
    alias_targets: Mapping[str, ASTObject],
    params: Optional[Mapping[str, Any]],
) -> Tuple[List[WhereComparison], List[str]]:
    where_out: List[WhereComparison] = []
    row_predicates: List[str] = []
    force_row_predicates = _cartesian_node_only_patterns(clause) is not None
    for element in _match_pattern_elements(clause):
        alias = getattr(element, "variable", None)
        properties = getattr(element, "properties", ())
        for entry in properties:
            if not isinstance(entry.value, ExpressionText):
                continue
            if alias is None:
                raise _unsupported(
                    "Cypher expression-valued pattern properties currently require an explicit alias",
                    field="match",
                    value=entry.key,
                    line=entry.span.line,
                    column=entry.span.column,
                )
            node = _parse_row_expr(
                entry.value.text,
                params=params,
                alias_targets=alias_targets,
                field=f"match.{alias}.{entry.key}",
                line=entry.value.span.line,
                column=entry.value.span.column,
            )
            if isinstance(node, PropertyAccessExpr) and isinstance(node.value, Identifier):
                source_alias = node.value.name
                if (
                    source_alias in alias_targets
                    and not _reentry_naming._is_hidden_reentry_property(node.property)
                    and not force_row_predicates
                ):
                    where_out.append(compare(col(alias, entry.key), "==", col(source_alias, node.property)))
                    continue
            row_predicates.append(
                _render_dynamic_property_entry_predicate(alias=alias, key=entry.key, expr=entry.value)
            )
    return where_out, row_predicates


def _lower_node(node: NodePattern, *, params: Optional[Mapping[str, Any]]) -> ASTNode:
    filter_dict = _filter_dict_from_entries(
        discriminator_key=None,
        discriminator_values=(),
        properties=node.properties,
        params=params,
        field_prefix=f"node.{node.variable or '_'}",
        line=node.span.line,
        column=node.span.column,
    )
    if node.labels:
        filter_dict = dict(filter_dict or {})
        for label in node.labels:
            filter_dict[f"label__{label}"] = True
    return ASTNode(filter_dict=filter_dict, name=node.variable)


def _lower_relationship(
    relationship: RelationshipPattern,
    *,
    params: Optional[Mapping[str, Any]],
    prune_to_endpoints: bool = False,
    hop_column: Optional[str] = None,
    relationship_scope: int = 0,
) -> ASTObject:
    edge_match = _filter_dict_from_entries(
        discriminator_key="type",
        discriminator_values=relationship.types,
        properties=relationship.properties,
        params=params,
        field_prefix=f"edge.{relationship.variable or '_'}",
        line=relationship.span.line,
        column=relationship.span.column,
    )
    min_hops = relationship.min_hops
    max_hops = relationship.max_hops
    # shortestPath(...*...) should admit the valid zero-hop path when the
    # endpoints are the same node, unlike generic carrier-style varlen refs.
    if hop_column is not None and relationship.to_fixed_point and min_hops is None and max_hops is None:
        min_hops = 0
    include_zero_hop_seed = (
        not relationship.to_fixed_point
        and min_hops == 0
        and max_hops == 0
    )
    hops = (
        None
        if (
            min_hops is not None
            or max_hops is not None
            or relationship.to_fixed_point
        )
        else 1
    )
    if relationship.direction == "forward":
        return cast(
            ASTObject,
            e_forward(
                edge_match=edge_match,
                hops=hops,
                min_hops=min_hops,
                max_hops=max_hops,
                to_fixed_point=relationship.to_fixed_point,
                label_node_hops=hop_column,
                name=relationship.variable,
                prune_to_endpoints=prune_to_endpoints,
                include_zero_hop_seed=include_zero_hop_seed,
                relationship_scope=relationship_scope,
            ),
        )
    if relationship.direction == "reverse":
        return cast(
            ASTObject,
            e_reverse(
                edge_match=edge_match,
                hops=hops,
                min_hops=min_hops,
                max_hops=max_hops,
                to_fixed_point=relationship.to_fixed_point,
                label_node_hops=hop_column,
                name=relationship.variable,
                prune_to_endpoints=prune_to_endpoints,
                include_zero_hop_seed=include_zero_hop_seed,
                relationship_scope=relationship_scope,
            ),
        )
    return cast(
        ASTObject,
        e_undirected(
            edge_match=edge_match,
            hops=hops,
            min_hops=min_hops,
            max_hops=max_hops,
            to_fixed_point=relationship.to_fixed_point,
            label_node_hops=hop_column,
            name=relationship.variable,
            prune_to_endpoints=prune_to_endpoints,
            include_zero_hop_seed=include_zero_hop_seed,
                relationship_scope=relationship_scope,
        ),
    )


def _pattern_line_column(pattern: Sequence[PatternElement], clause: MatchClause) -> Tuple[int, int]:
    if len(pattern) == 0:
        return clause.span.line, clause.span.column
    return pattern[0].span.line, pattern[0].span.column


def _reverse_relationship_pattern(relationship: RelationshipPattern) -> RelationshipPattern:
    direction: Literal["forward", "reverse", "undirected"]
    if relationship.direction == "forward":
        direction = "reverse"
    elif relationship.direction == "reverse":
        direction = "forward"
    else:
        direction = "undirected"
    return RelationshipPattern(
        direction=direction,
        variable=relationship.variable,
        types=relationship.types,
        properties=relationship.properties,
        span=relationship.span,
        min_hops=relationship.min_hops,
        max_hops=relationship.max_hops,
        to_fixed_point=relationship.to_fixed_point,
    )


def _reverse_pattern(pattern: Sequence[PatternElement]) -> Tuple[PatternElement, ...]:
    out: List[PatternElement] = []
    for element in reversed(pattern):
        if isinstance(element, NodePattern):
            out.append(element)
        else:
            out.append(_reverse_relationship_pattern(element))
    return tuple(out)


def _merge_property_entries(
    left: Sequence[PropertyEntry],
    right: Sequence[PropertyEntry],
    *,
    line: int,
    column: int,
) -> Tuple[PropertyEntry, ...]:
    out: Dict[str, PropertyEntry] = {entry.key: entry for entry in left}
    for entry in right:
        if entry.key in out and out[entry.key].value != entry.value:
            raise _unsupported(
                "Comma-connected Cypher MATCH patterns have conflicting node filters",
                field="match",
                value=entry.key,
                line=line,
                column=column,
            )
        out[entry.key] = entry
    return tuple(out.values())


def _merge_node_patterns(
    left: NodePattern,
    right: NodePattern,
) -> NodePattern:
    line = right.span.line
    column = right.span.column
    if left.variable is None or right.variable is None or left.variable != right.variable:
        raise _unsupported(
            "Comma-connected Cypher MATCH patterns must share an explicit endpoint alias",
            field="match",
            value={"left": left.variable, "right": right.variable},
            line=line,
            column=column,
        )
    labels = tuple(dict.fromkeys(left.labels + right.labels))
    properties = _merge_property_entries(left.properties, right.properties, line=line, column=column)
    return NodePattern(
        variable=left.variable,
        labels=labels,
        properties=properties,
        span=left.span,
    )


def _node_join_alias(node: NodePattern) -> Optional[str]:
    return node.variable


def _node_can_join(left: NodePattern, right: NodePattern) -> bool:
    left_alias = _node_join_alias(left)
    right_alias = _node_join_alias(right)
    return left_alias is not None and right_alias is not None and left_alias == right_alias


def _stitch_patterns(
    left: Sequence[PatternElement],
    right: Sequence[PatternElement],
    *,
    clause: MatchClause,
) -> Tuple[PatternElement, ...]:
    if len(left) == 0:
        return tuple(right)
    if len(right) == 0:
        return tuple(left)
    left_start = cast(NodePattern, left[0])
    left_end = cast(NodePattern, left[-1])
    right_start = cast(NodePattern, right[0])
    right_end = cast(NodePattern, right[-1])

    if _node_can_join(left_end, right_start):
        merged = _merge_node_patterns(left_end, right_start)
        return tuple(left[:-1]) + (merged,) + tuple(right[1:])
    if _node_can_join(left_end, right_end):
        reversed_right = _reverse_pattern(right)
        merged = _merge_node_patterns(left_end, cast(NodePattern, reversed_right[0]))
        return tuple(left[:-1]) + (merged,) + tuple(reversed_right[1:])
    if _node_can_join(left_start, right_end):
        merged = _merge_node_patterns(right_end, left_start)
        return tuple(right[:-1]) + (merged,) + tuple(left[1:])
    if _node_can_join(left_start, right_start):
        reversed_right = _reverse_pattern(right)
        merged = _merge_node_patterns(cast(NodePattern, reversed_right[-1]), left_start)
        return tuple(reversed_right[:-1]) + (merged,) + tuple(left[1:])

    line, column = _pattern_line_column(right, clause)
    raise _unsupported(
        "Comma-separated Cypher MATCH patterns are only supported for a single linear connected path with shared endpoint aliases",
        field="match",
        value=None,
        line=line,
        column=column,
    )


def _normalized_match_pattern(clause: MatchClause) -> Tuple[PatternElement, ...]:
    if len(clause.patterns) == 0:
        return ()
    pattern = clause.patterns[0]
    for next_pattern in clause.patterns[1:]:
        pattern = _stitch_patterns(pattern, next_pattern, clause=clause)
    return tuple(pattern)


def _cartesian_node_only_patterns(clause: MatchClause) -> Optional[Tuple[NodePattern, ...]]:
    if len(clause.patterns) <= 1:
        return None
    out: List[NodePattern] = []
    for pattern in clause.patterns:
        if len(pattern) != 1 or not isinstance(pattern[0], NodePattern):
            return None
        out.append(pattern[0])
    return tuple(out)


def _match_pattern_elements(clause: MatchClause) -> Tuple[PatternElement, ...]:
    cartesian_nodes = _cartesian_node_only_patterns(clause)
    if cartesian_nodes is not None:
        return cast(Tuple[PatternElement, ...], cartesian_nodes)
    return _normalized_match_pattern(clause)


def _query_has_shortest_path_patterns(query: CypherQuery) -> bool:
    return any(
        kind == "shortestPath"
        for clause in query.matches + query.reentry_matches
        for kind in clause.resolved_pattern_alias_kinds
    )


def _pattern_node_aliases(pattern: Sequence[PatternElement]) -> Set[str]:
    return {
        cast(str, element.variable)
        for element in pattern
        if isinstance(element, NodePattern) and element.variable is not None
    }


def _is_node_connected_multi_pattern_clause(clause: MatchClause) -> bool:
    if len(clause.patterns) <= 1:
        return False
    if _cartesian_node_only_patterns(clause) is not None:
        return False
    pattern_aliases = [_pattern_node_aliases(pattern) for pattern in clause.patterns]
    if any(len(alias_set) == 0 for alias_set in pattern_aliases):
        return False
    seen = {0}
    frontier = [0]
    while frontier:
        idx = frontier.pop()
        for other_idx, other_aliases in enumerate(pattern_aliases):
            if other_idx in seen:
                continue
            if pattern_aliases[idx] & other_aliases:
                seen.add(other_idx)
                frontier.append(other_idx)
    return len(seen) == len(pattern_aliases)


def _is_connected_multi_pattern_clause(clause: MatchClause) -> bool:
    if clause.optional or len(clause.patterns) <= 1:
        return False
    if _cartesian_node_only_patterns(clause) is not None:
        return False
    try:
        _normalized_match_pattern(clause)
        return False
    except GFQLValidationError as exc:
        if "shared endpoint aliases" not in str(exc):
            return False
    pattern_aliases = [_pattern_node_aliases(pattern) for pattern in clause.patterns]
    if any(len(alias_set) == 0 for alias_set in pattern_aliases):
        return False
    seen = {0}
    frontier = [0]
    while frontier:
        idx = frontier.pop()
        for other_idx, other_aliases in enumerate(pattern_aliases):
            if other_idx in seen:
                continue
            if pattern_aliases[idx] & other_aliases:
                seen.add(other_idx)
                frontier.append(other_idx)
    return len(seen) == len(pattern_aliases)


def _binding_row_aliases_for_match(
    clause: Optional[MatchClause],
    *,
    alias_targets: Mapping[str, ASTObject],
) -> Set[str]:
    if clause is not None and any(kind == "shortestPath" for kind in clause.resolved_pattern_alias_kinds):
        return {
            alias
            for alias, target in alias_targets.items()
            if isinstance(target, ASTNode)
        }
    if clause is None or _cartesian_node_only_patterns(clause) is None:
        return set()
    if len(alias_targets) <= 1:
        return set()
    if not all(isinstance(target, ASTNode) for target in alias_targets.values()):
        return set()
    return set(alias_targets.keys())


def _binding_row_aliases_for_entity_metadata(
    clause: Optional[ReturnClause],
    *,
    alias_targets: Mapping[str, ASTObject],
) -> Set[str]:
    """Metadata needs the multiplicity-preserving binding view whenever an
    entity alias shares a projection with others; otherwise merged columns leak
    into the selected entity or the planner rejects the rewritten helper."""
    if clause is None or len(alias_targets) <= 1:
        return set()
    for item in clause.items:
        match = _CYPHER_ENTITY_METADATA_RE.search(item.expression.text)
        if match is not None and match.group(1) in alias_targets:
            return set(alias_targets.keys())
    return set()


def _binding_row_aliases_for_multi_alias_whole_row_node_projection(
    query: CypherQuery,
    *,
    clause: ReturnClause,
    alias_targets: Mapping[str, ASTObject],
) -> Set[str]:
    if query.match is None or len(query.matches) > 1 or len(alias_targets) <= 1:
        return set()
    whole_row_refs = {
        item.expression.text
        for item in clause.items
        if item.expression.text in alias_targets
    }
    if len(whole_row_refs) <= 1:
        return set()
    if not all(isinstance(alias_targets.get(alias), ASTNode) for alias in whole_row_refs):
        return set()
    return set(whole_row_refs)


def _binding_row_aliases_for_row_where(
    row_where: Optional[ExpressionText],
    *,
    alias_targets: Mapping[str, ASTObject],
    params: Optional[Mapping[str, Any]],
) -> Set[str]:
    if row_where is None:
        return set()
    hidden_refs = _reentry_scope._expr_hidden_reentry_aliases(
        row_where.text,
        alias_targets=alias_targets,
        params=params,
        field="where",
        line=row_where.span.line,
        column=row_where.span.column,
    )
    if hidden_refs:
        return set(alias_targets.keys())
    referenced = _expr_match_aliases(
        row_where.text,
        alias_targets=alias_targets,
        params=params,
        field="where",
        line=row_where.span.line,
        column=row_where.span.column,
    )
    if len(referenced) <= 1:
        return set()
    return set(alias_targets.keys())


def _first_allowed_alias(
    alias_targets: Mapping[str, ASTObject],
    allowed_match_aliases: AbstractSet[str],
    fallback_aliases: AbstractSet[str],
) -> Optional[str]:
    candidates = fallback_aliases & allowed_match_aliases
    if not candidates:
        candidates = set(allowed_match_aliases)
    for alias_name in alias_targets:
        if alias_name in candidates:
            return alias_name
    return next(iter(candidates)) if candidates else None


def _lower_match_clause_with_alias_equalities(
    clause: MatchClause,
    *,
    params: Optional[Mapping[str, Any]],
    scope_boundaries: Sequence[SourceSpan] = (),
) -> Tuple[List[ASTObject], List[WhereComparison]]:
    out: List[ASTObject] = []
    where_out: List[WhereComparison] = []
    seen_alias_kinds: Dict[str, Literal["node", "edge"]] = {}
    seen_alias_ops: Dict[str, ASTObject] = {}
    pattern = list(_match_pattern_elements(clause))
    existing_aliases: Set[str] = {
        cast(str, element.variable)
        for element in pattern
        if getattr(element, "variable", None) is not None
    }
    shortest_path_hop_columns = _shortest_path_relationship_hop_columns(clause)

    # Pre-compute last relationship index for prune_to_endpoints
    rel_indices = [i for i, el in enumerate(pattern) if isinstance(el, RelationshipPattern)]
    last_rel_idx = rel_indices[-1] if rel_indices else -1

    for idx, element in enumerate(pattern):
        if isinstance(element, NodePattern):
            alias = element.variable
            if alias is None or alias not in seen_alias_kinds:
                lowered = _lower_node(element, params=params)
                if alias is not None:
                    seen_alias_kinds[alias] = "node"
                    seen_alias_ops[alias] = lowered
                out.append(lowered)
                continue
            if seen_alias_kinds[alias] != "node":
                raise _unsupported(
                    "Cypher duplicate aliases across node/relationship kinds are not supported",
                    field="alias",
                    value=alias,
                    line=element.span.line,
                    column=element.span.column,
                )
            previous = seen_alias_ops[alias]
            if not isinstance(previous, ASTNode):
                raise _unsupported(
                    "Cypher duplicate aliases across node/relationship kinds are not supported",
                    field="alias",
                    value=alias,
                    line=element.span.line,
                    column=element.span.column,
                )
            rewritten_alias = _fresh_temp_name(existing_aliases, f"__cypher_aliasdup_{alias}")
            previous._name = rewritten_alias
            seen_alias_kinds[rewritten_alias] = "node"
            seen_alias_ops[rewritten_alias] = previous
            lowered = _lower_node(element, params=params)
            seen_alias_ops[alias] = lowered
            out.append(lowered)
            where_out.append(
                compare(col(alias, NODE_IDENTITY_COLUMN), "==", col(rewritten_alias, NODE_IDENTITY_COLUMN))
            )
            continue

        alias = element.variable
        if alias is not None and alias in seen_alias_kinds:
            raise _unsupported(
                "Cypher duplicate relationship aliases are not yet supported",
                field="alias",
                value=alias,
                line=element.span.line,
                column=element.span.column,
            )
        if alias is not None:
            seen_alias_kinds[alias] = "edge"
        hop_col = shortest_path_hop_columns.get(
            (
                element.span.line,
                element.span.column,
                element.span.end_line,
                element.span.end_column,
                element.span.start_pos,
                element.span.end_pos,
            )
        )
        is_varlen = _is_variable_length_relationship_pattern(element)
        relationship_scope = sum(
            element.span.start_pos >= boundary.end_pos
            for boundary in scope_boundaries
        )
        lowered_edge = _lower_relationship(
            element,
            params=params,
            prune_to_endpoints=is_varlen and idx < last_rel_idx,
            hop_column=hop_col,
            relationship_scope=relationship_scope,
        )
        if alias is not None:
            seen_alias_ops[alias] = lowered_edge
        out.append(lowered_edge)

    return out, where_out


def _duplicate_node_aliases(match: Optional[MatchClause]) -> Set[str]:
    if match is None:
        return set()
    counts: Dict[str, int] = {}
    for element in _match_pattern_elements(match):
        if isinstance(element, NodePattern) and element.variable is not None:
            counts[element.variable] = counts.get(element.variable, 0) + 1
    return {alias for alias, count in counts.items() if count > 1}


def _seed_node_bindings(matches: Sequence[MatchClause]) -> Dict[str, NodePattern]:
    out: Dict[str, NodePattern] = {}
    for clause in matches:
        for pattern in clause.patterns:
            if len(pattern) != 1 or not isinstance(pattern[0], NodePattern):
                raise _unsupported(
                    "Only node-only pre-binding MATCH clauses are supported before the final connected MATCH in this phase",
                    field="match",
                    value=None,
                    line=clause.span.line,
                    column=clause.span.column,
                )
            node = pattern[0]
            if node.variable is None:
                raise _unsupported(
                    "Pre-binding MATCH clauses currently require explicit node aliases",
                    field="match",
                    value=None,
                    line=node.span.line,
                    column=node.span.column,
                )
            existing = out.get(node.variable)
            out[node.variable] = node if existing is None else _merge_node_patterns(existing, node)
    return out


def _apply_seed_node_bindings(
    clause: MatchClause,
    *,
    seed_bindings: Mapping[str, NodePattern],
) -> MatchClause:
    if not seed_bindings:
        return clause
    pattern = list(_normalized_match_pattern(clause))
    seen: Set[str] = set()
    updated: List[PatternElement] = []
    for element in pattern:
        alias = element.variable if isinstance(element, NodePattern) else None
        if isinstance(element, NodePattern) and alias is not None and alias in seed_bindings:
            updated.append(_merge_node_patterns(seed_bindings[alias], element))
            seen.add(alias)
        else:
            updated.append(element)
    unused = set(seed_bindings) - seen
    if unused:
        raise _unsupported(
            "Earlier MATCH-bound aliases must participate in the final connected MATCH pattern in this phase",
            field="match",
            value=sorted(unused),
            line=clause.span.line,
            column=clause.span.column,
        )
    return MatchClause(
        patterns=(tuple(updated),),
        span=clause.span,
        optional=clause.optional,
        pattern_aliases=clause.pattern_aliases[-1:] if clause.pattern_aliases else (),
        pattern_alias_kinds=clause.resolved_pattern_alias_kinds[-1:] if clause.patterns else (),
    )


def _merge_non_optional_match_clauses(matches: Sequence[MatchClause]) -> MatchClause:
    if not matches:
        raise ValueError("Expected at least one MATCH clause to merge")
    merged_patterns: List[Tuple[PatternElement, ...]] = []
    merged_aliases: List[Optional[str]] = []
    merged_alias_kinds: List[PathPatternKind] = []
    merged_where: Optional[WhereClause] = None
    last_idx = len(matches) - 1
    for idx, clause in enumerate(matches):
        if clause.optional:
            raise _unsupported(
                "Cypher sequential MATCH merge currently supports only non-optional MATCH clauses",
                field="match",
                value=None,
                line=clause.span.line,
                column=clause.span.column,
            )
        if clause.where is not None:
            if idx != last_idx:
                raise _unsupported(
                    "Cypher WHERE on intermediate MATCH clauses is not yet supported for sequential MATCH merge",
                    field="where",
                    value=None,
                    line=clause.where.span.line,
                    column=clause.where.span.column,
                )
            merged_where = clause.where
        merged_patterns.extend(clause.patterns)
        if clause.pattern_aliases and len(clause.pattern_aliases) == len(clause.patterns):
            merged_aliases.extend(clause.pattern_aliases)
        else:
            merged_aliases.extend([None] * len(clause.patterns))
        merged_alias_kinds.extend(clause.resolved_pattern_alias_kinds)
    return MatchClause(
        patterns=tuple(merged_patterns),
        span=matches[-1].span,
        optional=False,
        pattern_aliases=tuple(merged_aliases),
        where=merged_where,
        pattern_alias_kinds=tuple(merged_alias_kinds),
    )


def _merged_match_clause(query: CypherQuery) -> Optional[MatchClause]:
    if not query.matches:
        return None
    if len(query.matches) == 1:
        return query.matches[0]
    try:
        seed_bindings = _seed_node_bindings(query.matches[:-1])
    except GFQLValidationError as exc:
        if "Only node-only pre-binding MATCH clauses are supported before the final connected MATCH in this phase" not in str(exc):
            raise
        return _merge_non_optional_match_clauses(query.matches)
    return _apply_seed_node_bindings(query.matches[-1], seed_bindings=seed_bindings)


def _match_clause_aliases(clause: MatchClause) -> Set[str]:
    return {
        cast(str, element.variable)
        for element in _match_pattern_elements(clause)
        if getattr(element, "variable", None) is not None
    }


def _match_clause_aliases_raw(clause: MatchClause) -> Set[str]:
    return {
        cast(str, element.variable)
        for pattern in clause.patterns
        for element in pattern
        if getattr(element, "variable", None) is not None
    }


def _single_node_seed_alias(clause: MatchClause) -> Optional[str]:
    if clause.optional or len(clause.patterns) != 1:
        return None
    pattern = clause.patterns[0]
    if len(pattern) != 1 or not isinstance(pattern[0], NodePattern):
        return None
    return pattern[0].variable


def _alias_target(ops: Sequence[ASTObject]) -> Dict[str, ASTObject]:
    targets: Dict[str, ASTObject] = {}
    for op in ops:
        alias = getattr(op, "_name", None)
        if alias is None:
            continue
        if alias in targets:
            raise GFQLValidationError(
                ErrorCode.E108,
                f"Duplicate Cypher alias '{alias}' is not yet supported",
                field="alias",
                value=alias,
                suggestion="Use unique aliases per node/relationship pattern.",
                language="cypher",
            )
        targets[alias] = op
    return targets


def _target_filter_dict(target: ASTObject) -> Optional[Dict[str, Any]]:
    if isinstance(target, ASTNode):
        return cast(Optional[Dict[str, Any]], target.filter_dict)
    if isinstance(target, ASTEdge):
        return cast(Optional[Dict[str, Any]], target.edge_match)
    raise _unsupported(
        "Only node and edge aliases are supported in Cypher MATCH lowering",
        field="alias",
        value=type(target).__name__,
        line=1,
        column=1,
    )


def _set_target_filter_dict(target: ASTObject, filter_dict: Dict[str, Any]) -> None:
    if isinstance(target, ASTNode):
        target.filter_dict = filter_dict
        return
    if isinstance(target, ASTEdge):
        target.edge_match = filter_dict
        return
    raise _unsupported(
        "Only node and edge aliases are supported in Cypher MATCH lowering",
        field="alias",
        value=type(target).__name__,
        line=1,
        column=1,
    )


def _predicate_value(op: str, value: Any) -> Any:
    if isinstance(value, (list, tuple, set, frozenset, dict)):
        # openCypher (#1905): a scalar property is never EQUAL to a list/map, and a
        # filter_dict list means membership -- so `= $list` must not push as one.
        if op == "==":
            return never_match()
        if op == "!=":
            return notna()
    if op == "==":
        if isinstance(value, pd.Timestamp) and value.nanosecond:
            raise ValueError("Timestamp equality requires microsecond precision or coarser")
        return never_match() if value is None else eq(value) if isinstance(value, date) or (isinstance(value, time) and value.tzinfo is None) else value
    if op == "!=":
        return ne(value)
    if op == "<":
        return lt(value)
    if op == "<=":
        return le(value)
    if op == ">":
        return gt(value)
    if op == ">=":
        return ge(value)
    if op == "is_null":
        return isna()
    if op == "is_not_null":
        return notna()
    if op == "contains":
        if not isinstance(value, str):
            return always_null()
        return str_contains(value, regex=False, na=False, nonstring="null")
    if op == "starts_with":
        if not isinstance(value, str):
            return always_null()
        return startswith(value, na=False, nonstring="null")
    if op == "ends_with":
        if not isinstance(value, str):
            return always_null()
        return endswith(value, na=False, nonstring="null")
    if op == "regex":
        # openCypher/neo4j `=~`: Java-regex, full-string/anchored match → fullmatch.
        # Inline flags in the pattern (e.g. `(?i)`) are honored by the regex engine.
        return never_match() if value is None else fullmatch(str(value), na=False)
    raise ValueError(f"Unsupported predicate op: {op}")


def _alias_table(
    target: ASTObject,
    *,
    alias: str,
    line: int,
    column: int,
    semantic_entity_kinds: Optional[Mapping[str, Literal["node", "edge", "scalar"]]] = None,
) -> str:
    if semantic_entity_kinds is not None:
        semantic_kind = semantic_entity_kinds.get(alias)
        if semantic_kind == "node":
            return "nodes"
        if semantic_kind == "edge":
            return "edges"
        # A projection alias can shadow a MATCH alias name (for example,
        # `RETURN a.id IS NOT NULL AS a`) while the source alias `a` is still a
        # node/edge target in the current match context. In that case, defer to
        # the structural AST target below instead of hard-failing on the
        # projected scalar alias kind.
    if isinstance(target, ASTNode):
        return "nodes"
    if isinstance(target, ASTEdge):
        return "edges"
    raise _unsupported(
        "Only node and edge aliases are supported in Cypher row projections",
        field="return.alias",
        value=alias,
        line=line,
        column=column,
    )


def lower_match_clause(
    clause: MatchClause,
    *,
    params: Optional[Mapping[str, Any]] = None,
) -> List[ASTObject]:
    out: List[ASTObject] = []
    elements = list(_match_pattern_elements(clause))
    relationships = [
        (i, el) for i, el in enumerate(elements) if isinstance(el, RelationshipPattern)
    ]
    last_rel_idx = relationships[-1][0] if relationships else -1
    for i, element in enumerate(elements):
        if isinstance(element, NodePattern):
            out.append(_lower_node(element, params=params))
        else:
            # Prune intermediate graph after variable-length hops that are
            # not the last relationship in a connected pattern, so the next
            # hop only expands from the wavefront endpoints.
            is_varlen = _is_variable_length_relationship_pattern(element)
            is_nonterminal = i < last_rel_idx
            out.append(_lower_relationship(
                element,
                params=params,
                prune_to_endpoints=is_varlen and is_nonterminal,
            ))
    return out


def _shortest_path_relationship_hop_columns(clause: MatchClause) -> Dict[Tuple[int, int, int, int, int, int], str]:
    out: Dict[Tuple[int, int, int, int, int, int], str] = {}
    pattern_aliases = clause.pattern_aliases or tuple(None for _ in clause.patterns)
    pattern_kinds = clause.resolved_pattern_alias_kinds
    for alias, pattern, kind in zip(pattern_aliases, clause.patterns, pattern_kinds):
        if alias is None or kind != "shortestPath":
            continue
        for element in pattern:
            if isinstance(element, RelationshipPattern):
                span = element.span
                out[(span.line, span.column, span.end_line, span.end_column, span.start_pos, span.end_pos)] = (
                    shortest_path_hops_column(alias)
                )
    return out
