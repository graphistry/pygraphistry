"""Aggregate shapes the general Cypher lowering cannot null-extend after OPTIONAL MATCH."""
from __future__ import annotations

import re
from typing import TYPE_CHECKING, List, Optional, Sequence, Set, Tuple

from graphistry.compute.gfql.cypher.ast import CypherQuery, NodePattern, RelationshipPattern
from graphistry.compute.gfql.expr_parser import GFQLExprParseError, collect_identifiers, parse_expr

if TYPE_CHECKING:
    from graphistry.compute.gfql.cypher.lowering import _AggregateSpec, _PostAggregateExprPlan


# An alias or a property of one: null on the null-extended row, so the lowering may drop that row.
_NULL_ON_THE_NULL_ROW = re.compile(r"\s*[A-Za-z_]\w*(\s*\.\s*[A-Za-z_]\w*)?\s*")


def _required_match_aliases(query: CypherQuery) -> Set[str]:
    aliases: Set[str] = set()
    for clause in query.matches:
        if clause.optional:
            continue
        for pattern in clause.patterns:
            for element in pattern:
                if isinstance(element, (NodePattern, RelationshipPattern)) and element.variable is not None:
                    aliases.add(element.variable)
    return aliases


def _reads_alias(expr_text: str, aliases: Set[str]) -> bool:
    try:
        identifiers = collect_identifiers(parse_expr(expr_text))
    except GFQLExprParseError:
        return True
    return any(
        identifier == alias or identifier.startswith(f"{alias}.")
        for identifier in identifiers
        for alias in aliases
    )


def aggregate_shape_needs_null_extension_this_lowering_lacks(
    item_aggregate_specs: Sequence[Optional["_AggregateSpec"]],
    item_post_aggregate_plans: Sequence[Optional[Tuple[List["_AggregateSpec"], "_PostAggregateExprPlan"]]],
    *,
    query: CypherQuery,
) -> bool:
    """Grouped shapes (their group rows vanish), ``count(*)`` (the null row itself counts), or an aggregate
    over a required-MATCH alias (its unmatched rows vanish, so ``count(a) > 0`` would read an empty table), or
    over an expression that is not null on the null row (``count(coalesce(b.id, 0)) > 0`` would miss that row)."""
    has_group_keys = any(
        spec is None and plan_entry is None
        for spec, plan_entry in zip(item_aggregate_specs, item_post_aggregate_plans)
    )
    all_aggregate_specs = [spec for spec in item_aggregate_specs if spec is not None] + [
        inner_spec
        for plan_entry in item_post_aggregate_plans
        if plan_entry is not None
        for inner_spec in plan_entry[0]
    ]
    has_count_star = any(
        spec.func == "count" and spec.expr_text is None and not spec.distinct
        for spec in all_aggregate_specs
    )
    if has_group_keys or has_count_star:
        return True
    required_aliases = _required_match_aliases(query)
    return any(
        spec.expr_text is not None
        and (
            _reads_alias(spec.expr_text, required_aliases)
            or not _NULL_ON_THE_NULL_ROW.fullmatch(spec.expr_text)
        )
        for spec in all_aggregate_specs
    )
