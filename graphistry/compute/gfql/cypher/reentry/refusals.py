"""Compile-time refusals for ``MATCH`` after ``WITH`` shapes whose answers ignore the carried rows."""
from __future__ import annotations

from typing import Set

from graphistry.compute.gfql.cypher.ast import CypherQuery, MatchClause, NodePattern
from graphistry.compute.gfql.cypher.lowering import _unsupported_at_span


def _node_aliases(clause: MatchClause) -> Set[str]:
    return {
        element.variable
        for pattern in clause.patterns
        for element in pattern
        if isinstance(element, NodePattern) and element.variable is not None
    }


def _all_nodes_prefix(query: CypherQuery) -> bool:
    """``MATCH (a) WITH a``: every node is carried once, so starting from the carried nodes changes nothing."""
    if len(query.matches) != 1 or query.where is not None or query.unwinds:
        return False
    clause, stage = query.matches[0], query.with_stages[0]
    if clause.optional or clause.where is not None or len(clause.patterns) != 1 or len(clause.patterns[0]) != 1:
        return False
    node = clause.patterns[0][0]
    return (
        isinstance(node, NodePattern) and not node.labels and not node.properties
        and stage.where is None and stage.skip is None and stage.limit is None
    )


def unjoined_reentry_refusal(query: CypherQuery) -> "tuple[str, str, MatchClause] | None":
    """``(construct, workaround, clause)`` for the first ``MATCH`` after ``WITH`` that would answer wrong."""
    bound: Set[str] = set().union(*(_node_aliases(clause) for clause in query.matches))
    for index, clause in enumerate(query.reentry_matches):
        if index >= len(query.with_stages):
            return None
        carried = {item.expression.text.strip() for item in query.with_stages[index].clause.items} & bound
        bound |= _node_aliases(clause)
        if not carried:
            continue
        if any(kind != "pattern" for kind in clause.resolved_pattern_alias_kinds):
            return ("shortestPath", "bind both endpoints and the path in one MATCH without the WITH in between", clause)
        nodes_only = len(clause.patterns) > 1 and all(len(pattern) == 1 for pattern in clause.patterns)
        if nodes_only and carried & _node_aliases(clause) and not (index == 0 and _all_nodes_prefix(query)):
            return ("comma-separated node patterns", "list the node patterns in the MATCH before the WITH", clause)
        first = clause.patterns[0][0]
        starts_elsewhere = not (isinstance(first, NodePattern) and first.variable in carried)
        if clause.optional and index > 0 and starts_elsewhere and carried & _node_aliases(clause):
            return (
                "OPTIONAL MATCH that does not start at the carried node after a second WITH",
                "start the OPTIONAL MATCH pattern at the carried node", clause,
            )
    return None


def reject_unjoined_reentry(query: CypherQuery) -> None:
    refusal = unjoined_reentry_refusal(query)
    if refusal is None:
        return
    construct, workaround, clause = refusal
    raise _unsupported_at_span(
        f"Cypher MATCH after WITH does not yet support {construct}; {workaround}",
        field="match",
        value=construct,
        span=clause.span,
    )
