"""Flatten safe carried-endpoint rebind shapes into a single MATCH (#1341).

When a query carries whole-row aliases through a single ``WITH`` and the
trailing ``MATCH`` re-binds only carried aliases as node variables (e.g. LDBC
SNB IC1 ``WITH p, friend MATCH path = shortestPath((p)-[:KNOWS*]-(friend))``),
the WITH stage is semantically a no-op: the same patterns can run as
comma-separated patterns in a single MATCH clause. This module recognizes
that narrow shape and returns an equivalent reentry-free query that the
existing single-MATCH lowering paths (including two-endpoint
``shortestPath``) can compile directly.

The transformation is intentionally narrow: any aggregation, alias rename,
DISTINCT, ORDER BY, SKIP, LIMIT, WHERE on the WITH stage, multiple WITH /
trailing MATCH stages, UNWINDs, OPTIONAL on either MATCH, a fresh node
alias on the trailing pattern, a trailing pattern with no
``RelationshipPattern``, or non-bare projection items disqualify the
pattern. (Fresh relationship and path aliases on the trailing MATCH are
admitted — they are bound after the WITH and legitimately in scope.)
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import TYPE_CHECKING, Dict, List, Optional, Set, Tuple

from graphistry.compute.ast import drop_cols
from graphistry.compute.chain import Chain
from graphistry.compute.exceptions import GFQLValidationError

from graphistry.compute.gfql.cypher.ast import (
    CypherQuery,
    ExpressionText,
    MatchClause,
    NodePattern,
    PatternElement,
    ProjectionStage,
    RelationshipPattern,
    ReturnClause,
    ReturnItem,
)
from graphistry.compute.gfql.identifiers import identifier_tokens, is_bare_identifier
from graphistry.compute.gfql.same_path_types import NODE_IDENTITY_COLUMN

if TYPE_CHECKING:
    from graphistry.compute.gfql.cypher.lowering import CompiledCypherQuery

# flattened query, the stage WHERE still to apply, added grouping keys, and the query for the general route
_Folded = Tuple[CypherQuery, Optional[ExpressionText], Tuple[str, ...], Optional[CypherQuery]]


def _bare_carry_aliases(clause: ReturnClause) -> Optional[Set[str]]:
    """Alias set when every projection item is an unaliased bare identifier, else None."""
    aliases: Set[str] = set()
    for item in clause.items:
        if item.alias is not None:
            return None
        text = item.expression.text.strip()
        if not is_bare_identifier(text):
            return None
        aliases.add(text)
    return aliases


def _pure_carry_aliases(stage: ProjectionStage) -> Optional[Set[str]]:
    """Return the carried alias set if the WITH stage is a pure bare carry, else None."""
    if stage.where is not None:
        return None
    if _stage_reshapes_rows(stage):
        return None
    return _bare_carry_aliases(stage.clause)


def _node_aliases(pattern: Tuple[PatternElement, ...]) -> Set[str]:
    out: Set[str] = set()
    for el in pattern:
        if isinstance(el, NodePattern) and el.variable is not None:
            out.add(el.variable)
    return out


def _all_pattern_aliases(pattern: Tuple[PatternElement, ...]) -> Set[str]:
    """Return every variable bound by the pattern: node and relationship aliases."""
    out: Set[str] = set()
    for el in pattern:
        if isinstance(el, (NodePattern, RelationshipPattern)) and el.variable is not None:
            out.add(el.variable)
    return out


def _normalized_aliases(
    aliases: Tuple[Optional[str], ...],
    patterns: Tuple[Tuple[PatternElement, ...], ...],
) -> Tuple[Optional[str], ...]:
    if aliases:
        return aliases
    return tuple(None for _ in patterns)


def flatten_pure_carry_optional_reentry(query: CypherQuery) -> Optional[CypherQuery]:
    """Flatten ``MATCH ... WITH <pure carry> OPTIONAL MATCH ...`` to its WITH-less form.

    Admits only a scope-preserving WITH (bare carry of every prefix-bound alias),
    all-OPTIONAL trailing matches, and trailing patterns that share a node alias with
    the aliases known before them. Per-clause reentry WHEREs move onto their clause.
    """
    if not query.reentry_matches:
        return None
    if len(query.with_stages) != 1:
        return None
    if len(query.matches) != 1:
        return None
    if query.unwinds or query.reentry_unwinds:
        return None
    if query.call is not None or query.row_sequence:
        return None

    prefix_match = query.matches[0]
    if prefix_match.optional:
        return None
    if not all(m.optional for m in query.reentry_matches):
        return None

    carried = _pure_carry_aliases(query.with_stages[0])
    if carried is None or not carried:
        return None

    prefix_aliases: Set[str] = set()
    for pattern in prefix_match.patterns:
        prefix_aliases.update(_all_pattern_aliases(pattern))
    if prefix_match.pattern_aliases:
        prefix_aliases.update(
            alias for alias in prefix_match.pattern_aliases if alias is not None
        )
    with_carries_every_prefix_bound_alias = carried == prefix_aliases
    if not with_carries_every_prefix_bound_alias:
        return None

    reentry_wheres = query.reentry_wheres or tuple(None for _ in query.reentry_matches)
    if len(reentry_wheres) != len(query.reentry_matches):
        return None

    known_aliases: Set[str] = set(prefix_aliases)
    trailing_matches = []
    for trailing_match, reentry_where in zip(query.reentry_matches, reentry_wheres):
        trailing_node_aliases: Set[str] = set()
        for pattern in trailing_match.patterns:
            trailing_node_aliases.update(_node_aliases(pattern))
        if not (trailing_node_aliases & known_aliases):
            return None
        if reentry_where is not None:
            if trailing_match.where is not None:
                return None
            trailing_match = replace(trailing_match, where=reentry_where)
        trailing_matches.append(trailing_match)
        for pattern in trailing_match.patterns:
            known_aliases.update(_all_pattern_aliases(pattern))

    return replace(
        query,
        matches=(prefix_match, *trailing_matches),
        # As the parser does for the WITH-less form: the last clause's WHERE is the query's.
        where=next((m.where for m in reversed(trailing_matches) if m.where is not None), query.where),
        with_stages=(),
        reentry_matches=(),
        reentry_wheres=(),
        reentry_unwinds=(),
    )


def flatten_carried_endpoint_rebind(query: CypherQuery) -> Optional[CypherQuery]:
    """Return a flattened equivalent if the query matches the narrow shape.

    Narrow shape:
    - exactly one prefix MATCH and one trailing MATCH
    - exactly one WITH stage that is a pure bare-alias carry (no DISTINCT,
      no aggregation, no rename, no WHERE/ORDER BY/SKIP/LIMIT)
    - no UNWIND (prefix or trailing), no CALL, no row sequence,
      no OPTIONAL on the trailing MATCH, no reentry WHEREs
    - every node alias bound by trailing patterns is among the carried set
    - every carried alias was bound by the prefix MATCH
    """
    if not query.reentry_matches or len(query.reentry_matches) != 1:
        return None
    if len(query.with_stages) != 1:
        return None
    if len(query.matches) != 1:
        return None
    if query.unwinds or query.reentry_unwinds:
        return None
    if query.call is not None or query.row_sequence:
        return None
    if query.reentry_wheres and any(w is not None for w in query.reentry_wheres):
        return None

    prefix_match = query.matches[0]
    trailing_match = query.reentry_matches[0]
    if prefix_match.optional or trailing_match.optional:
        return None

    carried = _pure_carry_aliases(query.with_stages[0])
    if carried is None or not carried:
        return None

    # Each trailing pattern must:
    # - bind only carried aliases (no fresh aliases)
    # - add structural constraints (at least one relationship pattern); a pure
    #   single-node re-reference like ``MATCH (a) RETURN a`` after ``WITH a``
    #   would create a redundant alias binding that downstream lowering
    #   rejects, and the existing reentry path handles such no-op trailing
    #   patterns natively.
    for pattern in trailing_match.patterns:
        if not _node_aliases(pattern).issubset(carried):
            return None
        if not any(isinstance(el, RelationshipPattern) for el in pattern):
            return None

    prefix_aliases: Set[str] = set()
    for pattern in prefix_match.patterns:
        prefix_aliases.update(_all_pattern_aliases(pattern))
    # Path aliases (``MATCH path = (a)-->(b)``) live on
    # ``MatchClause.pattern_aliases`` — also a prefix-bound alias that WITH
    # can drop, so include them too for the equality boundary.
    if prefix_match.pattern_aliases:
        prefix_aliases.update(
            alias for alias in prefix_match.pattern_aliases if alias is not None
        )
    # Require equality across node, relationship, AND path aliases. When WITH
    # drops a prefix-bound alias of any kind, post-WITH references must
    # surface as the existing reentry path's scope-rejection rather than
    # silently re-admitting through the merged single MATCH (e.g.
    # ``MATCH (a)-[r:R]->(b) WITH a, b MATCH (b)-[:S]->(a) RETURN r.weight``
    # would leak ``r``; ``MATCH path = (a)-->(b) WITH a, b MATCH ... RETURN
    # length(path)`` would leak ``path``).
    if carried != prefix_aliases:
        return None

    # Per ``parser.py`` (the top-level WHERE between MATCH and WITH is
    # mirrored onto ``match_clauses[-1].where``), checking ``prefix_match.where``
    # covers both ``query.where`` and an inline MATCH WHERE for the prefix.
    # The trailing-MATCH branch below is defensive: post-WITH WHEREs are
    # routed by the parser to ``reentry_wheres`` (already disqualified above),
    # so ``trailing_match.where`` is None for parser-produced queries; the
    # check guards AST-built inputs.
    if prefix_match.where is not None and trailing_match.where is not None:
        return None
    inline_where = prefix_match.where if prefix_match.where is not None else trailing_match.where

    new_patterns = prefix_match.patterns + trailing_match.patterns
    new_pattern_aliases = (
        _normalized_aliases(prefix_match.pattern_aliases, prefix_match.patterns)
        + _normalized_aliases(trailing_match.pattern_aliases, trailing_match.patterns)
    )
    new_pattern_alias_kinds = (
        prefix_match.resolved_pattern_alias_kinds
        + trailing_match.resolved_pattern_alias_kinds
    )
    merged = MatchClause(
        patterns=new_patterns,
        span=prefix_match.span,
        optional=prefix_match.optional,
        pattern_aliases=new_pattern_aliases,
        where=inline_where,
        pattern_alias_kinds=new_pattern_alias_kinds,
    )
    return replace(
        query,
        matches=(merged,),
        with_stages=(),
        reentry_matches=(),
        reentry_wheres=(),
        reentry_unwinds=(),
    )


def flatten_terminal_with_over_optional(
    query: CypherQuery,
) -> Optional[_Folded]:
    """Rewrite terminal ``WITH`` over OPTIONAL MATCH onto the left-join lowering.

    Returns the WITH-free query plus the stage ``WHERE`` for the caller to apply as a
    post-join binding-row filter, or None to leave the query on its typed-decline path.
    """
    if not _is_terminal_with_over_optional_match(query):
        return None
    stage = query.with_stages[0]
    if _stage_reshapes_rows(stage) or query.return_.distinct:
        return None
    match_aliases = _match_clause_aliases(query)
    carried = _bare_carry_aliases(stage.clause)
    if carried is not None and carried and carried <= match_aliases:
        return _query_without_pure_carry_stage(query, stage, carried, match_aliases)
    return _query_with_terminal_stage_folded_into_return(query, stage, match_aliases)


def _is_terminal_with_over_optional_match(query: CypherQuery) -> bool:
    """One trailing WITH stage over a non-optional lead MATCH plus at least one OPTIONAL MATCH."""
    if query.reentry_matches or query.unwinds or query.call is not None or query.row_sequence:
        return False
    if len(query.with_stages) != 1:
        return False
    if not query.matches or query.matches[0].optional:
        return False
    return any(m.optional for m in query.matches)


def _stage_reshapes_rows(stage: ProjectionStage) -> bool:
    return (
        stage.order_by is not None
        or stage.skip is not None
        or stage.limit is not None
        or stage.clause.distinct
    )


def _match_clause_aliases(query: CypherQuery) -> Set[str]:
    aliases: Set[str] = set()
    for m in query.matches:
        for pattern in m.patterns:
            aliases.update(_all_pattern_aliases(pattern))
    return aliases


def _referenced_aliases(text: str, candidates: Set[str]) -> Set[str]:
    return identifier_tokens(text) & candidates


def _query_without_pure_carry_stage(
    query: CypherQuery,
    stage: ProjectionStage,
    carried: Set[str],
    match_aliases: Set[str],
) -> Optional[_Folded]:
    """Drop a bare-alias carry stage, handing its WHERE back as a post-join row filter."""
    downstream_texts = [item.expression.text for item in query.return_.items]
    if query.order_by is not None:
        downstream_texts.extend(item.expression.text for item in query.order_by.items)
    if stage.where is not None:
        downstream_texts.append(stage.where.text)
    for text in downstream_texts:
        if not _referenced_aliases(text, match_aliases) <= carried:
            return None
    flattened = replace(query, with_stages=())
    return flattened, stage.where, (), flattened


def _query_with_terminal_stage_folded_into_return(
    query: CypherQuery,
    stage: ProjectionStage,
    match_aliases: Set[str],
) -> Optional[_Folded]:
    """Fold a stage that RETURN passes through unchanged into the RETURN clause itself."""
    if stage.where is not None:
        return None
    stage_items: Dict[str, ReturnItem] = {}
    bare_carries: Set[str] = set()
    for item in stage.clause.items:
        name = item.alias or item.expression.text
        text = item.expression.text.strip()
        if name in stage_items:
            return None
        stage_items[name] = item
        if item.alias is None and is_bare_identifier(text) and text in match_aliases:
            bare_carries.add(name)
    try:
        aggregates = {name for name, item in stage_items.items() if _calls_an_aggregate(item.expression.text)}
    except GFQLValidationError:
        return None
    returned = {item.expression.text.strip() for item in query.return_.items}
    # a carried alias is still read when RETURN takes one of its properties
    consumed = returned | ({text.split(".", 1)[0] for text in returned if "." in text} & bare_carries)
    # an unread aggregate does not change the groups while another is read
    if aggregates and not aggregates & consumed:
        return None
    new_items = []
    for ret_item in query.return_.items:
        text = ret_item.expression.text.strip()
        if text in stage_items:
            if text in bare_carries and aggregates:
                return None
            src = stage_items[text]
            new_items.append(replace(src, alias=ret_item.alias if ret_item.alias is not None else src.alias))
            continue
        parts = text.split(".")
        if len(parts) == 2 and parts[0] in bare_carries and is_bare_identifier(parts[1]):
            new_items.append(ret_item)
            continue
        return None
    hidden: List[str] = []
    if aggregates:
        # WITH groups by every other item: carry the ones RETURN does not show, and drop them afterwards
        nodes = set().union(*(_node_aliases(pattern) for match in query.matches for pattern in match.patterns))
        if not bare_carries <= nodes:
            return None  # binding rows carry no per-edge identity to group a relationship by
        shown = {item.alias or item.expression.text for item in new_items}
        taken = shown | set(stage_items)
        for name, item in stage_items.items():
            if name in aggregates or (name in returned and name not in bare_carries):
                continue
            expression = item.expression
            if name in bare_carries:  # a carried node groups by identity, whatever RETURN reads of it
                expression = replace(expression, text=f"{name}.{NODE_IDENTITY_COLUMN}")
            key = name
            if name in bare_carries or name in shown:
                key = "__cypher_group_key__"
                while key in taken:
                    key += "_"
            taken.add(key)
            hidden.append(key)
            new_items.append(ReturnItem(expression, key, item.span))
    folded = replace(
        query,
        with_stages=(),
        return_=replace(stage.clause, kind="return", items=tuple(new_items)),
    )
    # the general route cannot drop an added key, so it gets the query without them, and only where no
    # key was unread: what it served before keys were added
    general = None if aggregates and not set(stage_items) - aggregates <= consumed else replace(
        folded, return_=replace(folded.return_, items=tuple(new_items[:len(new_items) - len(hidden)])))
    return folded, None, tuple(hidden), general


def _calls_an_aggregate(expression_text: str) -> bool:
    """Whether the parsed expression calls an aggregate; a name inside a string or backticks is not a call."""
    from graphistry.compute.gfql.cypher.lowering import _contains_aggregate_call, _parse_row_expr

    return _contains_aggregate_call(
        _parse_row_expr(expression_text, allow_missing_params=True, field="with", line=1, column=1))


def drop_hidden_keys(compiled: CompiledCypherQuery, hidden: Tuple[str, ...]) -> CompiledCypherQuery:
    """Remove the grouping keys a folded WITH stage added that RETURN does not show."""
    extras = compiled.execution_extras
    if not hidden or extras is None or extras.connected_optional_match is None:
        return compiled
    plan = extras.connected_optional_match
    post_join = Chain([*plan.post_join_chain.chain, drop_cols(list(hidden))])
    return replace(compiled, execution_extras=replace(
        extras, connected_optional_match=replace(plan, post_join_chain=post_join)))


def flatten_pure_carry_terminal_with_nonoptional(query: CypherQuery) -> Optional[CypherQuery]:
    """Drop a terminal pure bare-alias WITH carry over non-OPTIONAL matches.

    ``MATCH (a)-->(b) WITH a RETURN a.id`` is row-equivalent to the WITH-less
    form; the row-column pipeline would collapse binding-row multiplicity, so
    fold the no-op stage away and let the (multiplicity-correct) direct
    projection lowering serve it. Renames, WHERE, DISTINCT, ORDER/SKIP/LIMIT,
    or references to non-carried aliases downstream disqualify."""
    if query.reentry_matches or query.unwinds or query.call is not None or query.row_sequence:
        return None
    if len(query.with_stages) != 1:
        return None
    if not query.matches or any(m.optional for m in query.matches):
        return None
    if query.return_.distinct:
        return None
    stage = query.with_stages[0]
    carried = _pure_carry_aliases(stage)
    if carried is None or not carried:
        return None
    match_aliases: Set[str] = set()
    for m in query.matches:
        for pattern in m.patterns:
            match_aliases.update(_all_pattern_aliases(pattern))
    if not carried <= match_aliases:
        return None
    downstream_texts = [item.expression.text for item in query.return_.items]
    if query.order_by is not None:
        downstream_texts.extend(item.expression.text for item in query.order_by.items)
    for text in downstream_texts:
        referenced = {
            tok for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text)
            if tok in match_aliases
        }
        if not referenced <= carried:
            return None
    return replace(query, with_stages=())
