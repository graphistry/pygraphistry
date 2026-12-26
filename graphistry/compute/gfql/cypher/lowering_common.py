"""Errors, temporary names and token regexes shared by the Cypher lowering modules."""
from __future__ import annotations

import re
from typing import Any, Callable, List, Sequence, Set

from graphistry.compute.exceptions import ErrorCode, GFQLValidationError
from graphistry.compute.gfql.cypher.ast import MatchClause, SourceSpan


_CYPHER_PARAM_RE = re.compile(r"^\$([A-Za-z_][A-Za-z0-9_]*)$")


_CYPHER_PARAM_TOKEN_RE = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)")


_CYPHER_ENTITY_KEYS_RE = re.compile(r"\bkeys\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)")


_CYPHER_ENTITY_METADATA_RE = re.compile(
    r"\b(?:keys|properties)\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)"
)


_CYPHER_LABEL_PREDICATE_RE = re.compile(
    r"^\(\s*(?P<alias>[A-Za-z_][A-Za-z0-9_]*)((?::[A-Za-z_][A-Za-z0-9_]*)+)\s*\)$"
)


_CYPHER_BARE_LABEL_PREDICATE_RE = re.compile(
    r"(?<![A-Za-z0-9_.])(?P<alias>[A-Za-z_][A-Za-z0-9_]*)((?::[A-Za-z_][A-Za-z0-9_]*)+)(?![A-Za-z0-9_])"
)


_CYPHER_CHAINED_COMPARISON_RE = re.compile(
    r"^\s*(?P<left>.+?)\s*(?P<op1><=|>=|<>|!=|=|<|>)\s*(?P<middle>.+?)\s*(?P<op2><=|>=|<>|!=|=|<|>)\s*(?P<right>.+?)\s*$",
    re.DOTALL,
)


_CYPHER_BARE_WHERE_GROUPED_ALIAS_RE = re.compile(r"^\(\s*[A-Za-z_][A-Za-z0-9_]*\s*\)$")


def _unsupported(message: str, *, field: str, value: Any, line: int, column: int) -> GFQLValidationError:  # hygiene-ok: explicit-any -- error payloads are arbitrary values
    return GFQLValidationError(
        ErrorCode.E108,
        message,
        field=field,
        value=value,
        suggestion="Use a subset currently supported by the local Cypher compiler.",
        line=line,
        column=column,
        language="cypher",
    )


def _unsupported_at_span(message: str, *, field: str, value: Any, span: SourceSpan) -> GFQLValidationError:  # hygiene-ok: explicit-any -- error payloads are arbitrary values
    return _unsupported(
        message,
        field=field,
        value=value,
        line=span.line,
        column=span.column,
    )


_MAX_MATCH_CLAUSES = 512


def _reject_excessive_match_clauses(matches: Sequence[MatchClause]) -> None:
    if len(matches) <= _MAX_MATCH_CLAUSES:
        return
    raise _unsupported_at_span(
        f"Cypher query has too many MATCH clauses; maximum is {_MAX_MATCH_CLAUSES}",
        field="matches",
        value=len(matches),
        span=matches[0].span,
    )


def _rewrite_unquoted_expr_segments(
    expr_text: str,
    *,
    rewrite: Callable[[str], str],
) -> str:
    out: List[str] = []
    segment_start = 0
    idx = 0
    in_single = False
    in_double = False

    while idx < len(expr_text):
        ch = expr_text[idx]
        if ch == "'" and not in_double and (idx == 0 or expr_text[idx - 1] != "\\"):
            if not in_single:
                out.append(rewrite(expr_text[segment_start:idx]))
                segment_start = idx
            in_single = not in_single
            idx += 1
            if not in_single:
                out.append(expr_text[segment_start:idx])
                segment_start = idx
            continue
        if ch == '"' and not in_single and (idx == 0 or expr_text[idx - 1] != "\\"):
            if not in_double:
                out.append(rewrite(expr_text[segment_start:idx]))
                segment_start = idx
            in_double = not in_double
            idx += 1
            if not in_double:
                out.append(expr_text[segment_start:idx])
                segment_start = idx
            continue
        idx += 1

    trailing = expr_text[segment_start:]
    out.append(trailing if in_single or in_double else rewrite(trailing))
    return "".join(out)


def _fresh_temp_name(existing: Set[str], prefix: str) -> str:
    candidate = prefix
    counter = 0
    while candidate in existing:
        counter += 1
        candidate = f"{prefix}{counter}"
    existing.add(candidate)
    return candidate


_ZONED_ISO_TEMPORAL_TEXT_RE = re.compile(
    r"^(?:\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?|\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)"
    r"(?:Z|[+-]\d{2}:?\d{2})$"
)
