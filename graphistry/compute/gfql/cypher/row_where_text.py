"""Text of WHERE predicates that run as row filters (``where_rows``)."""
from __future__ import annotations

import re
from typing import Mapping, Optional, Union

from graphistry.compute.gfql.cypher.ast import CypherLiteral, CypherScalar, LabelRef, ParameterRef, PropertyRef, WherePredicate
from graphistry.compute.gfql.identifiers import render_cypher_identifier
from graphistry.compute.gfql.string_literals import render_cypher_string_literal


def _render_row_where_operand_text(value: Union[PropertyRef, CypherLiteral]) -> str:
    """Render one side of a WHERE comparison as row-expression text."""
    if isinstance(value, PropertyRef):
        return f"{render_cypher_identifier(value.alias)}.{render_cypher_identifier(value.property)}"
    if isinstance(value, ParameterRef):
        return f"${value.name}"
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return render_cypher_string_literal(value)
    return str(value)


_ZONED_ISO_TEMPORAL_TEXT_RE = re.compile(
    r"^(?:\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?|\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)"
    r"(?:Z|[+-]\d{2}:?\d{2})$"
)


def _is_zoned_iso_temporal_comparison(
    predicate: WherePredicate, *, params: Optional[Mapping[str, CypherScalar]] = None
) -> bool:
    """Keep tz-suffixed ISO temporal TEXT comparisons in ``where_rows``."""
    if predicate.op not in {"==", "!=", "<>", "<", "<=", ">", ">="}:
        return False
    right = predicate.right
    if isinstance(right, ParameterRef):
        if params is None or right.name not in params:
            return False
        right = params[right.name]
    return isinstance(right, str) and _ZONED_ISO_TEMPORAL_TEXT_RE.match(right) is not None


def _row_where_predicate_text(
    predicate: WherePredicate, *, params: Optional[Mapping[str, CypherScalar]] = None
) -> Optional[str]:
    """Render ``predicate`` as row-filter text.

    :param predicate: Comparison, ``IS NULL`` or ``IS NOT NULL`` predicate.
    :param params: Values substituted for ``$name`` operands.
    :returns: Text for ``where_rows``, or ``None`` when the predicate has no such form.
    """
    if isinstance(predicate.left, LabelRef):
        return None
    if predicate.op in {"is_null", "is_not_null"}:
        if predicate.right is not None:
            return None
        rendered_op = "IS NOT NULL" if predicate.op == "is_not_null" else "IS NULL"
        return f"{_render_row_where_operand_text(predicate.left)} {rendered_op}"
    if predicate.right is None:
        return None
    op_map = {"==": "=", "<>": "!="}
    rendered_op = op_map.get(predicate.op, predicate.op)
    if rendered_op not in {"=", "!=", "<", "<=", ">", ">="}:
        return None
    right_operand: Union[PropertyRef, CypherLiteral] = predicate.right
    if isinstance(right_operand, ParameterRef) and params is not None and right_operand.name in params:
        right_operand = params[right_operand.name]
    return (
        f"{_render_row_where_operand_text(predicate.left)} "
        f"{rendered_op} "
        f"{_render_row_where_operand_text(right_operand)}"
    )
