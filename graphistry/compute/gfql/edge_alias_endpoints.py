"""Plan relationship-alias endpoint column copies for binding builders."""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence, Set, Tuple

from graphistry.compute.util import generate_safe_column_name_from


def edge_alias_endpoint_plan(
    columns: Sequence[str],
    *,
    alias: Optional[str],
    src: str,
    dst: str,
    attach_prop_columns: Optional[Mapping[str, Sequence[str]]] = None,
) -> Dict[str, Tuple[str, str]]:
    """Return ``temp column -> (source column, alias.property)`` endpoint copies.

    ``attach_prop_columns`` may carry a same-named mapping for node property
    pushdown and for the referenced edge properties computed by Cypher lowering.
    When an edge alias is present there, only the referenced endpoint columns are
    copied. A missing mapping or an absent alias keeps the conservative copy-all
    behavior for callers that do not run the endpoint analysis.
    """
    if not isinstance(alias, str):
        return {}
    requested: Optional[Set[str]] = None
    if attach_prop_columns is not None and alias in attach_prop_columns:
        requested = {str(col) for col in attach_prop_columns[alias]}
    taken_cols = list(map(str, columns))
    taken = set(taken_cols)
    plan: Dict[str, Tuple[str, str]] = {}
    for endpoint_col in dict.fromkeys((src, dst)):
        if endpoint_col not in taken:
            continue
        if requested is not None and endpoint_col not in requested:
            continue
        temp_col = generate_safe_column_name_from(
            f"__gfql_edge_endpoint_{endpoint_col}__", taken_cols
        )
        taken_cols.append(temp_col)
        taken.add(temp_col)
        plan[temp_col] = (endpoint_col, f"{alias}.{endpoint_col}")
    return plan
