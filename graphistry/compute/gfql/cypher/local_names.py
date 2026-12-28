"""Names of loop variables and properties when one row expression is put inside another."""
import re
from typing import Dict, Mapping, Optional, Sequence, Set, Tuple

from graphistry.compute.gfql.expr_parser import (
    ExprNode,
    Identifier,
    PropertyAccessExpr,
    collect_identifiers,
    parse_expr,
    walk_expr_nodes,
)


def enter_local_scope(
    var: str, body: Sequence[Optional[ExprNode]], replacements: Mapping[str, str]
) -> Tuple[str, Dict[str, str]]:
    """The loop variable and the replacements to use in ``body``.

    The variable hides a replaced name, and is renamed when a replacement that ``body``
    uses mentions a name it would hide.
    """
    prefix = f"{var}."
    inner = {
        name: replacement
        for name, replacement in replacements.items()
        if name != var and not name.startswith(prefix)
    }
    used = {name for part in body if part is not None for name in collect_identifiers(part)}
    inserted: Set[str] = set()

    def _collect(part: ExprNode) -> None:
        if isinstance(part, Identifier):
            inserted.update(part.name.split("."))
        elif isinstance(part, PropertyAccessExpr):
            inserted.add(part.property)  # it is read from a column of that name

    for key in used & inner.keys():
        walk_expr_nodes(parse_expr(inner[key]), enter=_collect)
    if var not in inserted:
        return var, inner
    taken = inserted | {name.partition(".")[0] for name in used}
    renamed = re.sub(r"\W", "_", var) + "_"
    while renamed in taken:
        renamed += "_"
    inner[var] = renamed
    inner.update({name: renamed + name[len(var):] for name in used if name.startswith(prefix)})
    return renamed, inner


def property_ref_text(alias: str, prop: str) -> str:
    """``prop`` of ``alias`` as an expression."""
    return f"{alias}.{prop}" if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", prop) else f"{alias}.`{prop}`"
