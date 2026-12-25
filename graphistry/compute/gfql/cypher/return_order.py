"""Column order of a grouped Cypher RETURN.

``group_by`` emits its keys and then its aggregates; openCypher returns columns in the order
the query wrote them.
"""

from __future__ import annotations

from operator import itemgetter
from typing import Callable, List, Sequence, TypeVar

from graphistry.compute.ast import ASTCall, ASTObject, return_
from graphistry.compute.gfql.cypher.ast import ReturnClause

_T = TypeVar("_T")

#: Row steps that keep the columns of the step before them.
_COLUMN_PRESERVING = frozenset({"where_rows", "order_by", "skip", "limit"})


def written_return_order(
    clause: ReturnClause, outputs: Sequence[_T], name: Callable[[_T], str],
) -> List[_T]:
    """Sort ``outputs`` by where the RETURN wrote each name; WITH and unwritten names keep their order."""
    if clause.kind != "return":
        return list(outputs)
    written = {item.alias or item.expression.text: index for index, item in enumerate(clause.items)}
    return sorted(outputs, key=lambda output: written.get(name(output), len(written)))


def return_columns_as_written(row_steps: List[ASTObject], clause: ReturnClause) -> None:
    """Reorder the final projection in place, or add one after a ``group_by`` whose order is not the written one."""
    for index in range(len(row_steps) - 1, -1, -1):
        step = row_steps[index]
        if not isinstance(step, ASTCall):
            return
        if step.function == "select":
            row_steps[index] = return_(written_return_order(clause, step.params["items"], itemgetter(0)))
            return
        if step.function == "group_by" and not step.params.get("key_prefixes"):
            grouped = [(name, name) for name in [*step.params["keys"], *(spec[0] for spec in step.params["aggregations"])]]
            written = written_return_order(clause, grouped, itemgetter(0))
            if written != grouped:
                row_steps.append(return_(written))
            return
        if step.function not in _COLUMN_PRESERVING:
            return
