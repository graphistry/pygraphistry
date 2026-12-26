"""Descriptor of the count-by-key suffix after a binding ``rows()`` op.

Two routes read it: the binding rows' order is unobserved when the ops that follow re-group them by one key
with counts and end in an ORDER BY that covers that key, and the same suffix can be fused into the binding-row
collect. A suffix that does not qualify comes back as a typed decline carrying the reason, never as a half-built
descriptor.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple, Union

from graphistry.compute.ast import ASTCall
from graphistry.compute.gfql.cypher.aggregate_bindings import AggregateRuntimeKind, aggregate_runtime_kind
from graphistry.compute.gfql.expr_parser import GFQLExprParseError, Identifier, PropertyAccessExpr, parse_expr

if TYPE_CHECKING:
    from graphistry.compute.ast import ASTObject


@dataclass(frozen=True)
class ColumnRef:
    """A plain column reference (``col`` or ``alias.col``) recognised by the expression parser."""
    alias: Optional[str]
    column: str

    @property
    def text(self) -> str:
        return f"{self.alias}.{self.column}" if self.alias is not None else self.column


@dataclass(frozen=True)
class CountAggregate:
    """One ``count(...)`` aggregation of the suffix; ``kind`` is the typed runtime kind."""
    output: str
    kind: AggregateRuntimeKind
    input_column: Optional[ColumnRef]


@dataclass(frozen=True)
class RowFinishAggregate:
    """The suffix: where_rows* [with_] group_by(single key, counts) [projection] order_by."""
    filters: Tuple[str, ...]
    aliases: Tuple[Tuple[str, ColumnRef], ...]
    key: ColumnRef
    key_output: str
    aggregates: Tuple[CountAggregate, ...]
    projection: Optional[Tuple[Tuple[str, ColumnRef], ...]]
    order: Tuple[Tuple[str, bool], ...]
    end_index: int


@dataclass(frozen=True)
class RowFinishSuffixDecline:
    """The suffix is not a covering single-key count aggregation; ``reason`` says why."""
    reason: str


RowFinishSuffix = Union[RowFinishAggregate, RowFinishSuffixDecline]


def plain_column(value: Any) -> Optional[ColumnRef]:  # hygiene-ok: explicit-any -- ASTCall.params wire values are Any
    """Parse ``value`` as a plain column reference, or None for anything else."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    try:
        node = parse_expr(text)
    except GFQLExprParseError:
        return None
    if isinstance(node, Identifier):
        return None if node.quoted else ColumnRef(alias=None, column=node.name)
    if (
        isinstance(node, PropertyAccessExpr)
        and isinstance(node.value, Identifier)
        and not node.value.quoted
    ):
        return ColumnRef(alias=node.value.name, column=node.property)
    return None


def _decline(reason: str) -> RowFinishSuffixDecline:
    return RowFinishSuffixDecline(reason=reason)


#: The params this parse reads, per op. Any other non-null param could change the rows, so it declines the suffix.
_READ_PARAMS: Dict[str, FrozenSet[str]] = {
    "where_rows": frozenset({"expr"}),
    "with_": frozenset({"items", "extend"}),
    "group_by": frozenset({"keys", "aggregations"}),
    "select": frozenset({"items"}),
    "return_": frozenset({"items"}),
    "order_by": frozenset({"keys"}),
}


def _unread_param(call: "ASTObject") -> Optional[str]:
    """Why ``call`` carries something this parse would ignore, or None."""
    from graphistry.compute.ast import ASTCall

    if not isinstance(call, ASTCall) or call.function not in _READ_PARAMS:
        return None  # an op the parse does not recognise is declined where it is met
    read = _READ_PARAMS[call.function]
    for name, value in (call.params or {}).items():
        if value is not None and name not in read:
            return f"{call.function} carries {name!r}, which the suffix parse does not read"
    return None


def _is_call(op: "ASTObject", function: str) -> bool:
    from graphistry.compute.ast import ASTCall

    return isinstance(op, ASTCall) and op.function == function


def _only_reorders(op: "ASTObject", group_op: "ASTObject") -> bool:
    """True for a projection that returns every ``group_op`` output under its own name."""
    from graphistry.compute.ast import ASTCall

    if not (isinstance(op, ASTCall) and op.function == "select" and isinstance(group_op, ASTCall) and group_op.function == "group_by"):
        return False
    items = op.params.get("items") or []
    if not all(isinstance(item, (list, tuple)) and len(item) == 2 and item[0] == item[1] for item in items):
        return False
    outputs = [*(group_op.params.get("keys") or []), *(spec[0] for spec in group_op.params.get("aggregations") or [] if spec)]
    return sorted(str(item[0]) for item in items) == sorted(map(str, outputs))


def parse_row_finish_suffix(calls: "Sequence[ASTObject]", index: int) -> RowFinishSuffix:
    """Parse ``calls[index + 1:]`` as a covering single-key count aggregation.

    Requirements, each with its own decline reason: ``where_rows*`` with an
    expression, an optional extending ``with_`` of plain column aliases, a
    single-key ``group_by`` whose aggregations are all ``count``, an optional
    plain-column projection, and a final ``order_by`` that names only projected
    columns and covers the group key. A projection that only reorders columns
    may also follow that ``order_by``.
    """
    suffix = list(calls[index + 1:])
    if not suffix:
        return _decline("no ops after the binding rows")
    for call in suffix:
        unread = _unread_param(call)
        if unread is not None:
            return _decline(unread)
    if len(suffix) > 2 and _is_call(suffix[-2], "order_by") and _only_reorders(suffix[-1], suffix[-3]):
        # Reordering columns after the sort equals reordering them before it.
        suffix[-2:] = [suffix[-1], suffix[-2]]

    i = 0
    filters: List[str] = []
    while i < len(suffix):
        op = suffix[i]
        if not isinstance(op, ASTCall) or op.function != "where_rows":
            break
        expr = (op.params or {}).get("expr")
        if not isinstance(expr, str) or not expr.strip():
            return _decline("where_rows without an expression")
        filters.append(expr)
        i += 1

    aliases: List[Tuple[str, ColumnRef]] = []
    with_op = suffix[i] if i < len(suffix) else None
    if isinstance(with_op, ASTCall) and with_op.function == "with_":
        params = with_op.params or {}
        items = params.get("items") or []
        if not params.get("extend") or not isinstance(items, list) or not items:
            return _decline("with_ is not an extending alias list")
        seen_aliases: Set[str] = set()
        for item in items:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                return _decline("with_ item is not an alias pair")
            alias, expr = item
            ref = plain_column(expr)
            if not isinstance(alias, str) or ref is None:
                return _decline("with_ aliases a non-column expression")
            if alias in seen_aliases:
                return _decline("with_ reuses an output alias")
            seen_aliases.add(alias)
            aliases.append((alias, ref))
        i += 1

    group_op = suffix[i] if i < len(suffix) else None
    if not isinstance(group_op, ASTCall) or group_op.function != "group_by":
        return _decline("suffix does not reach a count-by-key group_by")
    params = group_op.params or {}
    keys = params.get("keys") or []
    raw_aggs = params.get("aggregations") or []
    if len(keys) != 1:
        return _decline("group_by does not have exactly one key")
    key = plain_column(keys[0])
    if key is None:
        return _decline("group_by key is not a plain column")
    if params.get("key_prefixes"):  # a whole node or relationship: every prefixed column is part of the key
        return _decline("group_by also groups by the columns under key_prefixes")
    if not raw_aggs:
        return _decline("group_by has no aggregations")
    aggs: List[CountAggregate] = []
    for agg in raw_aggs:
        if not isinstance(agg, (list, tuple)) or len(agg) not in (2, 3):
            return _decline("group_by aggregation item is malformed")
        out_name, func = agg[0], agg[1]
        if not isinstance(out_name, str) or not isinstance(func, str):
            return _decline("group_by aggregation item is malformed")
        kind = aggregate_runtime_kind(func)
        if kind != "count":
            return _decline(f"group_by aggregation {out_name!r} is not count")
        input_column: Optional[ColumnRef] = None
        if len(agg) == 3 and agg[2] is not None and agg[2] != "*":
            input_column = plain_column(agg[2])
            if input_column is None:
                return _decline(f"count argument {agg[2]!r} is not a plain column")
        aggs.append(CountAggregate(output=out_name, kind=kind, input_column=input_column))
    group_outputs: Set[str] = {key.text} | {agg.output for agg in aggs}
    i += 1

    projection: Optional[Tuple[Tuple[str, ColumnRef], ...]] = None
    allowed: Set[str] = group_outputs
    proj_op = suffix[i] if i < len(suffix) else None
    if isinstance(proj_op, ASTCall) and proj_op.function in ("select", "return_"):
        items = (proj_op.params or {}).get("items") or []
        if not isinstance(items, list) or not items:
            return _decline("projection has no items")
        proj: List[Tuple[str, ColumnRef]] = []
        seen: Set[str] = set()
        for item in items:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                return _decline("projection item is not an alias pair")
            alias, expr = item
            ref = plain_column(expr)
            if not isinstance(alias, str) or ref is None:
                return _decline("projection item is not a plain column")
            if alias in seen:
                return _decline("projection reuses an output alias")
            if ref.text not in group_outputs:
                return _decline("projection references a column the group_by does not produce")
            seen.add(alias)
            proj.append((alias, ref))
        projection = tuple(proj)
        allowed = seen
        i += 1

    if projection is None:
        key_output = key.text
    else:
        key_matches = [alias for alias, ref in projection if ref.text == key.text]
        if len(key_matches) != 1:
            return _decline("projection does not keep the group key")
        key_output = key_matches[0]

    if i >= len(suffix):
        return _decline("no final ORDER BY after the group_by")
    order_op = suffix[i]
    if not isinstance(order_op, ASTCall) or order_op.function != "order_by":
        return _decline("ops after the group_by are not a plain projection or final ORDER BY")
    order_items = (order_op.params or {}).get("keys") or []
    if not isinstance(order_items, list) or not order_items:
        return _decline("order_by has no keys")
    order: List[Tuple[str, bool]] = []
    for item in order_items:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            return _decline("order_by item is malformed")
        col_name, direction = item
        if not isinstance(col_name, str) or direction not in ("asc", "desc"):
            return _decline("order_by item is not a plain column with a direction")
        if plain_column(col_name) is None:
            return _decline("order_by key is not a plain column")
        if col_name not in allowed:
            return _decline("order_by names a column the projection does not output")
        order.append((col_name, direction == "asc"))
    if key_output not in {name for name, _ in order}:
        return _decline("ORDER BY does not cover the group key")
    i += 1
    if i != len(suffix):
        return _decline("ops after the final ORDER BY")

    return RowFinishAggregate(
        filters=tuple(filters),
        aliases=tuple(aliases),
        key=key,
        key_output=key_output,
        aggregates=tuple(aggs),
        projection=projection,
        order=tuple(order),
        end_index=index + 1 + len(suffix),
    )
