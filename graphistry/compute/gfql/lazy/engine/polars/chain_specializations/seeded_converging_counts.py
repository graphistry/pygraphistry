"""Path counts for the seeded converging pattern, computed without materializing paths.

``(a)-[e1]->(x)<-[e2]-(b)`` with ``a`` seeded: ``x.id, count(b)`` or ``b.id, count(DISTINCT x)``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Set, Tuple

from graphistry.compute.ast import ASTCall, ASTObject

if TYPE_CHECKING:
    import polars as pl


@dataclass(frozen=True)
class CountSuffix:
    """The ops after ``rows()``: one id key, one count, ORDER BY covering the key, SKIP / LIMIT."""
    key_output: str
    key_reference: str
    count_output: str
    counted: Optional[str]  # None for count(*)
    distinct: bool
    columns: Tuple[Tuple[str, str], ...]
    order: Tuple[Tuple[str, str], ...]
    skip: Optional[int]
    limit: Optional[int]


def _pairs(value: Any) -> Optional[List[Tuple[str, str]]]:  # hygiene-ok: explicit-any -- ASTCall.params wire values are Any
    if not isinstance(value, (list, tuple)):
        return None
    out: List[Tuple[str, str]] = []
    for item in value:
        if not isinstance(item, (list, tuple)) or len(item) != 2 or not all(isinstance(v, str) for v in item):
            return None
        out.append((item[0], item[1]))
    return out


def parse_count_suffix(ops: Sequence[ASTObject]) -> Optional[CountSuffix]:
    """``with_ group_by [select|return_] order_by [skip] [limit] [select]``, or None for anything else.

    The last ``select`` may only reorder the columns, as RETURN writes them.
    """
    from graphistry.compute.gfql_fast_paths import _reordered_outputs

    calls = [op for op in ops if isinstance(op, ASTCall)]
    if len(calls) != len(ops) or len(calls) < 3 or calls[0].function != "with_" or calls[1].function != "group_by":
        return None
    items = _pairs(calls[0].params.get("items"))
    keys = calls[1].params.get("keys")
    aggregations = calls[1].params.get("aggregations")
    if items is None or not calls[0].params.get("extend") or calls[1].params.get("key_prefixes"):
        return None
    if not isinstance(keys, (list, tuple)) or len(keys) != 1 or not isinstance(aggregations, (list, tuple)):
        return None
    if len(aggregations) != 1 or len(aggregations[0]) not in (2, 3):
        return None
    count_output, function = aggregations[0][:2]
    temporary = aggregations[0][2] if len(aggregations[0]) == 3 else None
    named = dict(items)
    key_output = keys[0]
    if temporary is None:
        if function != "count" or set(named) != {key_output}:
            return None
    elif function not in ("count", "count_distinct") or set(named) != {key_output, temporary}:
        return None
    columns: Tuple[Tuple[str, str], ...] = ((key_output, key_output), (count_output, count_output))
    rest = calls[2:]
    if rest[0].function in ("select", "return_"):
        projected = _pairs(rest[0].params.get("items"))
        if projected is None or sorted(source for _, source in projected) != sorted([key_output, count_output]):
            return None
        columns, rest = tuple(projected), rest[1:]
    returned = _reordered_outputs(rest[-1], [output for output, _ in columns]) if rest else None
    if returned is not None:
        columns, rest = tuple((output, dict(columns)[output]) for output in returned), rest[:-1]
    if not rest or rest[0].function != "order_by":
        return None
    order = _pairs(rest[0].params.get("keys"))
    outputs = {output for output, _ in columns}
    key_names = {output for output, source in columns if source == key_output}
    if order is None or not all(name in outputs for name, _ in order) or not key_names & {name for name, _ in order}:
        return None
    page: Dict[str, Optional[int]] = {"skip": None, "limit": None}
    for call in rest[1:]:
        value = call.params.get("value")
        if call.function not in page or page[call.function] is not None or type(value) is not int or value < 0:
            return None
        if call.function == "skip" and page["limit"] is not None:
            return None
        page[call.function] = value
    return CountSuffix(
        key_output=key_output, key_reference=named[key_output], count_output=count_output,
        counted=None if temporary is None else named[temporary], distinct=function == "count_distinct", columns=columns,
        order=tuple(order), skip=page["skip"], limit=page["limit"])


def count_side(suffix: CountSuffix, node: str, x_alias: str, b_alias: str) -> Optional[str]:
    """``'per_middle'`` for ``x.id, count(b)`` or ``count(*)``; ``'per_far'`` for ``b.id, count(DISTINCT x)``."""
    if suffix.key_reference == f"{x_alias}.{node}" and suffix.counted in (None, b_alias) and not suffix.distinct:
        return "per_middle"
    if suffix.key_reference == f"{b_alias}.{node}" and suffix.counted == x_alias and suffix.distinct:
        return "per_far"
    return None


def count_paths(
    side: str, seed_edges: "pl.DataFrame", far_edges: "pl.DataFrame", both: "pl.DataFrame", suffix: CountSuffix,
    seed: str, middle: str, far: str, names: Set[str],
) -> "pl.DataFrame":
    """``seed_edges`` / ``far_edges`` hold one row per matching edge into a middle node that exists, from an
    endpoint that exists; ``both`` the seed rows the far relationship matches too. A path is a seed edge and a
    far edge into one middle, less the pairs that are one edge taken twice. Counts only, never row numbers."""
    import polars as pl
    from graphistry.compute.gfql.cypher.lowering import _fresh_temp_name

    seeds = _fresh_temp_name(names, "__gfql_converging_seed_n__")
    other = _fresh_temp_name(names, "__gfql_converging_far_n__")
    shared = _fresh_temp_name(names, "__gfql_converging_both__")
    seed_counts = seed_edges.group_by(middle).agg(pl.len().cast(pl.Int64).alias(seeds))
    if side == "per_middle":
        far_counts = far_edges.group_by(middle).agg(pl.len().cast(pl.Int64).alias(other))
        shared_counts = both.group_by(middle).agg(pl.len().cast(pl.Int64).alias(shared))
        counted = (
            seed_counts.join(far_counts, on=middle).join(shared_counts, on=middle, how="left").select(
                pl.col(middle).alias(suffix.key_output),
                (pl.col(seeds) * pl.col(other) - pl.col(shared).fill_null(0)).alias(suffix.count_output),
            ).filter(pl.col(suffix.count_output) > 0))
    else:
        far_counts = far_edges.group_by(far, middle).agg(pl.len().cast(pl.Int64).alias(other))
        shared_counts = both.group_by(seed, middle).agg(pl.len().cast(pl.Int64).alias(shared))
        counted = (
            far_counts.join(seed_counts, on=middle)
            .join(shared_counts, left_on=[far, middle], right_on=[seed, middle], how="left")
            .filter(pl.col(seeds) * pl.col(other) > pl.col(shared).fill_null(0))
            .group_by(far).agg(pl.len().cast(pl.Int64).alias(suffix.count_output))
            .select(pl.col(far).alias(suffix.key_output), suffix.count_output))
    out = counted.select([pl.col(source).alias(output) for output, source in suffix.columns]).sort(
        [name for name, _ in suffix.order],
        descending=[direction.lower() == "desc" for _, direction in suffix.order],
        nulls_last=[direction.lower() != "desc" for _, direction in suffix.order])
    if suffix.skip is not None:
        out = out.slice(suffix.skip)
    return out if suffix.limit is None else out.head(suffix.limit)
