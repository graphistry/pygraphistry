"""Tell relationships apart by edge row when the graph binds an edge id, which may repeat or be null."""
from __future__ import annotations

from typing import List, Optional, Sequence, Set, Tuple

from graphistry.Engine import Engine, df_to_engine
from graphistry.Plottable import Plottable
from graphistry.compute.ast import ASTCall, ASTObject
from graphistry.compute.gfql.identifiers import render_cypher_identifier
from graphistry.compute.gfql.index.api import get_registry, set_registry
from graphistry.compute.gfql.same_path_types import EDGE_IDENTITY_COLUMN


def _binding_edge_aliases(rows: ASTCall) -> Set[str]:
    """Relationship aliases of a binding table, spelled as row expressions spell them."""
    ops = rows.params.get("binding_ops") or []
    return {render_cypher_identifier(op["name"]) for op in ops if op.get("type") == "Edge" and op.get("name")}


def _ops_reading_edge_rows(ops: Sequence[ASTObject]) -> Optional[List[ASTObject]]:
    """``ops`` with ``count(DISTINCT r)`` on binding rows reading the edge row; None if no step needs edge rows."""
    out = list(ops)
    aliases: Optional[Set[str]] = None
    reads_edge_row = False
    for i, (op, after) in enumerate(zip(ops, ops[1:])):
        if not isinstance(op, ASTCall):
            continue
        if op.function == "rows":
            aliases = _binding_edge_aliases(op)
        if aliases is None or op.function != "with_" or not isinstance(after, ASTCall) or after.function != "group_by":
            continue
        counted = {agg[2] for agg in after.params.get("aggregations", []) if len(agg) > 2 and agg[1] == "count_distinct"}
        items = list(op.params.get("items", []))
        for j, item in enumerate(items):
            if not isinstance(item, (list, tuple)) or len(item) != 2 or not isinstance(item[1], str):
                continue
            name, expr = item
            if name in counted and expr in aliases:
                items[j] = (name, f"{expr}.{EDGE_IDENTITY_COLUMN}")
                reads_edge_row = True
            elif expr.split(".")[-1] == EDGE_IDENTITY_COLUMN or expr.startswith("__edge_entity__("):
                reads_edge_row = True
        out[i] = ASTCall("with_", {**op.params, "items": items})
    return out if reads_edge_row else None


def number_edge_rows(
    g: Plottable, ops: Sequence[ASTObject], engine: Engine,
) -> Optional[Tuple[Plottable, List[ASTObject]]]:
    """The graph with numbered edge rows and the steps that read them, or None when no step needs them."""
    if g._edge is None or g._edges is None:
        return None
    numbered_ops = _ops_reading_edge_rows(ops)
    if numbered_ops is None:
        return None
    edges = df_to_engine(g._edges, engine, warn=False)
    if g._edge not in edges.columns or EDGE_IDENTITY_COLUMN in edges.columns:
        return None
    numbered_edges = edges.copy(deep=False)
    numbered_edges[EDGE_IDENTITY_COLUMN] = range(len(edges))
    registry = get_registry(g).rebind_edges(numbered_edges, edges)
    return set_registry(g.edges(numbered_edges), registry), numbered_ops


def drop_edge_row_numbers(result: Plottable, g: Plottable) -> Plottable:
    """``result`` without the edge row numbers, carrying the indexes of the caller's ``g``."""
    if result._edges is not None and EDGE_IDENTITY_COLUMN in result._edges.columns:
        result = result.edges(result._edges.drop(columns=[EDGE_IDENTITY_COLUMN]))
    return set_registry(result, get_registry(g))
