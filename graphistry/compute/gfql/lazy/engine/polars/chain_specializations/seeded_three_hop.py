"""Staged frontiers for a seeded three-hop ``DISTINCT`` endpoint under relationship uniqueness."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple, Union

from graphistry.Plottable import Plottable
from graphistry.compute.ast import ASTCall, ASTEdge, ASTNode, ASTObject
from graphistry.compute.gfql.cypher.lowering import _fresh_temp_name
from graphistry.compute.gfql.lazy.engine.polars.chain_specializations.seeded_lazy import (
    _collect, _edge_equality_matches,
)
from graphistry.compute.gfql.lazy.engine.polars.hop_parquet import _filter_ids

if TYPE_CHECKING:
    import polars as pl
    from graphistry.compute.execution_context import ExecutionContext
    from graphistry.compute.gfql.cypher.lowering import CompiledCypherQuery
    from graphistry.compute.gfql.ir.compilation import PhysicalPlan
    from graphistry.compute.gfql.policy import PolicyDict
    from graphistry.compute.typing import DataFrameT
    from graphistry.Engine import EngineAbstract

_Scalar = Union[str, int, float, bool]
_Match = Dict[str, _Scalar]
_PATTERN = 7  # node, edge, node, edge, node, edge, node
_SMALL_FRAME_ROWS = 100_000  # up to here a hop is one plan that joins all passing nodes
_IN_MEMORY_ROWS = 4_000_000  # up to here eager frames skip streaming, whose start-up every collect pays


def _rows_call(ops: Sequence[ASTObject]) -> Optional[int]:
    """Index of the ``rows(binding_ops=...)`` call of a three-hop pattern, else None."""
    for index in (0, _PATTERN):
        if len(ops) > index:
            op = ops[index]
            if isinstance(op, ASTCall) and op.function == "rows":
                binding_ops = op.params.get("binding_ops")
                return index if isinstance(binding_ops, list) and len(binding_ops) == _PATTERN else None
    return None


def _distinct_counted(tail: Sequence[ASTObject]) -> Optional[List[str]]:
    """The expressions counted when the calls are one ungrouped set of ``count(DISTINCT ...)``, else None."""
    if len(tail) < 2 or any(not isinstance(op, ASTCall) for op in tail):
        return None
    calls = [op for op in tail if isinstance(op, ASTCall)]
    if [call.function for call in calls[:2]] != ["with_", "group_by"] or any(c.function != "select" for c in calls[2:]):
        return None
    items, keys = calls[0].params.get("items"), calls[1].params.get("keys")
    aggregations = calls[1].params.get("aggregations")
    if not isinstance(items, list) or not isinstance(keys, list) or not isinstance(aggregations, list):
        return None
    sources = {str(name): expression for name, expression in items}
    if len(keys) != 1 or sources.get(str(keys[0])) != 1 or not aggregations:
        return None  # grouped: the key is a column, not the constant of a global aggregate
    counted: List[str] = []
    for aggregation in aggregations:
        if len(aggregation) != 3 or aggregation[1] != "count_distinct":
            return None
        expression = sources.get(str(aggregation[2]))
        if not isinstance(expression, str):
            return None
        counted.append(expression)
    return counted


def is_three_hop_distinct(compiled_query: "CompiledCypherQuery") -> bool:
    ops = list(compiled_query.chain.chain)
    index = _rows_call(ops)
    if index is None:
        return False
    tail = ops[index + 1:]
    if tail and isinstance(tail[0], ASTCall) and tail[0].function == "where_rows":
        tail = tail[1:]
    return _distinct_counted(tail) is not None or any(isinstance(op, ASTCall) and op.function == "distinct" for op in tail)


def try_execute_seeded_three_hop(
    base_graph: Plottable,
    compiled_query: "CompiledCypherQuery",
    physical_plan: "PhysicalPlan",
    *,
    engine: Union["EngineAbstract", str],
    policy: Optional["PolicyDict"],
    context: "ExecutionContext",
    start_nodes: Optional["DataFrameT"],
) -> Optional[Plottable]:
    import polars as pl
    from graphistry.Engine import Engine, EngineAbstract, resolve_engine

    if (
        policy is not None
        or start_nodes is not None
        or compiled_query.result_projection is not None
        or compiled_query.chain.where != []
        or resolve_engine(EngineAbstract(engine) if isinstance(engine, str) else engine, base_graph) != Engine.POLARS
        or physical_plan.route not in ("same_path", "row_pipeline")
    ):
        return None
    extras = compiled_query.execution_extras
    if extras is not None and (
        extras.connected_match_join is not None or extras.connected_optional_match is not None
    ):
        return None
    nodes, edges = base_graph._nodes, base_graph._edges
    node, source, destination = base_graph._node, base_graph._source, base_graph._destination
    if (
        not isinstance(nodes, (pl.DataFrame, pl.LazyFrame))
        or not isinstance(edges, (pl.DataFrame, pl.LazyFrame))
        or node is None or source is None or destination is None
    ):
        return None

    ops = list(compiled_query.chain.chain)
    index = _rows_call(ops)
    if index is None:
        return None
    raw_rows = ops[index]
    assert isinstance(raw_rows, ASTCall)
    tail = ops[index + 1:]
    where_expr: Optional[str] = None
    if tail and isinstance(tail[0], ASTCall) and tail[0].function == "where_rows":
        params = tail[0].params
        expr = params.get("expr")
        if set(params) != {"expr"} or not isinstance(expr, str):
            return None
        where_expr, tail = expr, tail[1:]
    counted = _distinct_counted(tail)
    if counted is not None:
        suffix = tail  # counting distinct values is indifferent to how many paths reach a target
    else:
        if compiled_query.empty_result_row is not None or len(tail) < 2:
            return None
        raw_select, suffix = tail[0], tail[1:]
        if not (isinstance(raw_select, ASTCall) and raw_select.function == "select"):
            return None
        if any(not isinstance(op, ASTCall) or op.function not in ("distinct", "order_by", "skip", "limit") for op in suffix):
            return None
        first_suffix = suffix[0]
        if not (isinstance(first_suffix, ASTCall) and first_suffix.function == "distinct"):
            return None
    rows_params = raw_rows.params
    if (
        rows_params.get("table") != "nodes"
        or rows_params.get("source") is not None
        or rows_params.get("alias_endpoints") is not None
        or set(rows_params) - {"table", "binding_ops", "alias_prefilters", "attach_prop_aliases", "attach_prop_columns"}
    ):
        return None
    from graphistry.compute.ast import from_json

    pattern = [from_json(op, validate=False) for op in rows_params["binding_ops"]]
    node_ops = [op for op in pattern[::2] if isinstance(op, ASTNode)]
    edge_ops = [op for op in pattern[1::2] if isinstance(op, ASTEdge)]
    if len(node_ops) != 4 or len(edge_ops) != 3 or any(op.query is not None for op in node_ops):
        return None
    if len({edge.relationship_scope for edge in edge_ops}) != 1:
        return None  # separate MATCH clauses may reuse a relationship
    for edge in edge_ops:
        if (
            edge.direction != "forward" or edge.to_fixed_point or not edge.is_simple_single_hop()
            or edge.source_node_match or edge.destination_node_match or edge.edge_query is not None
        ):
            return None
    node_schema, edge_schema = nodes.collect_schema(), edges.collect_schema()
    names = [op._name for op in (*node_ops, *edge_ops)]
    named = [name for name in names if name is not None]
    if node_ops[3]._name is None or len(set(named)) != len(named) or any(
        not isinstance(name, str) or name in node_schema or name in edge_schema for name in named
    ):
        return None
    seed_filter = node_ops[0].filter_dict
    if not (seed_filter and any(not str(key).startswith("label__") for key in seed_filter)):
        return None
    if any(column not in node_schema for op in node_ops for column in (op.filter_dict or {})):
        return None
    if node not in node_schema or source not in edge_schema or destination not in edge_schema:
        return None
    if node_schema[node] != edge_schema[source] or node_schema[node] != edge_schema[destination]:
        return None

    # an unnamed relationship gets a placeholder that no WHERE equality can name
    aliases = tuple(str(edge._name) if edge._name is not None else f"__gfql_unnamed_{position}__"
                    for position, edge in enumerate(edge_ops))
    prefiltered = _edge_equality_matches(raw_rows, where_expr, aliases)
    if prefiltered is None:
        return None
    matches: List[_Match] = []
    for edge, extra in zip(edge_ops, prefiltered):
        combined: _Match = dict(edge.edge_match or {})
        for prop, value in extra.items():
            if prop in combined and combined[prop] != value:
                return None
            combined[prop] = value
        if any(column not in edge_schema for column in combined):
            return None
        matches.append(combined)

    raw_items = (
        raw_select.params.get("items")
        if counted is None and isinstance(raw_select, ASTCall)
        else ([(text, text) for text in dict.fromkeys(counted)] if counted is not None else None)  # one column each
    )
    target = str(node_ops[3]._name) + "."
    if not isinstance(raw_items, (list, tuple)):
        return None
    items: List[Tuple[str, str]] = []
    for item in raw_items:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            return None
        output, reference = str(item[0]), str(item[1])
        if not reference.startswith(target) or reference[len(target):] not in node_schema:
            return None
        items.append((output, reference[len(target):]))
    if not items:
        return None
    calls = [op for op in suffix if isinstance(op, ASTCall)]
    ordered = {key for op in calls if op.function == "order_by" for key, _ in op.params.get("keys", [])}
    if any(op.function in ("skip", "limit") for op in calls) and not {output for output, _ in items} <= ordered:
        return None  # which rows survive would depend on the general path's row order

    # The general path reads NaN as null on entry: in ids, and in every value a filter compares.
    from graphistry.compute.gfql.lazy.engine.polars.nan_clean import _pl_nan_to_null
    nodes, edges = _pl_nan_to_null(nodes), _pl_nan_to_null(edges)

    # A small lazy input is read once, not once per hop; text and nested results are fetched for the targets only.
    returned = [prop for _, prop in items]
    matched = [node, *(key for op in node_ops for key in (op.filter_dict or {}))]
    wide = [prop for prop in returned if prop not in matched
            and (node_schema[prop] == pl.String or node_schema[prop].is_nested())]
    every_column = nodes
    edges = _read_up_to(edges, [source, destination, *(key for match in matches for key in match)], _IN_MEMORY_ROWS)
    if isinstance(edges, pl.DataFrame):
        nodes = _read_up_to(
            nodes, [*matched, *(prop for prop in returned if prop not in wide)], _IN_MEMORY_ROWS)

    def eager_up_to(rows: int) -> bool:
        return all(isinstance(frame, pl.DataFrame) and frame.height <= rows for frame in (nodes, edges))

    output_frame = _three_hop_targets(
        nodes.lazy(), edges.lazy(), node_ops, matches, items, node, source, destination,
        set(node_schema.names()) | set(edge_schema.names()),
        one_plan=eager_up_to(_SMALL_FRAME_ROWS), stream=not eager_up_to(_IN_MEMORY_ROWS),
        returnable=(every_column if wide else nodes).lazy())
    if output_frame is None or (counted is not None and not output_frame.height):
        return None  # an empty count needs the zero row the general path adds
    from graphistry.compute.chain import chain as chain_impl
    from graphistry.compute.gfql_fast_paths import _empty_edges_with_alias_marker

    result = base_graph.bind()
    result._nodes = output_frame
    result._edges = _empty_edges_with_alias_marker(pl.DataFrame(schema=dict(edge_schema)), edge_ops[0]._name, True)
    return chain_impl(result, list(suffix), engine=engine, policy=policy, context=context)


def _read_up_to(
    frame: "Union[pl.DataFrame, pl.LazyFrame]", columns: Sequence[str], limit: int,
) -> "Union[pl.DataFrame, pl.LazyFrame]":
    """``columns`` of a LazyFrame holding at most ``limit`` rows; a larger or eager frame comes back unchanged."""
    import polars as pl

    if not isinstance(frame, pl.LazyFrame):
        return frame
    rows = _collect(frame.select(list(dict.fromkeys(columns))).head(limit + 1), True)
    return frame if rows.height > limit else rows


def _three_hop_targets(
    nodes: "pl.LazyFrame", edges: "pl.LazyFrame", node_ops: Sequence[ASTNode], matches: Sequence[_Match],
    items: Sequence[Tuple[str, str]], node: str, source: str, destination: str, taken: "set[str]", *,
    one_plan: bool, stream: bool, returnable: "pl.LazyFrame",
) -> Optional["pl.DataFrame"]:
    """Target rows of every trail ``n0-e1->n1-e2->n2-e3->n3``; None when walk counts could pass int64.

    Frames hold edges per hop, never paths. A target is kept when its walks outnumber those repeating a
    relationship: ``A`` (e1 = e2) + ``B`` (e2 = e3) + ``C`` (e1 = e3) - 2 ``D`` (all three), since any two of
    the repeats imply the third."""
    import polars as pl
    from graphistry.compute.gfql.lazy.engine.polars.predicates import filter_by_dict_polars
    from graphistry.compute.gfql.lazy.engine.polars.projection import _columns_have_temporal_constructor_text

    tail = _fresh_temp_name(taken, "__gfql_hop3_from__")
    head = _fresh_temp_name(taken, "__gfql_hop3_to__")
    n1, m2, m3, c2, l12, l23, back, m13, amount, walks = (
        _fresh_temp_name(taken, f"__gfql_hop3_{name}__")
        for name in ("n1", "m2", "m3", "c2", "l12", "l23", "back", "m13", "amount", "walks"))

    def passing(op: ASTNode, ids: "pl.Series") -> "pl.DataFrame":
        return _collect(_filter_ids(filter_by_dict_polars(nodes, op.filter_dict), node, ids).select(
            pl.col(node).alias(head)), stream)

    def leaving(match: _Match, ids: "pl.Series", keep: Sequence[str]) -> "pl.LazyFrame":
        present = filter_by_dict_polars(edges, match).filter(
            pl.col(source).is_not_null() & pl.col(destination).is_not_null())
        return _filter_ids(present, source, ids).select(
            [pl.col(source).alias(tail), pl.col(destination).alias(head), *[pl.col(c) for c in keep]])

    def hop(op: ASTNode, match: _Match, ids: "pl.Series", keep: Sequence[str]) -> "pl.DataFrame":
        if one_plan:  # large and lazy inputs look up only the reached node ids
            reachable = filter_by_dict_polars(nodes, op.filter_dict).select(pl.col(node).alias(head))
            return _collect(leaving(match, ids, keep).join(reachable, on=head, how="semi"), stream)
        frame = _collect(leaving(match, ids, keep), stream)
        return frame.join(passing(op, frame.get_column(head).unique()), on=head, how="semi")

    def count(frame: "pl.DataFrame", name: str, *keys: str) -> "pl.DataFrame":
        return frame.group_by(*keys).agg(pl.len().cast(pl.Int64).alias(name))

    def total(frame: "pl.DataFrame", left: str, right: str, name: str) -> "pl.DataFrame":
        return frame.group_by(head).agg((pl.col(left) * pl.col(right)).sum().alias(name))

    seeds = _collect(filter_by_dict_polars(nodes, node_ops[0].filter_dict).select(
        pl.col(node).alias(head)), stream).get_column(head).drop_nulls().unique()
    # The other roles' match columns travel with each hop, to tell which edges could fill two of them.
    first = hop(node_ops[1], matches[0], seeds, list(matches[2]))
    second = hop(node_ops[2], matches[1], first.get_column(head).unique(), list({**matches[0], **matches[2]}))
    third = leaving(matches[2], second.get_column(head).unique(), [])
    targets = _collect(third.select(head).unique(), stream)

    def target_rows(kept: "pl.DataFrame") -> Optional["pl.DataFrame"]:
        columns = list(dict.fromkeys(prop for _, prop in items))
        rows = _collect(_filter_ids(
            filter_by_dict_polars(returnable, node_ops[3].filter_dict), node, kept.get_column(head),
        ).select(columns), stream)
        if _columns_have_temporal_constructor_text(rows, [c for c in columns if rows.schema[c] == pl.String]):
            return None  # the general path normalizes or declines this text; never return it raw
        return rows.select([pl.col(prop).alias(output) for output, prop in items])

    loop = pl.col(tail) == pl.col(head)
    seed_ids = seeds.to_frame(tail)
    loops = second.filter(loop)
    back_to_seed = second.join(seed_ids, left_on=head, right_on=tail, how="semi")
    if not loops.height and not back_to_seed.height:  # no walk can then repeat a relationship
        return target_rows(targets)

    cnt1 = count(first, n1, head).rename({head: tail})  # walks of one edge, per n1
    cnt2 = (count(second, m2, tail, head).join(cnt1, on=tail)  # walks of two edges, per n2
            .group_by(head).agg((pl.col(n1) * pl.col(m2)).sum().alias(c2)).rename({head: tail}))

    seed_loops = filter_by_dict_polars(loops.join(seed_ids, on=tail, how="semi"), matches[0])
    looped = count(seed_loops, l12, tail)
    after_loop = _collect(_filter_ids(third, tail, looped.get_column(tail)), stream) if looped.height else None
    term_a = (total(count(after_loop, m3, tail, head).join(looped, on=tail), l12, m3, amount)
              if after_loop is not None else None)
    loops_23 = count(filter_by_dict_polars(loops, matches[2]), l23, head)
    term_b = total(loops_23.join(cnt1.rename({tail: head}), on=head), n1, l23, amount)
    returning = count(back_to_seed, back, tail, head)
    term_c = total(
        count(filter_by_dict_polars(first, matches[2]), m13, tail, head)
        .join(returning, left_on=[tail, head], right_on=[head, tail]), m13, back, amount)
    term_d = count(filter_by_dict_polars(seed_loops, matches[2]), amount, head).with_columns(pl.col(amount) * -2)
    terms = [term for term in (term_a, term_b, term_c, term_d) if term is not None]
    repeats = (pl.concat([term.select(head, amount) for term in terms])
               .group_by(head).agg(pl.col(amount).sum())
               .join(targets, on=head, how="semi"))

    if repeats.height:  # only a target with a repeating walk needs its walks counted
        into = count(_collect(_filter_ids(third, head, repeats.get_column(head)), stream), m3, tail, head)
        if float(cnt2.get_column(c2).sum()) * float(into.get_column(m3).max() or 0) > 2.0 ** 62:
            return None  # walk counts are bounded by this product
        walked = total(cnt2.join(into, on=tail), c2, m3, walks)
        only_repeats = repeats.join(walked, on=head).filter(pl.col(walks) <= pl.col(amount)).select(head)
        targets = targets.join(only_repeats, on=head, how="anti")

    return target_rows(targets)
