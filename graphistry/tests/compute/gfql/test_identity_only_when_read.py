"""Without an edge id a relationship's identity is carried when the query reads it, and only then."""
from typing import Any, List

import pandas as pd
import pytest

import graphistry
from graphistry.compute.ast import call, e_forward, n
from graphistry.compute.ast import ASTCall
from graphistry.compute.chain import serialize_binding_ops
from graphistry.compute.gfql.cypher import compile_cypher
from graphistry.compute.gfql.rows_identity import with_derived_identity_aliases

# parallel relationships that are equal in every column, and a self loop
SRC = [1, 1, 1, 2, 2, 1, 3, 2, 2, 3]
DST = [2, 2, 2, 3, 3, 3, 1, 2, 2, 4]
W = [5, 5, 5, 6, 6, 7, 8, 9, 9, 1]


def _graph(engine: str) -> Any:
    nodes = pd.DataFrame({"id": [1, 2, 3, 4]})
    edges = pd.DataFrame({"src": SRC, "dst": DST, "w": W})
    if engine == "polars":
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


def _rows(engine: str, query: Any) -> List[List[int]]:
    table = _graph(engine).gfql(query, engine=engine)._nodes
    table = table if isinstance(table, pd.DataFrame) else table.to_pandas()
    return sorted([int(value) for value in row] for row in table.values.tolist())


def _carried(monkeypatch: pytest.MonkeyPatch, engine: str) -> List[str]:
    """Relationship aliases of the query the builder added identity for.

    Comma patterns tell their arms' relationships apart with a data column of their own, under internal aliases.
    """
    from graphistry.compute.gfql.index import bindings
    from graphistry.compute.gfql.row import pipeline

    modules = [pipeline, bindings]
    if engine == "polars":
        pytest.importorskip("polars")
        from graphistry.compute.gfql.lazy.engine.polars import row_pipeline
        modules.append(row_pipeline)
    carried: List[str] = []
    for module in modules:
        real = module.carries_edge_identity

        def spy(identity_aliases: Any, alias: str, bound: Any, _real: Any = real) -> bool:
            answer = _real(identity_aliases, alias, bound)
            if answer and not alias.startswith("__gfql"):
                carried.append(alias)
            return answer

        monkeypatch.setattr(module, "carries_edge_identity", spy)
    return carried


TWO_HOP = "MATCH (a)-[r]->(b)-[s]->(c) "
OPTIONAL = "MATCH (a)-[r]->(b) OPTIONAL MATCH (b)-[s]->(c) "
NOT_READ = {
    "optional": (OPTIONAL + "RETURN count(c) AS n", [[30]]),
    "optional-count-rel": (OPTIONAL + "RETURN count(s) AS n", [[30]]),
    "pattern": (TWO_HOP + "WHERE NOT (c)-[]->(a) RETURN count(*) AS n", [[15]]),
    "exists": (TWO_HOP + "WHERE EXISTS { (c)-[]->(a) } RETURN count(*) AS n", [[13]]),
    "re-entry": ("MATCH (a)-[r]->(b) WITH b MATCH (b)-[s]->(c) RETURN count(*) AS n", [[30]]),
    "comma": ("MATCH (a)-[r]->(b), (a)-[s]->(c) RETURN count(*) AS n", [[26]]),
    "comma-anonymous": ("MATCH (a)-->(b), (a)-->(c) RETURN count(*) AS n", [[26]]),
    "comma-one-named": ("MATCH (a)-[r]->(b), (a)-->(c) RETURN count(*) AS n", [[26]]),
}
READ = {
    "pattern-then-with": (TWO_HOP + "WHERE NOT (c)-[]->(a) WITH r, count(*) AS n RETURN n",
                          [[1], [1], [1], [2], [2], [2], [2], [2], [2]]),
    "comma-with": ("MATCH (a)-[r]->(b), (a)-[s]->(c) WITH r, count(*) AS n RETURN n", [[1], [1]] + [[3]] * 8),
    "comma-distinct": ("MATCH (a)-[r]->(b), (a)-[s]->(c) RETURN count(DISTINCT r) AS n", [[10]]),
}


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("name", list(NOT_READ))
def test_a_relationship_the_query_does_not_read_carries_no_identity(monkeypatch, engine, name):
    query, expected = NOT_READ[name]
    carried = _carried(monkeypatch, engine)
    assert _rows(engine, query) == expected
    assert carried == []


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("name", list(READ))
def test_a_relationship_the_query_reads_is_still_told_apart(engine, name):
    query, expected = READ[name]
    assert _rows(engine, query) == expected


def _asked(query: str) -> Any:
    """The ``identity_aliases`` the compiled query hands its binding rows; None (or absent) means every relationship."""
    compiled = compile_cypher(query)
    extras = compiled.execution_extras
    for plan in (extras.connected_match_join, extras.connected_optional_match) if extras is not None else ():
        if plan is not None:
            return None if plan.identity_aliases is None else list(plan.identity_aliases)
    rows = [op for op in compiled.chain.chain if isinstance(op, ASTCall) and op.function == "rows"]
    return rows[0].params.get("identity_aliases")


@pytest.mark.parametrize("query,expected", [
    (TWO_HOP + "RETURN count(*) AS n", []),
    (TWO_HOP + "WHERE NOT (c)-[]->(a) RETURN count(*) AS n", []),
    (TWO_HOP + "WHERE EXISTS { (c)-[]->(a) } RETURN count(*) AS n", []),
    (TWO_HOP + "WHERE (c)-[]->(a) OR a.id = 1 RETURN count(*) AS n", []),
    (TWO_HOP + "WHERE NOT (c)-[]->(a) WITH r, count(*) AS n RETURN n", ["r"]),
    (OPTIONAL + "RETURN count(c) AS n", []),
    (OPTIONAL + "WITH r, count(c) AS n RETURN n", ["r"]),
    ("MATCH (a)-[r]->(b), (a)-[s]->(c) RETURN count(*) AS n", []),
    ("MATCH (a)-[r]->(b), (a)-[s]->(c) RETURN count(DISTINCT r) AS n", ["r"]),
    ("MATCH (a)-[r]->(b), (a)-[s]->(c) WITH r, count(*) AS n RETURN n", ["r"]),
    # a pattern that can read a relationship keeps every one
    (TWO_HOP + "WHERE (a)-[r]->(b) RETURN count(*) AS n", None),
    (TWO_HOP + "WHERE NOT (b)-[r]->(c) RETURN count(*) AS n", None),
    (TWO_HOP + "WHERE EXISTS { (a)-[r]->(b) } RETURN count(*) AS n", None),
    (TWO_HOP + "WHERE (c)-[]->(a) OR r = s RETURN count(*) AS n", ["r", "s"]),
])
def test_the_compiled_query_lists_the_relationships_it_reads(query, expected):
    assert _asked(query) == expected


NAMED = [n(name="a"), e_forward(name="r"), n(name="b"), e_forward(name="s"), n(name="c")]
ROWS = call("rows", {"binding_ops": serialize_binding_ops(NAMED)})
W_OF_R = call("select", {"items": [("w", "r.w")]})


@pytest.mark.parametrize("calls,expected", [
    ([W_OF_R], []),
    ([call("select", {"items": [("r", "r")]})], ["r"]),
    ([call("group_by", {"keys": ["r"], "key_prefixes": ["r."], "aggregations": [("n", "count")]})], ["r"]),
    ([call("group_by", {"keys": ["a.id"], "aggregations": [("n", "count_distinct", "s")]})], ["s"]),
    ([call("where_rows", {"expr": "r <> s"}), W_OF_R], ["r", "s"]),
    ([call("with_", {"items": [("k", "r")], "extend": True}), call("select", {"items": [("k", "k")]})], ["r"]),
    ([call("order_by", {"keys": [("a.id", "asc")]}), call("limit", {"value": 3}), W_OF_R], []),
    # the rows table itself reaches the result, or a call reads whole rows: keep every identity
    ([], None),
    ([call("limit", {"value": 3})], None),
    ([call("distinct"), W_OF_R], None),
    ([call("where_rows", {"filter_dict": {"r.w": 5}}), W_OF_R], None),
], ids=["property", "whole", "group-key", "aggregate-input", "where-compares", "extend", "order-limit",
        "rows-only", "rows-limit", "distinct-rows", "filter-dict"])
def test_a_hand_built_chain_lists_what_its_later_calls_read(calls, expected):
    derived = with_derived_identity_aliases([ROWS] + calls)
    assert derived[0].params.get("identity_aliases") == expected


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_distinct_over_whole_binding_rows_still_tells_relationships_apart(engine):
    every_path = _rows(engine, [ROWS, call("distinct"), W_OF_R])
    assert len(every_path) == len(_rows(engine, [ROWS, W_OF_R]))
