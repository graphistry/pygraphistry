"""A relationship is identified by itself, not by its properties, when the graph binds no edge id (#2890)."""
from __future__ import annotations

import json
from typing import Any, Dict, List, Sequence, Tuple
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

import graphistry
from graphistry.compute.ast import ASTCall, distinct, e_forward, n, rows, serialize_binding_ops
from graphistry.compute.chain_remote import chain_remote_generic
from graphistry.compute.exceptions import GFQLTypeError
from graphistry.compute.gfql.cypher.api import cypher_to_gfql
from graphistry.compute.gfql.cypher.edge_property_columns import whole_relationship_uses
from graphistry.compute.gfql.cypher.parser import parse_cypher
from graphistry.tests.compute.gfql.routes.switch import ROUTES, routes_off

ENGINES = ["pandas", "polars"]
# two relationships in every graph
SHAPES = {"parallel": {"src": [1, 1], "dst": [2, 2]}, "path": {"src": [1, 2], "dst": [2, 3]}}
PROPERTIES: Dict[str, Dict[str, List[int]]] = {"no-property": {}, "equal-property": {"w": [5, 5]}}


def _graph(engine: str, columns: Dict[str, List[int]], bound: bool) -> Any:
    edges = pd.DataFrame({**columns, **({"eid": [7, 8]} if bound else {})})
    nodes = pd.DataFrame({"id": [1, 2, 3]})
    if engine == "polars":
        pl = pytest.importorskip("polars")
        edges, nodes = pl.from_pandas(edges), pl.from_pandas(nodes)
    return graphistry.edges(edges, "src", "dst", edge="eid" if bound else None).nodes(nodes, "id")


def _values(graph: Any, query: str, engine: str) -> List[int]:
    frame = graph.gfql(query, engine=engine)._nodes
    if not isinstance(frame, pd.DataFrame):
        frame = frame.to_pandas()
    return sorted(int(value) for value in frame["v"].tolist())


@pytest.mark.parametrize("bound", [False, True], ids=["no-edge-id", "edge-id"])
@pytest.mark.parametrize("properties", list(PROPERTIES))
@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("head", ["MATCH (a)-[r]->(b)", "MATCH ()-[r]->()"], ids=["named", "anonymous"])
@pytest.mark.parametrize(
    "tail,expected",
    [("WITH r, count(*) AS v RETURN v", [1, 1]), ("WITH DISTINCT r RETURN count(*) AS v", [2])],
    ids=["group", "distinct"],
)
@pytest.mark.parametrize("engine", ENGINES)
def test_grouping_and_distinct_keep_two_relationships_apart(
    engine: str, tail: str, expected: List[int], head: str, shape: str, properties: str, bound: bool
) -> None:
    graph = _graph(engine, {**SHAPES[shape], **PROPERTIES[properties]}, bound)

    assert _values(graph, f"{head} {tail}", engine) == expected


@pytest.mark.parametrize("bound", [False, True], ids=["no-edge-id", "edge-id"])
@pytest.mark.parametrize("properties", list(PROPERTIES))
@pytest.mark.parametrize("predicate,expected", [("r = s", [0]), ("r <> s", [1])], ids=["equal", "unequal"])
def test_pandas_compares_relationships_by_identity(
    predicate: str, expected: List[int], properties: str, bound: bool
) -> None:
    graph = _graph("pandas", {**SHAPES["path"], **PROPERTIES[properties]}, bound)
    query = f"MATCH (a)-[r]->(b)-[s]->(c) WHERE {predicate} RETURN count(*) AS v"

    assert _values(graph, query, "pandas") == expected


# A skipped whole-row distinct is sound only if the matched-edge table holds each relationship once.
@pytest.mark.parametrize(
    "columns",
    [
        {"src": [1, 1], "dst": [1, 1]},
        {"src": [1, 1], "dst": [1, 2]},
        {"src": [1, 2], "dst": [2, 1]},
        {"src": [1, 1, 1], "dst": [2, 2, 2]},
    ],
    ids=["self-loops", "self-loop-and-edge", "both-directions", "three-parallel"],
)
@pytest.mark.parametrize(
    "match",
    [
        "MATCH (a)-[r]->(b)",
        "MATCH (a)-[r]-(b)",
        "MATCH (a)<-[r]-(b)",
        "MATCH (a)-[r]->(b) WITH r ORDER BY r.w",
        "MATCH (a)-[r]->(b) WITH r LIMIT 100",
        "MATCH (a)-[r]->(b) WITH r WHERE r.w > 0",
        "MATCH (a)-[r]->(b) WITH DISTINCT r",
    ],
    ids=["directed", "undirected", "reverse", "ordered", "limited", "filtered", "repeated"],
)
@pytest.mark.parametrize("engine", ENGINES)
def test_distinct_relationships_counts_each_matched_relationship_once(
    engine: str, match: str, columns: Dict[str, List[int]]
) -> None:
    graph = _graph(engine, {**columns, "w": [5] * len(columns["src"])}, bound=False)

    assert _values(graph, f"{match} WITH DISTINCT r RETURN count(*) AS v", engine) == [len(columns["src"])]


def test_polars_results_do_not_gain_the_identity_column() -> None:
    graph = _graph("polars", {**SHAPES["parallel"], "w": [5, 5]}, bound=False)
    bindings = serialize_binding_ops([n(name="a"), e_forward(name="r"), n(name="b")])

    for calls in ([rows(binding_ops=bindings)], [rows(binding_ops=bindings), distinct()]):
        table = graph.gfql(calls, engine="polars")._nodes
        assert not [column for column in table.columns if "__gfql_edge_index" in column]
        assert table.height == 2


def test_written_reads_of_the_internal_name_are_unchanged() -> None:
    graph = _graph("pandas", SHAPES["path"], bound=False)
    query = "MATCH (a)-[r]->(b) WHERE r['__gfql_edge_index_0__'] IS NULL RETURN a.id AS v"

    assert _values(graph, query, "pandas") == [1, 2]


# rows() carries the internal identity only for relationships the query uses as whole entities.
_HELD = "r.__gfql_edge_index_0__"
_PAIR = "MATCH (a)-[r]->(b) "


def _rows_params(query: str) -> Dict[str, Any]:
    ops = cypher_to_gfql(_PAIR + query).to_json()["chain"]
    return next(op["params"] for op in ops if op["type"] == "Call" and op["function"] == "rows")


def _binding_columns(params: Dict[str, Any]) -> List[str]:
    """Polars binding table itself: the chain exit drops added identity columns. pandas holds the edge index either way."""
    from graphistry.compute.gfql.lazy.engine.polars.row_pipeline import binding_rows_polars
    table = binding_rows_polars(
        _graph("polars", {**SHAPES["parallel"], **PROPERTIES["equal-property"]}, False), params["binding_ops"],
        attach_prop_columns=params.get("attach_prop_columns"), identity_aliases=params.get("identity_aliases"),
    )
    assert table is not None
    return list(table._nodes.columns)


@pytest.mark.parametrize(
    "query,decision,held",
    [
        ("RETURN a.id AS i, r.w AS w", [], False),
        ("WHERE r.w > 0 AND a.id = 1 RETURN b.id AS i", [], False),
        ("WHERE r.w > 0 OR NOT a.id = 2 RETURN b.id AS i", [], False),
        ("RETURN a.id AS i, count(r) AS c", [], False),
        ("RETURN a.id AS i, count(DISTINCT r) AS c", ["r"], True),
        ("RETURN a.id AS i, type(r) AS t", ["r"], True),
        ("WHERE r IS NOT NULL AND a.id = 1 RETURN b.id AS i", ["r"], True),
        ("WHERE (a)-[]->() RETURN b.id AS i", [], False),
        ("WHERE (a)-[r]->(b) RETURN b.id AS i", None, True),
    ],
    ids=["property", "where-and", "where-or-not", "count", "count-distinct", "function", "where-whole", "pattern-elsewhere", "undecided"],
)
def test_identity_column_follows_the_whole_use_decision(query: str, decision: Any, held: bool) -> None:
    params = _rows_params(query)

    assert params.get("identity_aliases") == decision
    assert (_HELD in _binding_columns(params)) is held


def test_rows_without_the_decision_keeps_the_identity() -> None:
    params = _rows_params("RETURN a.id AS i, r.w AS w")
    del params["identity_aliases"]

    assert _HELD in _binding_columns(params)


def test_identity_decision_must_be_a_list_of_names() -> None:
    with pytest.raises(GFQLTypeError):
        ASTCall("rows", {"identity_aliases": [1]}).validate()


def test_identity_decision_stays_off_the_remote_wire() -> None:
    graph = MagicMock()
    graph._dataset_id, graph._privacy, graph._url_params = "test-dataset", None, {}
    graph._edges, graph._nodes = pd.DataFrame({"s": [0], "d": [1]}), pd.DataFrame({"id": [0, 1]})
    graph.session.api_token, graph.session.certificate_validation = "test-token", True
    graph.base_url_server.return_value = "https://test.graphistry.com"
    response = MagicMock(ok=True, json=lambda: {"nodes": [], "edges": []}, headers={"content-type": "application/json"})
    query = _PAIR + "RETURN a.id AS i, r.w AS w"

    with patch("graphistry.compute.chain_remote.requests.post", return_value=response) as post:
        chain_remote_generic(graph, query, format="json")

    sent = json.dumps(post.call_args.kwargs["json"])
    assert '"binding_ops"' in sent and "identity_aliases" not in sent


def _indexed_graph(engine: str) -> Any:
    """Seed 1 has two parallel relationships; the rest of the graph makes the seed selective enough for the index."""
    edges = pd.DataFrame({"src": [1, 1] + list(range(10, 400)), "dst": [2, 2] + list(range(11, 401)), "w": [5] * 392})
    nodes = pd.DataFrame({"id": list(range(1, 402))})
    if engine == "polars":
        pl = pytest.importorskip("polars")
        edges, nodes = pl.from_pandas(edges), pl.from_pandas(nodes)
    return graphistry.edges(edges, "src", "dst").nodes(nodes, "id").gfql_index_all(engine=engine)


# Every identity behaviour on three named routes. Seeded, because the index only serves seeded patterns.
ROUTE_NAMES = ["generic", "indexed", "scan"]
# two relationships leave node 1 in both
SEEDED = {"parallel": {"src": [1, 1], "dst": [2, 2]}, "fork": {"src": [1, 1], "dst": [2, 3]}}


def _seeded_graph(engine: str, shape: str, properties: str, bound: bool, extra: Sequence[Tuple[int, int]] = ()) -> Any:
    """The shape, optional ``extra`` relationships, and unrelated ones that make node 1 a selective seed."""
    far = range(10, 400)
    src = SEEDED[shape]["src"] + [s for s, _ in extra] + list(far)
    dst = SEEDED[shape]["dst"] + [d for _, d in extra] + [i + 1 for i in far]
    columns: Dict[str, List[int]] = {"src": src, "dst": dst}
    columns.update({name: [values[0]] * len(src) for name, values in PROPERTIES[properties].items()})
    if bound:
        columns["eid"] = list(range(len(src)))
    edges, nodes = pd.DataFrame(columns), pd.DataFrame({"id": list(range(1, 402))})
    if engine == "polars":
        pl = pytest.importorskip("polars")
        edges, nodes = pl.from_pandas(edges), pl.from_pandas(nodes)
    return graphistry.edges(edges, "src", "dst", edge="eid" if bound else None).nodes(nodes, "id")


def _served_by_index(
    graph: Any, query: str, engine: str, monkeypatch: pytest.MonkeyPatch, off: Sequence[str] = ()
) -> Tuple[List[int], List[bool]]:
    """The answer, and whether the indexed bindings kernel served each time it was asked."""
    from graphistry.compute.gfql.index import bindings as indexed_bindings
    served: List[bool] = []
    original = indexed_bindings._try_indexed_connected_bindings_state

    def spy(*args: Any, **kwargs: Any) -> Any:
        state = original(*args, **kwargs)
        served.append(state is not None)
        return state

    # the spy goes in first, so that leaving routes_off and then monkeypatch both restore what they found
    monkeypatch.setattr(indexed_bindings, "_try_indexed_connected_bindings_state", spy)
    with routes_off(off):
        return _values(graph, query, engine), served


def _on_route(
    route: str, graph: Any, query: str, engine: str, monkeypatch: pytest.MonkeyPatch
) -> Tuple[List[int], List[bool]]:
    """Answer ``query`` on the named route; also report each time the indexed bindings kernel was asked."""
    if route == "indexed":
        graph = graph.gfql_index_all(engine=engine)
    return _served_by_index(graph, query, engine, monkeypatch, off=ROUTES if route == "generic" else ())


@pytest.mark.parametrize("bound", [False, True], ids=["no-edge-id", "edge-id"])
@pytest.mark.parametrize("properties", list(PROPERTIES))
@pytest.mark.parametrize("shape", list(SEEDED))
@pytest.mark.parametrize(
    "head", ["MATCH (a {id: 1})-[r]->(b)", "MATCH ({id: 1})-[r]->()"], ids=["named", "anonymous"]
)
@pytest.mark.parametrize(
    "tail,expected",
    [("WITH r, count(*) AS v RETURN v", [1, 1]), ("WITH DISTINCT r RETURN count(*) AS v", [2])],
    ids=["group", "distinct"],
)
@pytest.mark.parametrize("route", ROUTE_NAMES)
@pytest.mark.parametrize("engine", ENGINES)
def test_every_route_keeps_two_relationships_apart(
    engine: str, route: str, tail: str, expected: List[int],
    head: str, shape: str, properties: str, bound: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = _seeded_graph(engine, shape, properties, bound)

    answer, served = _on_route(route, graph, f"{head} {tail}", engine, monkeypatch)

    assert answer == expected
    if route != "indexed":
        assert not any(served)


# DISTINCT r reads the matched-relationship table, which never consults the bindings index, so only grouping is pinned.
@pytest.mark.route_engaged("indexed-kernel")
@pytest.mark.parametrize("bound", [False, True], ids=["no-edge-id", "edge-id"])
@pytest.mark.parametrize("properties", list(PROPERTIES))
@pytest.mark.parametrize("shape", list(SEEDED))
@pytest.mark.parametrize(
    "head", ["MATCH (a {id: 1})-[r]->(b)", "MATCH ({id: 1})-[r]->()"], ids=["named", "anonymous"]
)
@pytest.mark.parametrize("engine", ENGINES)
def test_the_index_serves_grouping_by_relationship(
    engine: str, head: str, shape: str, properties: str, bound: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    graph = _seeded_graph(engine, shape, properties, bound)

    _, served = _on_route("indexed", graph, f"{head} WITH r, count(*) AS v RETURN v", engine, monkeypatch)

    assert served == [True]


_FILTERED = "MATCH (a {id: 1})-[r]->(b) WHERE r.w = 5 WITH r, count(*) AS v RETURN v"


@pytest.mark.parametrize("bound", [False, True], ids=["no-edge-id", "edge-id"])
@pytest.mark.parametrize("route", ROUTE_NAMES)
@pytest.mark.parametrize("engine", ENGINES)
def test_every_route_groups_filtered_relationships_apart(
    engine: str, route: str, bound: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    graph = _seeded_graph(engine, "parallel", "equal-property", bound)
    answer, served = _on_route(route, graph, _FILTERED, engine, monkeypatch)

    assert answer == [1, 1]
    if route != "indexed":
        assert not any(served)


@pytest.mark.route_engaged("indexed-kernel")
@pytest.mark.parametrize("bound", [False, True], ids=["no-edge-id", "edge-id"])
@pytest.mark.parametrize("engine", ENGINES)
def test_the_index_serves_filtered_grouping(engine: str, bound: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    graph = _seeded_graph(engine, "parallel", "equal-property", bound)

    _, served = _on_route("indexed", graph, _FILTERED, engine, monkeypatch)

    assert served == [True]


def _two_hop(predicate: str) -> str:
    return f"MATCH (a {{id: 1}})-[r]->(b)-[s]->(c) WHERE {predicate} RETURN count(*) AS v"


@pytest.mark.parametrize("bound", [False, True], ids=["no-edge-id", "edge-id"])
@pytest.mark.parametrize("predicate,expected", [("r = s", [0]), ("r <> s", [2])], ids=["equal", "unequal"])
@pytest.mark.parametrize("route", ROUTE_NAMES)
def test_every_route_compares_relationships_by_identity(
    route: str, predicate: str, expected: List[int], bound: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    graph = _seeded_graph("pandas", "parallel", "equal-property", bound, extra=[(2, 3)])

    answer, served = _on_route(route, graph, _two_hop(predicate), "pandas", monkeypatch)

    assert answer == expected
    if route != "indexed":
        assert not any(served)


@pytest.mark.route_engaged("indexed-kernel")
@pytest.mark.parametrize("bound", [False, True], ids=["no-edge-id", "edge-id"])
@pytest.mark.parametrize("predicate", ["r = s", "r <> s"], ids=["equal", "unequal"])
def test_the_index_serves_relationship_comparisons(
    predicate: str, bound: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    graph = _seeded_graph("pandas", "parallel", "equal-property", bound, extra=[(2, 3)])

    _, served = _on_route("indexed", graph, _two_hop(predicate), "pandas", monkeypatch)

    assert served == [True]


@pytest.mark.parametrize("indexed", [False, True], ids=["scan", "indexed"])
@pytest.mark.parametrize("engine", ENGINES)
def test_native_rows_over_a_named_middle_gains_no_identity_column(engine: str, indexed: bool) -> None:
    graph = _indexed_graph(engine) if indexed else _graph(engine, SHAPES["parallel"], False)
    query = [n({"id": 1}, name="a"), e_forward(name="r"), n(name="b"), rows()]

    table = graph.gfql(query, engine=engine)._nodes

    assert len(table) == 2
    assert not [column for column in table.columns if "__gfql_edge_index" in column]


# Index features that decide which edge rows the indexed route gathers: typed adjacency and mixed-signedness ids.
def _parallel_pair_frames(engine: str, endpoint_dtype: str) -> Tuple[Any, Any]:
    far = list(range(10, 400))
    edges = pd.DataFrame({"src": [1, 1] + far, "dst": [2, 2] + [i + 1 for i in far]})
    edges = edges.astype(endpoint_dtype).assign(type="T")
    nodes = pd.DataFrame({"id": list(range(1, 402))}).astype("int64")
    if engine == "polars":
        pl = pytest.importorskip("polars")
        edges, nodes = pl.from_pandas(edges), pl.from_pandas(nodes)
    return edges, nodes


_ID_CASES = pytest.mark.parametrize("endpoint_dtype,typed", [("int64", True), ("uint64", False), ("uint64", True)],
                                    ids=["typed", "unsigned-endpoints", "typed-unsigned"])


def _ids_answer(
    engine: str, endpoint_dtype: str, typed: bool, monkeypatch: pytest.MonkeyPatch
) -> Tuple[List[int], List[bool]]:
    edges, nodes = _parallel_pair_frames(engine, endpoint_dtype)
    graph = graphistry.edges(edges, "src", "dst").nodes(nodes, "id").gfql_index_all(engine=engine)
    if typed:
        graph = graph.gfql_index_edges(type_column="type", type_values=["T"], engine=engine)
    return _served_by_index(graph, "MATCH (a {id: 1})-[r:T]->(b) WITH r, count(*) AS v RETURN v", engine, monkeypatch)


@_ID_CASES
@pytest.mark.parametrize("engine", ENGINES)
def test_indexed_identity_with_typed_adjacency_and_mixed_ids(
    engine: str, endpoint_dtype: str, typed: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _ids_answer(engine, endpoint_dtype, typed, monkeypatch)[0] == [1, 1]


@pytest.mark.route_engaged("indexed-kernel")
@pytest.mark.parametrize("engine,endpoint_dtype,typed", [
    ("pandas", "int64", True), ("pandas", "uint64", False), ("pandas", "uint64", True), ("polars", "int64", True),
], ids=["pandas-typed", "pandas-unsigned", "pandas-typed-unsigned", "polars-typed"])
def test_the_index_serves_typed_adjacency_and_mixed_ids(
    engine: str, endpoint_dtype: str, typed: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the Polars index declines unsigned endpoints beside signed node ids, so those are result checks only
    assert _ids_answer(engine, endpoint_dtype, typed, monkeypatch)[1] == [True]


# A named path and a graph built by GRAPH { } do not by themselves use a relationship as a whole value.
_NAMED = "MATCH p = (a)-[r]->(b) "
_CONSTRUCTED = "GRAPH g1 = GRAPH { MATCH (a)-[e]->(b) } USE g1 MATCH (a)-[r]->(b) "
_HEADS = pytest.mark.parametrize("head", [_NAMED, _CONSTRUCTED], ids=["named-path", "graph-constructor"])


@_HEADS
@pytest.mark.parametrize("engine", ENGINES)
def test_named_paths_and_constructed_graphs_keep_relationships_apart(engine: str, head: str) -> None:
    graph = _graph(engine, {**SHAPES["parallel"], **PROPERTIES["equal-property"]}, False)

    assert _values(graph, f"{head}WITH r, count(*) AS v RETURN v", engine) == [1, 1]


@_HEADS
@pytest.mark.parametrize(
    "tail,held", [("RETURN a.id AS i, r.w AS v", False), ("RETURN a.id AS i, count(DISTINCT r) AS v", True)],
    ids=["property", "whole"],
)
def test_named_paths_and_constructed_graphs_carry_identity_only_for_whole_uses(
    head: str, tail: str, held: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from graphistry.compute.gfql.lazy.engine.polars import row_pipeline
    seen: List[List[str]] = []
    finish = row_pipeline._finish_binding_rows_polars

    def spy(*args: Any, **kwargs: Any) -> Any:
        out = finish(*args, **kwargs)
        if out.graph is not None:
            seen.append(list(out.graph._nodes.columns))
        return out

    monkeypatch.setattr(row_pipeline, "_finish_binding_rows_polars", spy)
    graph = _graph("polars", {**SHAPES["parallel"], **PROPERTIES["equal-property"]}, False)

    graph.gfql(head + tail, engine="polars")

    assert seen and any(_HELD in columns for columns in seen) is held


def test_an_expression_naming_the_path_leaves_the_identity_question_open() -> None:
    query = parse_cypher(_NAMED + "RETURN length(p) AS v")

    assert whole_relationship_uses(query, {"r": e_forward(name="r")}, None) is None


# Five relationships with one property value each: only identity tells them apart. Engines that decline are not listed.
_FIVE = {"src": [1, 1, 1, 2, 3], "dst": [2, 2, 3, 3, 4], "w": [5, 5, 5, 5, 5]}
_FIVE_CASES = [
    ('MATCH p = (a)-[r]->(b) WITH r, count(*) AS c RETURN count(*) AS v',
     5, ('pandas', 'polars')),
    ('MATCH p = (a)-[r]->(b) WITH DISTINCT r RETURN count(*) AS v',
     5, ('pandas', 'polars')),
    ('MATCH p = (a)-[r]->(b) RETURN count(DISTINCT r) AS v',
     5, ('pandas',)),
    ('MATCH p = (a)-[r]->(b) RETURN count(r) AS v',
     5, ('pandas',)),
    ('MATCH p = (a)-[r]->(b) RETURN count(*) AS v',
     5, ('pandas', 'polars')),
    ('MATCH p = (a)-[r]->(b)-[q]->(c) WHERE r = q RETURN count(*) AS v',
     0, ('pandas',)),
    ('GRAPH g1 = GRAPH { MATCH (a)-[e]->(b) } USE g1 MATCH (a)-[r]->(b) WITH r, count(*) AS c RETURN count(*) AS v',
     5, ('pandas', 'polars')),
    ('GRAPH g1 = GRAPH { MATCH (a)-[e]->(b) } USE g1 MATCH (a)-[r]->(b) WITH DISTINCT r RETURN count(*) AS v',
     5, ('pandas', 'polars')),
    ('GRAPH g1 = GRAPH { MATCH (a)-[e]->(b) } USE g1 MATCH (a)-[r]->(b) RETURN count(DISTINCT r) AS v',
     5, ('pandas',)),
    ('GRAPH g1 = GRAPH { MATCH (a)-[e]->(b) } USE g1 MATCH (a)-[r]->(b) RETURN count(*) AS v',
     5, ('pandas', 'polars')),
    ('MATCH (a)-[r]->(b) RETURN count(CASE WHEN r IS NULL THEN 1 END) AS v',
     0, ('pandas',)),
    ('MATCH (a)-[r]->(b) WITH count(r) AS c, r RETURN count(*) AS v',
     5, ('pandas', 'polars')),
]


@pytest.mark.parametrize("route", ROUTE_NAMES)
@pytest.mark.parametrize(
    "engine,query,expected", [(engine, query, expected) for query, expected, listed in _FIVE_CASES for engine in listed],
)
def test_named_paths_and_constructed_graphs_over_five_equal_relationships(
    engine: str, query: str, expected: int, route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    edges, nodes = pd.DataFrame(_FIVE), pd.DataFrame({"id": [1, 2, 3, 4]})
    if engine == "polars":
        pl = pytest.importorskip("polars")
        edges, nodes = pl.from_pandas(edges), pl.from_pandas(nodes)
    graph = graphistry.edges(edges, "src", "dst").nodes(nodes, "id")

    answer, _ = _on_route(route, graph, query, engine, monkeypatch)

    assert answer == [expected]


# the name of the identity column we add when no edge id is bound; a user's own column of that name stays theirs
_RESERVED = "__gfql_edge_index_0__"


def _reserved_name_frame(engine: str, holder: str, query: Any) -> pd.DataFrame:
    nodes = pd.DataFrame({"id": [1, 2, 3], **({_RESERVED: [7, 8, 9]} if holder == "node" else {})})
    edges = pd.DataFrame({"src": [1, 2], "dst": [2, 3], **({_RESERVED: [70, 80]} if holder == "edge" else {})})
    if engine == "polars":
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    frame = graphistry.edges(edges, "src", "dst").nodes(nodes, "id").gfql(query, engine=engine)._nodes
    return frame if isinstance(frame, pd.DataFrame) else frame.to_pandas()


@pytest.mark.parametrize(
    "holder,query,expected",
    [
        ("node", f"MATCH (a) RETURN a['{_RESERVED}'] AS v", [7, 8, 9]),
        ("node", f"MATCH (a) RETURN a.{_RESERVED} AS v", [7, 8, 9]),
        ("node", f"MATCH (a)-[r]->(b) WHERE a['{_RESERVED}'] > 7 RETURN b.id AS v", [3]),
        ("edge", f"MATCH (a)-[r]->(b) RETURN r['{_RESERVED}'] AS v", [70, 80]),
        ("edge", f"MATCH ()-[r]->() RETURN r['{_RESERVED}'] AS v", [70, 80]),
        ("edge", f"MATCH (a)-[r]->(b) RETURN r.{_RESERVED} AS v", [70, 80]),
        ("edge", f"MATCH (a)-[r]->(b) WHERE r['{_RESERVED}'] > 70 RETURN b.id AS v", [3]),
    ],
)
@pytest.mark.parametrize("engine", ENGINES)
def test_a_user_property_with_the_identity_name_is_read(engine: str, holder: str, query: str, expected: List[int]) -> None:
    assert sorted(_reserved_name_frame(engine, holder, query)["v"].tolist()) == expected


@pytest.mark.parametrize("engine", ENGINES)
def test_a_whole_node_is_returned_as_before_when_a_node_property_has_the_identity_name(engine: str) -> None:
    frame = _reserved_name_frame(engine, "node", "MATCH (a)-[r]->(b) RETURN a ORDER BY a.id")

    assert list(frame.columns) == ["a.id"]


@pytest.mark.parametrize("holder,kept", [("node", {"a": [7, 8], "b": [8, 9]}), ("edge", {"r": [70, 80]})])
@pytest.mark.parametrize("engine", ENGINES)
def test_native_rows_keep_user_columns_with_the_identity_name(engine: str, holder: str, kept: Dict[str, List[int]]) -> None:
    chain = [rows(binding_ops=serialize_binding_ops([n(name="a"), e_forward(name="r"), n(name="b")]))]
    frame = _reserved_name_frame(engine, holder, chain)

    assert {alias: sorted(frame[f"{alias}.{_RESERVED}"].tolist()) for alias in kept} == kept
    if engine == "polars" and holder == "node":
        assert f"r.{_RESERVED}" not in frame.columns  # ours, and not part of the answer


@pytest.mark.parametrize("head", ["MATCH (a)-[r]->(b)", "MATCH ()-[r]->()"], ids=["named", "anonymous"])
@pytest.mark.parametrize("engine", ENGINES)
def test_the_identity_we_add_is_not_readable(engine: str, head: str) -> None:
    query = f"{head} RETURN r['{_RESERVED}'] AS v"
    if engine == "polars":
        with pytest.raises(NotImplementedError):
            _reserved_name_frame(engine, "neither", query)
    else:
        assert _reserved_name_frame(engine, "neither", query)["v"].isna().all()
