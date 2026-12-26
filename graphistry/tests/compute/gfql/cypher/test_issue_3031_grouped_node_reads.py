"""Reads of a node after ``WITH node, <aggregate>`` give the matched node's own values on every engine."""
import warnings

import numpy as np
import pandas as pd
import pytest

import graphistry
from graphistry.compute.exceptions import GFQLSchemaError
from graphistry.tests.gpu_lanes import CUDF_LANE, POLARS_GPU_LANE

try:
    import polars as pl
except ImportError:
    pl = None

ENGINES = [
    "pandas",
    pytest.param("polars", marks=pytest.mark.skipif(pl is None, reason="polars not installed")),
    pytest.param("polars-gpu", marks=pytest.mark.skipif(pl is None or not POLARS_GPU_LANE, reason="requires actual polars-gpu")),
    pytest.param("cudf", marks=pytest.mark.skipif(not CUDF_LANE, reason="cudf tests need TEST_CUDF=1")),
]
POLARS_ENGINES = ENGINES[1:3]
NODES = {"id": [1, 2, 3], "k": ["x", "x", "y"], "v": [1, 2, 3]}
EDGES = {"s": [1, 1, 2, 3], "d": [2, 3, 3, 3]}
GROUP = "MATCH (a) WITH a, count(*) AS c "


def _graph(engine, nodes=NODES, edges=EDGES, id_column="id"):
    if engine == "pandas":
        frames = pd.DataFrame(nodes), pd.DataFrame(edges)
    elif engine == "cudf":
        cudf = pytest.importorskip("cudf")
        frames = cudf.DataFrame(nodes), cudf.DataFrame(edges)
    else:
        frames = pl.DataFrame(nodes), pl.DataFrame(edges)
    return graphistry.nodes(frames[0], id_column).edges(frames[1], "s", "d")


def _table(graph, query, engine, **kwargs):
    table = graph.gfql(query, engine=engine, **kwargs)._nodes
    if engine in ("polars", "polars-gpu"):
        return list(table.columns), table.rows()
    table = table.to_pandas() if engine == "cudf" else table
    rows = [tuple(None if value is None or value != value else value for value in row)
            for row in table.itertuples(index=False, name=None)]
    return list(table.columns), rows


@pytest.mark.parametrize("query, columns, expected", [
    (GROUP + "RETURN a.id, a.k", ["a.id", "a.k"], [(1, "x"), (2, "x"), (3, "y")]),
    ("MATCH (a) WITH a AS b, sum(a.v) AS s RETURN b.id AS id, b.k AS k, s", ["id", "k", "s"], [(1, "x", 1), (2, "x", 2), (3, "y", 3)]),
    ("MATCH (a) WITH a, a AS b, count(*) AS c RETURN a.id AS id, b.v AS v", ["id", "v"], [(1, 1), (2, 2), (3, 3)]),
    ("MATCH (a) WITH a, a.v AS k, count(*) AS c RETURN a.k AS z, k", ["z", "k"], [("x", 1), ("x", 2), ("y", 3)]),
    ("MATCH (a) WITH a, a.v AS `a.k`, count(*) AS c RETURN a.k AS z", ["z"], [(1,), (2,), (3,)]),
    ("MATCH (a) WITH a, count(*) AS `n of a` RETURN a.id AS id, `n of a` AS n", ["id", "n"], [(1, 1), (2, 1), (3, 1)]),
    (GROUP + "RETURN 7 AS seven, a.id AS id", ["seven", "id"], [(7, 1), (7, 2), (7, 3)]),
    (GROUP + "RETURN CASE WHEN a.v > 1 THEN a.k ELSE 'n' END AS r", ["r"], [("n",), ("x",), ("y",)]),
    (GROUP + "RETURN a.k AS k, sum(c) AS n", ["k", "n"], [("x", 2), ("y", 1)]),
    (GROUP + "RETURN DISTINCT a.k AS k", ["k"], [("x",), ("y",)]),
    (GROUP + "WITH a AS b, sum(c) AS n RETURN b.id AS id, b.v AS v", ["id", "v"], [(1, 1), (2, 2), (3, 3)]),
    (GROUP + "WHERE c > 5 RETURN a.id AS id, a.k AS k", ["id", "k"], []),
    ("MATCH (a {k: 'x'}) WITH a, count(*) AS c RETURN a.id AS id", ["id"], [(1,), (2,)]),
    (GROUP + "RETURN a.id AS i UNION MATCH (b) WITH b, count(*) AS c RETURN b.v + 1 AS i", ["i"], [(1,), (2,), (3,), (4,)]),
], ids=["unnamed-output", "rename", "two-names", "shadowing-output", "dotted-output", "unparsed-name", "constant",
        "case", "regroup", "distinct", "second-with", "empty", "inline-map", "union"])
@pytest.mark.parametrize("engine", ENGINES)
def test_reads_give_the_nodes_own_values(engine, query, columns, expected):
    out, rows = _table(_graph(engine), query, engine)
    assert out == columns
    assert sorted(rows) == expected


@pytest.mark.parametrize("tail, columns, expected", [
    ("RETURN a, c", ["a", "c"], [("({k: 'x', v: 1})", 1), ("({k: 'x', v: 2})", 1), ("({k: 'y', v: 3})", 1)]),
    ("RETURN *", ["a", "c"], [("({k: 'x', v: 1})", 1), ("({k: 'x', v: 2})", 1), ("({k: 'y', v: 3})", 1)]),
    ("WHERE a.k = 'x' RETURN *", ["a", "c"], [("({k: 'x', v: 1})", 1), ("({k: 'x', v: 2})", 1)]),
    ("ORDER BY a.v DESC RETURN *", ["a", "c"], [("({k: 'y', v: 3})", 1), ("({k: 'x', v: 2})", 1), ("({k: 'x', v: 1})", 1)]),
    ("WHERE a.k = 'x' RETURN DISTINCT a", ["a"], [("({k: 'x', v: 1})",), ("({k: 'x', v: 2})",)]),
    ("WHERE a.k = 'x' WITH a, sum(c) AS s RETURN a, s", ["a", "s"], [("({k: 'x', v: 1})", 1), ("({k: 'x', v: 2})", 1)]),
], ids=["return-node-control", "star-control", "where", "order", "distinct", "regroup"])
@pytest.mark.parametrize("engine", ENGINES)
def test_a_read_leaves_no_column_behind(engine, tail, columns, expected):
    assert _table(_graph(engine), GROUP + tail, engine) == (columns, expected)


@pytest.mark.parametrize("name", ["a.k", "a.id"])
@pytest.mark.parametrize("engine", ENGINES)
def test_an_output_named_like_a_property_read_is_kept(engine, name):
    query = f"MATCH (a) WITH a, a.v + 5 AS `{name}`, count(*) AS c ORDER BY {name} DESC LIMIT 2 RETURN *"
    assert _table(_graph(engine), query, engine) == (["a", name, "c"], [("({k: 'y', v: 3})", 8, 1), ("({k: 'x', v: 2})", 7, 1)])


@pytest.mark.parametrize("engine", ENGINES)
def test_null_ids_are_one_group_when_only_the_id_is_read(engine):
    nodes = {"id": ["n1", None, None], "k": ["x", "y", "y"]}
    rows = _table(_graph(engine, nodes, {"s": ["n1"], "d": ["n1"]}), GROUP + "RETURN a.id AS id, c", engine)[1]
    assert rows == [("n1", 1), (None, 2)]


@pytest.mark.parametrize("engine", POLARS_ENGINES)
def test_steps_written_by_hand(engine):
    from graphistry.compute.ast import ASTCall, group_by, n, order_by, rows, where_rows, with_
    steps = [n(name="a"), rows(table="nodes", source="a"),
             with_([("__gfql_entity_id__a__", "__gfql_node_id__"), ("a", "__node_entity__(a)")]),
             group_by(["__gfql_entity_id__a__", "a"], [("c", "count")])]
    grouped = _graph(engine).gfql(steps, engine=engine)._nodes
    for step in (where_rows(expr="a.v > 1"), order_by([("a.v", "desc")])):
        assert _graph(engine).gfql([*steps, step], engine=engine)._nodes.columns == grouped.columns
    bare = _graph(engine).gfql([*steps, ASTCall("select", {"items": ["a.id", "c", ["k", "a.k"]]})], engine=engine)._nodes
    assert (bare.columns, bare.rows()) == (["a.id", "c", "k"], [(1, 1, "x"), (2, 1, "x"), (3, 1, "y")])


@pytest.mark.parametrize("items, expected", [
    ([("z", "a.v")], {"z": [1, 2, 3]}),
    ([("a.v", "a.v")], {"a.v": [1, 2, 3]}),
    (["a.v"], {"a.v": [1, 2, 3]}),
    ([("a.v", "a.v"), ("z", "a.k")], {"a.v": [1, 2, 3], "z": ["x", "x", "y"]}),
    ([("z", "a.k"), ("a.v", "a.v")], {"z": ["x", "x", "y"], "a.v": [1, 2, 3]}),
    ([("c", "a.v")], {"c": [1, 2, 3]}),
], ids=["read", "named-like-the-read", "bare", "both", "both-reversed", "overwrite"])
@pytest.mark.parametrize("engine", ENGINES)
def test_an_extending_with_adds_only_its_own_outputs(engine, items, expected):
    from graphistry.compute.ast import group_by, n, rows, with_
    steps = [n(name="a"), rows(table="nodes", source="a"),
             with_([("__gfql_entity_id__a__", "__gfql_node_id__"), ("a", "__node_entity__(a)")]),
             group_by(["__gfql_entity_id__a__", "a"], [("c", "count")])]
    out, table = _table(_graph(engine), [*steps, with_(items, extend=True)], engine)
    columns = {name: [row[i] for row in table] for i, name in enumerate(out)}
    assert out[1:] == list(dict.fromkeys(["a", "c", *expected]))
    assert {name: columns[name] for name in expected} == expected


@pytest.mark.parametrize("query", [
    GROUP + "RETURN [a IN [{k: 'q'}] | a.nope] AS l",
    GROUP + "WHERE any(a IN [{k: 'q'}] WHERE a.nope = 1) RETURN c",
], ids=["comprehension", "quantifier"])
@pytest.mark.parametrize("strict", ["strict", "warn"])
@pytest.mark.parametrize("engine", POLARS_ENGINES)
def test_a_loop_variable_named_like_the_node_is_not_the_node(engine, strict, query):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(NotImplementedError):
            _table(_graph(engine), query, engine, strict=strict)


@pytest.mark.parametrize("engine", POLARS_ENGINES)
def test_a_read_outside_the_loop_is_still_the_nodes(engine):
    query = GROUP + "WHERE any(a IN [a.nope] WHERE a = 1) RETURN c"
    with pytest.raises(GFQLSchemaError, match="a.nope"):
        _table(_graph(engine), query, engine, strict="strict")


@pytest.mark.parametrize("tail, page", [
    ("", slice(None)), ("LIMIT 50", slice(50)), ("SKIP 2000 LIMIT 50", slice(2000, 2050)),
], ids=["all", "limit", "skip-limit"])
@pytest.mark.parametrize("engine", ENGINES)
def test_rows_keep_the_match_order(engine, tail, page):
    ids = np.random.default_rng(3).permutation(5000).tolist()
    graph = _graph(engine, {"id": ids, "v": [3 * i for i in ids]}, {"s": ids[:2], "d": ids[2:4]})
    rows = _table(graph, GROUP + "RETURN a.id AS id, a.v AS v " + tail, engine)[1]
    assert rows == [(i, 3 * i) for i in ids][page]


@pytest.mark.parametrize("nodes, query, expected", [
    ({"id": [1, 1, 1, 2], "k": ["x", "x", "x", "y"]}, GROUP + "RETURN a.id AS id, a.k AS k, c", [(1, "x", 3), (2, "y", 1)]),
    ({"id": [1, 1, 2], "k": ["x", "x", "y"], "v": [1, 2, 3]}, GROUP + "RETURN a.id AS id, a.k AS k, c", [(1, "x", 1), (1, "x", 1), (2, "y", 1)]),
    ({"id": [1, 1, 2], "k": ["x", "y", "y"]}, GROUP + "RETURN a.id AS id, c", [(1, 1), (1, 1), (2, 1)]),
    ({"id": [1, 1, 2], "k": ["x", "y", "z"]}, "MATCH (a {id: 2}) WITH a, count(*) AS c RETURN a.id AS id, a.k AS k", [(2, "z")]),
    ({"id": [None, None, 2.5], "k": ["x", "y", "z"]}, "MATCH (a {k: 'z'}) WITH a, count(*) AS c RETURN a.id AS id, a.k AS k", [(2.5, "z")]),
], ids=["equal", "other-property-differs", "id-only", "conflict-not-matched", "null-not-matched"])
@pytest.mark.parametrize("engine", ENGINES)
def test_repeated_and_null_ids_never_add_rows(engine, nodes, query, expected):
    assert sorted(_table(_graph(engine, nodes), query, engine)[1]) == expected


@pytest.mark.parametrize("nodes", [
    {"id": [1, 1, 2], "k": ["x", "y", "y"]},
    {"id": ["n1", None, "n3"], "k": ["x", "y", "z"]},
    {"id": ["n1", None, None], "k": ["x", "y", "z"]},
], ids=["conflict", "null-id", "null-ids"])
@pytest.mark.parametrize("engine", POLARS_ENGINES)
def test_a_property_the_id_does_not_settle_is_refused(engine, nodes):
    edges = {"s": nodes["id"][:1], "d": nodes["id"][:1]}
    with pytest.raises(NotImplementedError, match="select"):
        _table(_graph(engine, nodes, edges), GROUP + "RETURN a.k AS k", engine)


@pytest.mark.parametrize("values, dtype", [
    ([2**53 + 1, None, 3], "Int64"), ([2**53 + 1, 2**64 - 1, 0], "UInt64"), ([2**64 - 1, None, 0], "UInt64"),
    ([True, False, True], "Boolean"), ([True, None, False], "Boolean"), (["x", None, "12"], "String"),
], ids=["int-nulls", "uint64", "uint64-nulls", "bool", "bool-nulls", "string-nulls"])
@pytest.mark.parametrize("engine", POLARS_ENGINES)
def test_values_and_dtypes_are_exact(engine, values, dtype):
    dtype = getattr(pl, dtype)
    graph = _graph(engine, {"id": pl.Series([2**53, 2**53 + 1, 2**64 - 1], dtype=pl.UInt64), "p": pl.Series(values, dtype=dtype)},
                   {"s": pl.Series([2**53], dtype=pl.UInt64), "d": pl.Series([2**53 + 1], dtype=pl.UInt64)})
    out = graph.gfql(GROUP + "RETURN a.id AS id, a.p AS p", engine=engine)._nodes
    assert out.dtypes == [pl.UInt64, dtype]
    assert out.rows() == list(zip([2**53, 2**53 + 1, 2**64 - 1], values))


@pytest.mark.parametrize("nodes, id_column, query, expected", [
    ({"nid": [1, 2], "id": ["p", "q"]}, "nid", GROUP + "RETURN a.nid AS n, a.id AS i", [(1, "p"), (2, "q")]),
    ({"id": [1, 2], "a": ["p", "q"]}, "id", GROUP + "RETURN a.id AS n, a.a AS i", [(1, "p"), (2, "q")]),
    ({"id": [1, 2], "k": ["p", "q"], "__gfql_entity_id__a__": [8, 9]}, "id", "MATCH (a) WITH a, min(a.k) AS m RETURN a.id AS n, m", [(1, "p"), (2, "q")]),
], ids=["id-is-a-property", "alias-is-a-property", "hidden-name-is-a-property"])
@pytest.mark.parametrize("engine", POLARS_ENGINES)
def test_properties_with_special_names(engine, nodes, id_column, query, expected):
    assert _table(_graph(engine, nodes, id_column=id_column), query, engine)[1] == expected


@pytest.mark.parametrize("engine", POLARS_ENGINES)
def test_a_column_named_like_the_hidden_id_is_not_read_as_one(engine):
    nodes = {"id": [1, 2], "k": ["p", "q"], "__gfql_entity_id__a__": [8, 9]}
    assert _table(_graph(engine, nodes), "MATCH (a) WITH a RETURN a.id AS id", engine)[1] == [(1,), (2,)]


@pytest.mark.parametrize("prefix, read, expected", [
    ("GRAPH h = GRAPH { CALL graphistry.degree.write() } USE h ", "degree", [(1, 2), (2, 2), (3, 4)]),
    ("GRAPH f = GRAPH { MATCH (x)-[r]->(y) WHERE x.id = 1 } GRAPH h = GRAPH { USE f CALL graphistry.degree.write() } USE h ", "degree", [(1, 2), (2, 1), (3, 1)]),
    ("GRAPH f = GRAPH { MATCH (x)-[r]->(y) WHERE x.id = 2 } USE f ", "k", [(2, "x"), (3, "y")]),
], ids=["written", "filtered-then-written", "filtered"])
@pytest.mark.parametrize("stored", [False, True], ids=["new", "overwritten"])
@pytest.mark.parametrize("engine", ENGINES)
def test_reads_come_from_the_matched_graph(engine, stored, prefix, read, expected):
    nodes = {**NODES, "degree": [70, 80, 90]} if stored else NODES
    rows = _table(_graph(engine, nodes), f"{prefix}{GROUP}RETURN a.id AS id, a.{read} AS p", engine)[1]
    assert sorted(rows) == expected


@pytest.mark.parametrize("prop", ["nope", "a", "c"], ids=["unknown", "alias-name", "output-name"])
@pytest.mark.parametrize("engine", ENGINES)
def test_a_missing_property_is_null(engine, prop):
    rows = _table(_graph(engine), f"{GROUP}RETURN a.id AS id, a.{prop} AS p", engine, strict="quiet")[1]
    assert rows == [(1, None), (2, None), (3, None)]


@pytest.mark.parametrize("engine", POLARS_ENGINES)
def test_a_missing_property_follows_strict(engine):
    query = GROUP + "RETURN a.nope AS p"
    with pytest.raises(GFQLSchemaError, match="a.nope"):
        _table(_graph(engine), query, engine, strict="strict")
    with pytest.warns(UserWarning, match="nope"):
        assert _table(_graph(engine), query, engine, strict="warn")[1] == [(None,)] * 3


@pytest.mark.parametrize("engine", POLARS_ENGINES)
def test_lazy_frames(engine):
    graph = graphistry.nodes(pl.DataFrame(NODES).lazy(), "id").edges(pl.DataFrame(EDGES).lazy(), "s", "d")
    out = graph.gfql(GROUP + "RETURN a.id AS id, a.k AS k", engine=engine)._nodes
    assert out.lazy().collect().rows() == [(1, "x"), (2, "x"), (3, "y")]


TIES = {"id": [12, 17, 18, 5], "q": [1, 2, 2, 3], "z": [1, 1, 1, 1]}


@pytest.mark.parametrize("tail, expected", [
    ("ORDER BY a.q DESC", [5, 17, 18, 12]),
    ("ORDER BY a.q DESC LIMIT 2", [5, 17]),
    ("ORDER BY a.q DESC SKIP 1 LIMIT 1", [17]),
    ("ORDER BY a.z DESC, a.q DESC", [5, 17, 18, 12]),
    ("ORDER BY a.q", [12, 17, 18, 5]),
], ids=["desc", "desc-limit", "desc-skip-limit", "two-keys-control", "asc-control"])
@pytest.mark.parametrize("engine", ENGINES)
def test_tied_grouped_nodes_keep_the_match_order(engine, tail, expected):
    rows = _table(_graph(engine, TIES), GROUP + "RETURN a.id AS id " + tail, engine)[1]
    assert rows == [(i,) for i in expected]


@pytest.mark.parametrize("values, tail, expected", [
    ([1, 2, 2, 3], "ORDER BY q DESC", [4, 2, 3, 1]),
    ([1, 2, 2, 3], "ORDER BY q DESC LIMIT 2", [4, 2]),
    ([1, 2, 2, 3], "ORDER BY q", [1, 2, 3, 4]),
    ([None, None, 2, 2], "ORDER BY q DESC", [1, 2, 3, 4]),
    ([1, 1, None, None], "ORDER BY q", [1, 2, 3, 4]),
], ids=["desc", "desc-limit", "asc-control", "nulls-desc", "nulls-asc-control"])
@pytest.mark.parametrize("engine", POLARS_ENGINES)
def test_ties_in_a_column_marked_as_sorted_keep_the_match_order(engine, values, tail, expected):
    graph = _graph(engine, {"id": [1, 2, 3, 4], "q": pl.Series(values, dtype=pl.Int64).set_sorted()})
    rows = _table(graph, "MATCH (a) RETURN a.id AS id, a.q AS q " + tail, engine)[1]
    assert [row[0] for row in rows] == expected


@pytest.mark.skipif(pl is None, reason="polars not installed")
@pytest.mark.parametrize("tail, frame, expected", [
    ("RETURN a.id, a.k", "polars", [(1, "x"), (2, "x"), (3, "y")]),
    ("RETURN a.k AS k, properties(a) AS p", "pandas",
     [("x", "{k: 'x', v: 1}"), ("x", "{k: 'x', v: 2}"), ("y", "{k: 'y', v: 3}")]),
], ids=["answered", "refused-control"])
def test_auto_keeps_polars_frames_where_polars_answers(tail, frame, expected):
    table = _graph("polars").gfql(GROUP + tail, engine="auto")._nodes
    assert isinstance(table, pl.DataFrame if frame == "polars" else pd.DataFrame)
    assert (table.rows() if frame == "polars" else list(table.itertuples(index=False, name=None))) == expected
