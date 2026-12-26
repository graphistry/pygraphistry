"""Cross-alias filtering must preserve operands, physical edges and empty schemas."""
from graphistry.tests.gpu_lanes import CUDF_LANE

import os

import pandas as pd
import pytest

import graphistry
from graphistry.Engine import series_to_pylist
from graphistry.compute import e_forward, e_undirected, n
from graphistry.compute.gfql.same_path_types import col, compare


@pytest.fixture(params=["pandas", "cudf", "polars"])
def frame_engine(request):
    if request.param == "cudf" and not CUDF_LANE:
        pytest.skip("cuDF coverage requires TEST_CUDF=1")
    if request.param != "pandas":
        pytest.importorskip(request.param)
    return request.param


def _graph(frame_engine, nodes, edges, *, bind_edge=True):
    nodes_df = pd.DataFrame(nodes)
    edges_df = pd.DataFrame(edges)
    if frame_engine == "cudf":
        import cudf

        nodes_df, edges_df = cudf.from_pandas(nodes_df), cudf.from_pandas(edges_df)
    elif frame_engine == "polars":
        import polars as pl

        nodes_df, edges_df = pl.from_pandas(nodes_df), pl.from_pandas(edges_df)
    g = graphistry.nodes(nodes_df, "id").edges(edges_df, "s", "d")
    return g.bind(edge="eid") if bind_edge else g


def _engine(frame_engine):
    # Native Polars same-path WHERE explicitly declines; its default route is supported.
    return "auto" if frame_engine == "polars" else frame_engine


@pytest.mark.parametrize(
    "predicate,expected",
    [
        ("a.t < b.t", ["rise"]),
        ("b.t > a.t", ["rise"]),
        ("a.t <= b.t", ["equal", "rise"]),
        ("b.t >= a.t", ["equal", "rise"]),
        ("a.t > b.t", ["fall"]),
        ("b.t < a.t", ["fall"]),
        ("a.t >= b.t", ["equal", "fall"]),
        ("b.t <= a.t", ["equal", "fall"]),
        ("a.t = b.t", ["equal"]),
        ("b.t = a.t", ["equal"]),
    ],
)
def test_cross_alias_operand_order(frame_engine, predicate, expected):
    g = _graph(
        frame_engine,
        {"id": ["u", "v", "x", "y", "p", "q", "missing"], "t": [1, 2, 5, 3, 4, 4, None]},
        {"s": ["u", "x", "p", "missing", "v"], "d": ["v", "y", "q", "v", "missing"],
         "eid": ["rise", "fall", "equal", "null_left", "null_right"]},
    )
    out = g.gfql(
        f"MATCH (a)-[r]->(b) WHERE {predicate} RETURN r.eid AS eid ORDER BY eid",
        engine=_engine(frame_engine),
    )
    assert series_to_pylist(out._nodes["eid"]) == expected


@pytest.mark.parametrize("bind_edge", [True, False])
@pytest.mark.parametrize("pattern", ["(a)-[r]->(b)", "(b)<-[r]-(a)", "(a)-[r]-(b)"])
def test_cross_alias_preserves_parallel_edges(frame_engine, bind_edge, pattern):
    g = _graph(
        frame_engine,
        {"id": ["w", "x", "y", "z"], "t": [1, 2, 3, 4]},
        {"s": ["w", "w", "y"], "d": ["x", "x", "z"], "eid": ["e1", "e2", "e3"]},
        bind_edge=bind_edge,
    )
    out = g.gfql(
        f"MATCH {pattern} WHERE a.t < b.t RETURN r.eid AS eid ORDER BY eid",
        engine=_engine(frame_engine),
    )
    assert series_to_pylist(out._nodes["eid"]) == ["e1", "e2", "e3"]
    if pattern == "(a)-[r]->(b)":
        rows = g.gfql(
            f"MATCH {pattern} WHERE a.t < b.t RETURN a.id AS id ORDER BY id",
            engine=_engine(frame_engine),
        )
        assert series_to_pylist(rows._nodes["id"]) == ["w", "w", "y"]


@pytest.mark.parametrize("bind_edge", [True, False])
@pytest.mark.parametrize("semijoin", ["0", "1"])
@pytest.mark.parametrize(
    "query,expected",
    [
        ("MATCH ()-[r1]->(m)-[r2]->() WHERE r1.t = r2.t RETURN r1.eid AS eid", ["ab1"]),
        ("MATCH ()-[r1]->(m)-[r2]->() WHERE r1.t <> r2.t RETURN r1.eid AS eid", ["ab2"]),
        ("MATCH ()-[r1]->(m)-[r2]->() WHERE r1.t = r2.t RETURN r2.eid AS eid", ["bc"]),
        ("MATCH ()-[r1]->(m)-[r2]->() WHERE r1.t = r2.t RETURN count(DISTINCT r1.t) AS eid", [1]),
        ("MATCH (a)-[r]->(b) WHERE r.t = a.t RETURN r.eid AS eid", ["ab1"]),
    ],
)
def test_relationship_where_filters_parallel_edges(frame_engine, monkeypatch, bind_edge, semijoin, query, expected):
    monkeypatch.setenv("GRAPHISTRY_EDGE_WHERE_SEMIJOIN", semijoin)
    g = _graph(
        frame_engine,
        {"id": ["a", "b", "c"], "t": [1, 2, 1]},
        {"s": ["a", "b", "a"], "d": ["b", "c", "b"], "t": [1, 1, 2], "eid": ["ab1", "bc", "ab2"]},
        bind_edge=bind_edge,
    )
    out = g.gfql(f"{query} ORDER BY eid", engine=_engine(frame_engine))
    assert series_to_pylist(out._nodes["eid"]) == expected


_CHAIN = {"s": ["a", "b", "c"], "d": ["b", "c", "d"], "v": [7, 7, 7], "eid": ["ab", "bc", "cd"]}
_CYCLE = {"s": ["a", "b"], "d": ["b", "a"], "v": [7, 7], "eid": ["ab", "ba"]}


@pytest.mark.parametrize("bind_edge", [True, False])
@pytest.mark.parametrize("semijoin", ["0", "1"])
@pytest.mark.parametrize(
    "edges,alias,expected",
    [
        (_CHAIN, "r1", ["ab", "bc"]),
        (_CHAIN, "r2", ["bc", "cd"]),
        (_CYCLE, "r1", ["ab", "ba"]),
        (_CYCLE, "r2", ["ab", "ba"]),
    ],
)
def test_relationship_where_edge_in_two_roles_keeps_alias_rows(
    frame_engine, monkeypatch, bind_edge, semijoin, edges, alias, expected
):
    # bc is r2 of (ab, bc) and r1 of (bc, cd), and each 2-cycle edge is r1 of one match and r2 of the other:
    # every alias lists an edge once per match it has that role in
    monkeypatch.setenv("GRAPHISTRY_EDGE_WHERE_SEMIJOIN", semijoin)
    g = _graph(frame_engine, {"id": sorted(set(edges["s"]) | set(edges["d"]))}, edges, bind_edge=bind_edge)
    query = f"MATCH ()-[r1]->()-[r2]->() WHERE r1.v = r2.v RETURN {alias}.eid AS eid ORDER BY eid"
    out = g.gfql(query, engine=_engine(frame_engine))
    assert series_to_pylist(out._nodes["eid"]) == expected


@pytest.mark.parametrize("bind_edge", [True, False])
@pytest.mark.parametrize("prop_value", [True, "yes", False])
@pytest.mark.parametrize("prop_alias", ["r1", "r2"])
@pytest.mark.parametrize("alias,expected", [("r1", ["ab", "bc"]), ("r2", ["bc", "cd"])])
def test_relationship_where_edge_property_named_like_alias(
    frame_engine, bind_edge, prop_value, prop_alias, alias, expected
):
    # a user edge property named r1 or r2 must not decide which step rows belong to that alias
    g = _graph(
        frame_engine,
        {"id": ["a", "b", "c", "d"]},
        {
            "s": ["a", "b", "c"],
            "d": ["b", "c", "d"],
            "v": [7, 7, 7],
            "eid": ["ab", "bc", "cd"],
            prop_alias: [prop_value] * 3,
        },
        bind_edge=bind_edge,
    )
    query = f"MATCH ()-[r1]->()-[r2]->() WHERE r1.v = r2.v RETURN {alias}.eid AS eid ORDER BY eid"
    out = g.gfql(query, engine=_engine(frame_engine))
    assert series_to_pylist(out._nodes["eid"]) == expected


@pytest.mark.parametrize("bind_edge", [True, False])
@pytest.mark.parametrize("where", ["r1.v = r2.v", "r1.w < r2.w", "p.id <> q.id"])
@pytest.mark.parametrize(
    "projection,expected",
    [
        ("p.id AS k, q.id AS j", [("a", "c"), ("b", "d")]),
        ("m.id AS k, r1.w AS j", [("b", 1), ("c", 2)]),
        ("p.id AS k, r2.w AS j", [("a", 2), ("b", 3)]),
    ],
)
def test_relationship_where_edge_in_two_roles_keeps_binding_rows(frame_engine, bind_edge, where, projection, expected):
    # b->c is r2 of one match and r1 of the other: each match is still one row (#2678)
    g = _graph(
        frame_engine,
        {"id": ["a", "b", "c", "d"]},
        {"s": ["a", "b", "c"], "d": ["b", "c", "d"], "v": [7, 7, 7], "w": [1, 2, 3], "eid": ["ab", "bc", "cd"]},
        bind_edge=bind_edge,
    )
    query = f"MATCH (p)-[r1]->(m)-[r2]->(q) WHERE {where} RETURN {projection} ORDER BY k"
    out = g.gfql(query, engine=_engine(frame_engine))
    assert list(zip(series_to_pylist(out._nodes["k"]), series_to_pylist(out._nodes["j"]))) == expected


_TWO_ROLE_EDGES = [
    ("a", "b", 7, 1, "ab"),
    ("a", "b", 9, 5, "ab_other"),
    ("b", "b", 7, 4, "bb"),
    ("b", "c", 7, 2, "bc"),
    ("c", "d", 7, 3, "cd"),
    ("a", "c", 7, 0, "ac"),
    ("d", "a", 8, 6, "da"),
]
_TWO_ROLE_WHERE = {
    "r1.v = r2.v": lambda r1, r2: r1[2] == r2[2],
    "r1.w < r2.w": lambda r1, r2: r1[3] < r2[3],
    "p.id <> q.id": lambda r1, r2: r1[0] != r2[1],
    "r1.v = r2.v AND p.id <> q.id": lambda r1, r2: r1[2] == r2[2] and r1[0] != r2[1],
}
_TWO_ROLE_PROJECTIONS = {
    "p.id AS k, q.id AS j": lambda r1, r2: (r1[0], r2[1]),
    "m.id AS k, r1.w AS j": lambda r1, r2: (r1[1], r1[3]),
    "p.id AS k, r2.w AS j": lambda r1, r2: (r1[0], r2[3]),
    "r1.eid AS k, q.id AS j": lambda r1, r2: (r1[4], r2[1]),
}


def _two_role_matches(where):
    keep = _TWO_ROLE_WHERE[where]
    return [
        (r1, r2)
        for i, r1 in enumerate(_TWO_ROLE_EDGES)
        for j, r2 in enumerate(_TWO_ROLE_EDGES)
        if i != j and r1[1] == r2[0] and keep(r1, r2)
    ]


def _two_role_graph(frame_engine, bind_edge):
    s, d, v, w, eid = (list(column) for column in zip(*_TWO_ROLE_EDGES))
    return _graph(frame_engine, {"id": ["a", "b", "c", "d"]}, {"s": s, "d": d, "v": v, "w": w, "eid": eid}, bind_edge=bind_edge)


@pytest.mark.parametrize("bind_edge", [True, False])
@pytest.mark.parametrize("where", sorted(_TWO_ROLE_WHERE))
@pytest.mark.parametrize("projection", sorted(_TWO_ROLE_PROJECTIONS))
def test_relationship_where_binding_rows_match_enumerated_paths(frame_engine, bind_edge, where, projection):
    # parallel edges, a self loop, and an edge that joins matched nodes but is in no match: one row per path
    expected = sorted(_TWO_ROLE_PROJECTIONS[projection](r1, r2) for r1, r2 in _two_role_matches(where))
    g = _two_role_graph(frame_engine, bind_edge)
    out = g.gfql(f"MATCH (p)-[r1]->(m)-[r2]->(q) WHERE {where} RETURN {projection}", engine=_engine(frame_engine))
    assert sorted(zip(series_to_pylist(out._nodes["k"]), series_to_pylist(out._nodes["j"]))) == expected


@pytest.mark.parametrize("bind_edge", [True, False])
@pytest.mark.parametrize("where", sorted(_TWO_ROLE_WHERE))
def test_relationship_where_count_matches_enumerated_paths(frame_engine, bind_edge, where):
    g = _two_role_graph(frame_engine, bind_edge)
    out = g.gfql(f"MATCH (p)-[r1]->(m)-[r2]->(q) WHERE {where} RETURN count(*) AS n", engine=_engine(frame_engine))
    assert series_to_pylist(out._nodes["n"]) == [len(_two_role_matches(where))]


@pytest.mark.parametrize("bind_edge", [True, False])
def test_relationship_where_no_match_returns_no_binding_rows(frame_engine, bind_edge):
    g = _two_role_graph(frame_engine, bind_edge)
    out = g.gfql(
        "MATCH (p)-[r1]->(m)-[r2]->(q) WHERE r1.v = r2.v AND r1.w > 100 RETURN p.id AS k",
        engine=_engine(frame_engine),
    )
    assert len(out._nodes) == 0


@pytest.mark.parametrize(
    "bind_edge,expected",
    [
        (True, ["ab", "bc", "bc_twin"]),
        (False, ["ab", "ab_other", "bc", "bc_twin"]),
    ],
)
def test_split_match_rows_base_keeps_only_matched_edges(frame_engine, bind_edge, expected):
    # da joins matched nodes but is in no match; without an edge id a parallel matched edge cannot be told apart.
    from graphistry.compute.gfql_unified import _split_match_rows_base

    if frame_engine == "polars":
        pytest.skip("the split path hands this helper pandas or cuDF frames")
    edges = {
        "s": ["a", "a", "b", "b", "c"],
        "d": ["b", "b", "c", "c", "a"],
        "eid": ["ab", "ab_other", "bc", "bc_twin", "ca"],
    }
    g = _graph(frame_engine, {"id": ["a", "b", "c", "z"]}, edges, bind_edge=bind_edge)
    matched_rows = [0, 2, 3, 2] if bind_edge else [0, 2, 2]
    matched = _graph(
        frame_engine,
        {"id": ["a", "b", "c"]},
        {key: [values[row] for row in matched_rows] for key, values in edges.items()},
        bind_edge=bind_edge,
    )

    base = _split_match_rows_base(g, matched)

    assert sorted(series_to_pylist(base._edges["eid"])) == expected
    assert sorted(series_to_pylist(base._nodes["id"])) == ["a", "b", "c"]


_ALIAS_NAMED_VALUES = {
    "str": ["y1", "y2", "y3", "y4"],
    "str_null": ["y1", None, "y3", None],
    "datetime": list(pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"])),
    "bool": [True, False, True, False],
    "int": [1, 2, 3, 4],
    "float": [1.5, 2.5, 3.5, 4.5],
}


def _alias_named_graph(frame_engine, columns, *, bind_edge=True):
    edges = {"s": list("abcd"), "d": list("bcde"), "v": [7, 7, 7, 7], "eid": ["ab", "bc", "cd", "de"]}
    edges.update(columns)
    return _graph(frame_engine, {"id": list("abcde")}, edges, bind_edge=bind_edge)


@pytest.mark.parametrize("value_kind", sorted(_ALIAS_NAMED_VALUES))
@pytest.mark.parametrize("prop_aliases", [("r1",), ("r2",), ("r1", "r2"), ("r1", "r2", "r3")])
@pytest.mark.parametrize(
    "query,expected",
    [
        ("MATCH ()-[r1]->()-[r2]->() WHERE r1.v = r2.v RETURN r1.eid AS eid", ["ab", "bc", "cd"]),
        ("MATCH ()-[r1]->()-[r2]->() WHERE r1.v = r2.v RETURN r2.eid AS eid", ["bc", "cd", "de"]),
        ("MATCH ()-[r1]->()-[r2]->()-[r3]->() WHERE r1.v = r3.v RETURN r2.eid AS eid", ["bc", "cd"]),
        ("MATCH ()-[r1]->()-[r2]->()-[r3]->() WHERE r1.v = r3.v RETURN r3.eid AS eid", ["cd", "de"]),
        ("MATCH ()-[r1]-()-[r2]-() WHERE r1.v = r2.v RETURN DISTINCT r2.eid AS eid", ["ab", "bc", "cd", "de"]),
        ("MATCH (a)-[r1]->()-[]->(c) WHERE a.id <> c.id RETURN r1.eid AS eid", ["ab", "bc", "cd"]),
    ],
)
def test_relationship_where_alias_named_edge_column_of_any_type(frame_engine, value_kind, prop_aliases, query, expected):
    # the step frames must concatenate whatever type the alias-named user columns hold
    values = _ALIAS_NAMED_VALUES[value_kind]
    g = _alias_named_graph(frame_engine, {alias: values for alias in prop_aliases})
    out = g.gfql(f"{query} ORDER BY eid", engine=_engine(frame_engine))
    assert series_to_pylist(out._nodes["eid"]) == expected


@pytest.mark.parametrize("bind_edge", [True, False])
@pytest.mark.parametrize(
    "columns,query,expected",
    [
        ({"r1": ["y1", "y2", "y3", "y4"], "r2": [1, 2, 3, 4]}, "WHERE r1.v = r2.v RETURN r2.eid AS x", ["bc", "cd", "de"]),
        ({"r3": ["y1", "y2", "y3", "y4"]}, "WHERE r1.v = r2.v RETURN r1.r3 AS x", ["y1", "y2", "y3"]),
        ({"r3": ["y1", "y2", "y3", "y4"]}, "WHERE r1.v = r2.v RETURN r2.r3 AS x", ["y2", "y3", "y4"]),
        ({"r1": ["k", "k", "z", "k"]}, "WHERE r1.v = r2.v AND r1.r1 = 'k' RETURN r1.eid AS x", ["ab", "bc"]),
        ({"r1": ["k", "k", "z", "k"]}, "WHERE r1.v = r2.v AND r2.r1 = 'k' RETURN r1.eid AS x", ["ab", "cd"]),
        ({"a": ["y1", "y2", "y3", "y4"]}, "WHERE r1.v = r2.v RETURN r1.eid AS x", ["ab", "bc", "cd"]),
    ],
)
def test_relationship_where_keeps_other_edge_columns_beside_alias_named_ones(frame_engine, bind_edge, columns, query, expected):
    # only another step's alias tag leaves a step frame: other properties still filter and project
    g = _alias_named_graph(frame_engine, columns, bind_edge=bind_edge)
    out = g.gfql(f"MATCH (a)-[r1]->()-[r2]->() {query} ORDER BY x", engine=_engine(frame_engine))
    assert series_to_pylist(out._nodes["x"]) == expected


@pytest.mark.parametrize("prop_alias", [None, "r1", "r2"])
@pytest.mark.parametrize("value_kind", ["str", "int"])
def test_chain_where_alias_columns_tag_steps_beside_alias_named_edge_column(frame_engine, prop_alias, value_kind):
    # an alias column holds that step's tag only, never the user values of a same-named column
    columns = {prop_alias: _ALIAS_NAMED_VALUES[value_kind]} if prop_alias else {}
    g = _alias_named_graph(frame_engine, columns)
    out = g.gfql(
        [n(), e_forward(name="r1"), n(), e_forward(name="r2"), n()],
        where=[compare(col("r1", "v"), "==", col("r2", "v"))],
        engine=_engine(frame_engine),
    )
    eids = series_to_pylist(out._edges["eid"])
    for alias, step_eids in (("r1", ["ab", "bc", "cd"]), ("r2", ["bc", "cd", "de"])):
        tags = series_to_pylist(out._edges[alias])
        assert sorted(eid for eid, tag in zip(eids, tags) if tag is True) == step_eids
        assert all(tag is True or pd.isna(tag) for tag in tags)


# ab -> bc -> cd -> de: the matched pairs hold (yes, yes), (yes, no) and (no, yes), so = and <> both keep a match
_PROPERTY_VALUES = {
    "str": ["yes", "yes", "no", "yes"],
    "int": [1, 1, 2, 1],
    "bool": [True, True, False, True],
}
_PROPERTY_LITERALS = {"str": ("'yes'", "'no'"), "int": ("1", "2"), "bool": ("true", "false")}
_EIDS = ["ab", "bc", "cd", "de"]


def _edge_property_graph(frame_engine, prop, value_kind, *, bind_edge=True):
    return _alias_named_graph(frame_engine, {prop: _PROPERTY_VALUES[value_kind]}, bind_edge=bind_edge)


@pytest.mark.parametrize("bind_edge", [True, False])
@pytest.mark.parametrize("value_kind", sorted(_PROPERTY_VALUES))
@pytest.mark.parametrize("prop", ["r1", "r2", "flag"])
@pytest.mark.parametrize(
    "query,expected",
    [
        ("MATCH ()-[r1]->()-[r2]->() WHERE r1.{p} = r2.{p} RETURN r1.eid AS eid", ["ab"]),
        ("MATCH (a)-[r1]->()-[r2]->(c) WHERE r2.{p} <> r1.{p} RETURN r1.eid AS eid, c.id AS c", ["bc", "cd"]),
    ],
)
def test_relationship_where_compares_edge_property_named_like_alias(
    frame_engine, bind_edge, value_kind, prop, query, expected
):
    # the answer must not depend on what the property is called (#2695)
    g = _edge_property_graph(frame_engine, prop, value_kind, bind_edge=bind_edge)
    out = g.gfql(query.format(p=prop) + " ORDER BY eid", engine=_engine(frame_engine))
    assert series_to_pylist(out._nodes["eid"]) == expected


@pytest.mark.parametrize("bind_edge,value_kind", [(True, "str"), (False, "str"), (True, "int"), (False, "bool")])
@pytest.mark.parametrize("prop", ["r1", "r2", "flag"])
@pytest.mark.parametrize(
    "query,first",
    [
        ("MATCH ()-[r1]->()-[r2]->() RETURN r1.{p} AS x, r1.eid AS eid", 0),
        ("MATCH ()-[r1]->()-[r2]->() RETURN r2.{p} AS x, r2.eid AS eid", 1),
        ("MATCH ()-[r1]->()-[r2]->() WHERE r1.v = r2.v RETURN r1.{p} AS x, r1.eid AS eid", 0),
        ("MATCH ()-[r1]->()-[r2]->() WHERE r1.v = r2.v RETURN r2.{p} AS x, r2.eid AS eid", 1),
        ("MATCH ()-[r1]->()-[r2]->() WITH r2.{p} AS x, r2.eid AS eid RETURN x, eid", 1),
        ("MATCH ()-[r1]->()-[r2]->() RETURN r2.{p} AS x, r2.eid AS eid UNION MATCH ()-[r2]->()-[r1]->() RETURN r1.{p} AS x, r1.eid AS eid", 1),
        ("GRAPH g1 = GRAPH {{ MATCH ()-[e]->() }} USE g1 MATCH ()-[r1]->()-[r2]->() RETURN r2.{p} AS x, r2.eid AS eid", 1),
    ],
)
def test_return_edge_property_named_like_alias(frame_engine, bind_edge, value_kind, prop, query, first):
    g = _edge_property_graph(frame_engine, prop, value_kind, bind_edge=bind_edge)
    out = g.gfql(query.format(p=prop), engine=_engine(frame_engine))
    rows = sorted(zip(series_to_pylist(out._nodes["eid"]), series_to_pylist(out._nodes["x"])))
    expected = list(zip(_EIDS, _PROPERTY_VALUES[value_kind]))[first:first + 3]
    assert rows == expected
    assert [type(x) for _, x in rows] == [type(x) for _, x in expected]  # an alias tag is True, and True == 1
    assert not any("shadow_restore" in column for column in out._edges.columns)  # the kept values stay internal


@pytest.mark.parametrize("value_kind", sorted(_PROPERTY_VALUES))
@pytest.mark.parametrize("prop", ["r1", "r2", "flag"])
@pytest.mark.parametrize(
    "query,expected",
    [
        ("MATCH ()-[r1]->()-[r2]->() WITH r2 WHERE r2.{p} = {yes} RETURN r2.eid AS eid", ["bc", "de"]),
        ("MATCH (a)-[r1]->()-[r2]->() WHERE r1.{p} = {no} OR a.id = 'a' RETURN r1.eid AS eid", ["ab", "cd"]),
        ("MATCH (a)-[r1]->()-[r2]->() WHERE (r2.{p} = {no} OR r2.eid = 'bc') AND r1.v = r2.v RETURN r2.eid AS eid", ["bc", "cd"]),
        ("MATCH (a)-[r1]->()-[r2]->() WHERE r1.{p} = a.{p} RETURN r1.eid AS eid", ["ab", "cd"]),
        ("MATCH ()-[r1]->()-[*1..2]->(c) WHERE r1.{p} = {no} RETURN r1.eid AS eid, c.id AS c", ["cd"]),
    ],
)
def test_filter_on_edge_property_named_like_alias(frame_engine, value_kind, prop, query, expected):
    values = _PROPERTY_VALUES[value_kind]
    edges = {"s": list("abcd"), "d": list("bcde"), "v": [7] * 4, "eid": _EIDS, prop: values}
    nodes = {"id": list("abcde"), prop: [values[0], values[2], values[2], values[0], values[0]]}
    yes, no = _PROPERTY_LITERALS[value_kind]
    out = _graph(frame_engine, nodes, edges).gfql(
        query.format(p=prop, yes=yes, no=no) + " ORDER BY eid", engine=_engine(frame_engine)
    )
    assert series_to_pylist(out._nodes["eid"]) == expected


@pytest.mark.parametrize("value_kind", sorted(_PROPERTY_VALUES))
@pytest.mark.parametrize("prop", ["r1", "flag"])
def test_optional_match_expression_on_edge_property_named_like_alias(frame_engine, value_kind, prop):
    g = _edge_property_graph(frame_engine, prop, value_kind)
    out = g.gfql(
        f"MATCH (a) OPTIONAL MATCH (a)-[r1]->() RETURN a.id AS id, r1.{prop} = {_PROPERTY_LITERALS[value_kind][0]} AS hit ORDER BY id",
        engine=_engine(frame_engine),
    )
    hits = [None if pd.isna(hit) else bool(hit) for hit in series_to_pylist(out._nodes["hit"])]
    assert hits == [True, True, False, True, None]


@pytest.mark.parametrize("value_kind", sorted(_PROPERTY_VALUES))
@pytest.mark.parametrize("prop", ["r1", "flag"])
def test_graph_filter_on_edge_property_named_like_alias(frame_engine, value_kind, prop):
    if frame_engine == "polars":
        pytest.skip("GRAPH residual predicates are declined on Polars")
    g = _edge_property_graph(frame_engine, prop, value_kind)
    out = g.gfql(
        f"GRAPH {{ MATCH ()-[r1]->() WHERE r1.{prop} = {_PROPERTY_LITERALS[value_kind][1]} OR r1.eid = 'ab' }}",
        engine=_engine(frame_engine),
    )
    assert sorted(series_to_pylist(out._edges["eid"])) == ["ab", "cd"]


@pytest.mark.parametrize("bind_edge", [True, False])
@pytest.mark.parametrize("prop", ["r1", "r2", "flag"])
@pytest.mark.parametrize("op,step_eids", [("==", {"r1": ["ab"], "r2": ["bc"]}), ("!=", {"r1": ["bc", "cd"], "r2": ["cd", "de"]})])
def test_chain_where_compares_edge_property_named_like_alias(frame_engine, bind_edge, prop, op, step_eids):
    g = _edge_property_graph(frame_engine, prop, "str", bind_edge=bind_edge)
    out = g.gfql(
        [n(), e_forward(name="r1"), n(), e_forward(name="r2"), n()],
        where=[compare(col("r1", prop), op, col("r2", prop))],
        engine=_engine(frame_engine),
    )
    # the alias columns still hold the step tags, and nothing internal is left on the result
    assert set(out._edges.columns) == {"s", "d", "v", "eid", "r1", "r2", prop}
    eids = series_to_pylist(out._edges["eid"])
    for alias, expected in step_eids.items():
        tags = series_to_pylist(out._edges[alias])
        assert sorted(eid for eid, tag in zip(eids, tags) if tag is True) == expected


@pytest.mark.parametrize("value_kind", sorted(_PROPERTY_VALUES))
@pytest.mark.parametrize("prop", ["k", "b", "flag"])
@pytest.mark.parametrize(
    "query,expected",
    [
        ("MATCH (k)-[]->(b) WHERE k.{p} = b.{p} RETURN b.id AS id", ["b"]),
        ("MATCH (k)-[]->(b) WHERE k.{p} <> b.{p} RETURN b.id AS id, k.id AS other", ["c", "d"]),
        ("MATCH (k)-[e]->(b) WHERE k.{p} = {no} OR e.eid = 'ab' RETURN b.id AS id", ["b", "d"]),
    ],
)
def test_where_on_node_property_named_like_alias(frame_engine, value_kind, prop, query, expected):
    # node steps are tagged the same way, and cross-alias WHERE reads both kinds
    nodes = {"id": list("abcd"), prop: _PROPERTY_VALUES[value_kind]}
    g = _graph(frame_engine, nodes, {"s": list("abc"), "d": list("bcd"), "eid": ["ab", "bc", "cd"]})
    yes, no = _PROPERTY_LITERALS[value_kind]
    out = g.gfql(query.format(p=prop, yes=yes, no=no) + " ORDER BY id", engine=_engine(frame_engine))
    assert series_to_pylist(out._nodes["id"]) == expected


@pytest.mark.parametrize("projection", ["r.eid AS eid", "r.s AS s", "r"])
def test_empty_cross_alias_keeps_relationship_schema(frame_engine, projection):
    g = _graph(
        frame_engine,
        {"id": ["u", "v"], "t": [1, 2]},
        {"s": ["u"], "d": ["v"], "eid": ["k"]},
        bind_edge=False,
    )
    out = g.gfql(
        f"MATCH (a)-[r]->(b) WHERE a.t > b.t RETURN {projection}",
        engine=_engine(frame_engine),
    )
    assert len(out._nodes) == 0


@pytest.mark.parametrize("semijoin", ["0", "1"])
@pytest.mark.parametrize(
    "predicate,expected",
    [
        ("x.a = y.b", [31]),
        ("y.b = x.a", [31]),
        ("x.a <> y.b", [32]),
        ("y.b <> x.a", [32]),
        ("x.a < y.b", [32]),
        ("y.b > x.a", [32]),
        ("x.b < y.a", [31]),
        ("y.a > x.b", [31]),
        ("x.b >= y.a", [32]),
        ("y.a <= x.b", [32]),
    ],
)
def test_edge_semijoin_keeps_each_property_with_its_step(
    frame_engine, monkeypatch, semijoin, predicate, expected
):
    """#2656: with the later relationship written first, each property must
    still be read from its own relationship, not swapped with the other.
    The edge id is left unbound: a bound one is #2648."""
    monkeypatch.setenv("GRAPHISTRY_EDGE_WHERE_SEMIJOIN_AUTO", "0")
    monkeypatch.setenv("GRAPHISTRY_EDGE_WHERE_SEMIJOIN", semijoin)
    g = _graph(
        frame_engine,
        {"id": [1, 2, 3]},
        {"s": [1, 1, 2], "d": [2, 2, 3], "eid": [31, 32, 42], "a": [5, 4, 9], "b": [0, 9, 5]},
        bind_edge=False,
    )
    out = g.gfql(
        f"MATCH ()-[x]->()-[y]->() WHERE {predicate} RETURN x.eid AS k ORDER BY k",
        engine=_engine(frame_engine),
    )
    assert series_to_pylist(out._nodes["k"]) == expected


def test_native_chain_reversed_operand_order(frame_engine):
    g = _graph(
        frame_engine,
        {"id": ["u", "v"], "t": [1, 2]},
        {"s": ["u", "v"], "d": ["v", "u"], "eid": ["rise", "fall"]},
    )
    out = g.gfql(
        [n(name="a"), e_forward(name="r"), n(name="b")],
        where=[compare(col("b", "t"), ">", col("a", "t"))],
        engine=_engine(frame_engine),
    )
    assert series_to_pylist(out._edges["eid"]) == ["rise"]


def test_undirected_filter_keeps_each_physical_edge_once(frame_engine):
    g = _graph(
        frame_engine,
        {"id": ["u", "v"], "t": [1, 1]},
        {"s": ["u", "u", "v", "u"], "d": ["v", "v", "u", "u"],
         "eid": ["parallel1", "parallel2", "reverse", "loop"]},
    )
    out = g.gfql(
        [n(name="a"), e_undirected(name="r"), n(name="b")],
        where=[compare(col("a", "t"), "==", col("b", "t"))],
        engine=_engine(frame_engine),
    )
    assert sorted(series_to_pylist(out._edges["eid"])) == ["loop", "parallel1", "parallel2", "reverse"]


def test_multihop_reversed_operand_order(frame_engine):
    g = _graph(
        frame_engine,
        {"id": ["u", "m", "v"], "t": [1, 2, 3]},
        {"s": ["u", "m"], "d": ["m", "v"], "eid": ["first", "second"]},
    )
    out = g.gfql(
        [n({"id": "u"}, name="a"), e_forward(min_hops=2, max_hops=2, name="r"), n(name="b")],
        where=[compare(col("b", "t"), ">", col("a", "t"))],
        engine=_engine(frame_engine),
    )
    assert sorted(series_to_pylist(out._edges["eid"])) == ["first", "second"]


def _cycle(frame_engine, **node_props):
    # Every edge of 1->2->3->1 lies on a passing path, so graph pruning alone cannot drop a failing one.
    return _graph(
        frame_engine,
        {"id": [1, 2, 3], "v": ["x", "y", "z"], "t": [1, 2, None], **node_props},
        {"s": [1, 2, 3], "d": [2, 3, 1], "w": [1, 2, 3], "eid": ["e12", "e23", "e31"]},
    )


def _rows(g, frame_engine, query):
    out = g.gfql(query, engine=_engine(frame_engine))._nodes
    columns = [series_to_pylist(out[c]) for c in out.columns]
    return [tuple(None if pd.isna(x) else x for x in row) for row in zip(*columns)]


_PROPERTY_NAMES = ["v", "my prop", "a.b", "x-y", "1x", "it's", "order"]


@pytest.mark.parametrize("name", _PROPERTY_NAMES)
def test_match_where_between_aliases_accepts_any_property_name(frame_engine, name):
    rows = _rows(
        _cycle(frame_engine, **{name: [1, 2, 3]}), frame_engine,
        f"MATCH (a)-[r]->(b) WHERE a.`{name}` < b.`{name}` RETURN a.id AS a, b.id AS b ORDER BY a",
    )
    assert rows == [(1, 2), (2, 3)]


@pytest.mark.parametrize("name", _PROPERTY_NAMES)
def test_optional_match_where_between_aliases_accepts_any_property_name(frame_engine, name):
    rows = _rows(
        _cycle(frame_engine, **{name: [1, 2, 3]}), frame_engine,
        f"MATCH (a) OPTIONAL MATCH (a)-[r]->(b)-[q]->(c) WHERE a.`{name}` < b.`{name}` "
        "RETURN a.id AS a, c.id AS c ORDER BY a",
    )
    assert rows == [(1, 3), (2, 1), (3, None)]


@pytest.mark.parametrize(
    "pattern,predicate,expected",
    [
        ("(a)-[r]->(b)-[q]->(c)", "a.id < b.id", [(1, 2, 3), (2, 3, 1), (3, None, None)]),
        ("(a)-[r]->(b)-[q]->(c)", "b.id < c.id", [(1, 2, 3), (2, None, None), (3, 1, 2)]),
        ("(a)-[r]->(b)-[q]->(c)", "a.v < b.v", [(1, 2, 3), (2, 3, 1), (3, None, None)]),
        ("(a)-[r]->(b)-[q]->(c)", "a.t <> b.t", [(1, 2, 3), (2, None, None), (3, None, None)]),
        ("(a)-[r]->(b)-[q]->(c)", "r.w < q.w", [(1, 2, 3), (2, 3, 1), (3, None, None)]),
        ("(a)-[r]->(b)-[q]->(c)", "a.id < b.id AND a.v <> c.v", [(1, 2, 3), (2, 3, 1), (3, None, None)]),
        ("(c)<-[q]-(b)<-[r]-(a)", "b.id > a.id", [(1, 2, 3), (2, 3, 1), (3, None, None)]),
        ("(a)-[r]-(b)-[q]-(c)", "a.id < b.id", [(1, 2, 3), (1, 3, 2), (2, 3, 1), (3, None, None)]),
    ],
)
def test_optional_match_where_checks_each_path(frame_engine, pattern, predicate, expected):
    rows = _rows(
        _cycle(frame_engine), frame_engine,
        f"MATCH (a) OPTIONAL MATCH {pattern} WHERE {predicate} "
        "RETURN a.id AS a, b.id AS b, c.id AS c ORDER BY a, b, c",
    )
    assert rows == expected


@pytest.mark.parametrize(
    "predicate,expected",
    [
        ("a.id < b.id", [(1, 2, 3, 1), (2, 3, 1, 2)]),
        ("r.w < q.w", [(1, 2, 3, 1), (2, 3, 1, 2)]),
        ("a.t <> b.t", [(1, 2, 3, 1)]),
    ],
)
def test_match_where_before_optional_match_removes_failing_paths(frame_engine, predicate, expected):
    rows = _rows(
        _cycle(frame_engine), frame_engine,
        f"MATCH (a)-[r]->(b)-[q]->(c) WHERE {predicate} OPTIONAL MATCH (c)-[t]->(d) "
        "RETURN a.id AS a, b.id AS b, c.id AS c, d.id AS d ORDER BY a",
    )
    assert rows == expected


def test_optional_match_where_aggregate_counts_only_passing_paths(frame_engine):
    rows = _rows(
        _cycle(frame_engine), frame_engine,
        "MATCH (a) OPTIONAL MATCH (a)-[r]->(b)-[q]->(c) WHERE a.id < b.id "
        "RETURN a.id AS a, count(*) AS n, count(c.id) AS c ORDER BY a",
    )
    assert rows == [(1, 1, 1), (2, 1, 1), (3, 1, 0)]


def test_each_optional_match_applies_its_own_where(frame_engine):
    rows = _rows(
        _cycle(frame_engine), frame_engine,
        "MATCH (a) OPTIONAL MATCH (a)-[r]->(b)-[q]->(c) WHERE a.id < b.id "
        "OPTIONAL MATCH (c)-[u]->(x)-[w]->(y) WHERE c.id < x.id "
        "RETURN a.id AS a, c.id AS c, x.id AS x, y.id AS y ORDER BY a",
    )
    assert rows == [(1, 3, None, None), (2, 1, 2, 3), (3, None, None, None)]


def test_native_polars_still_declines_where_between_aliases_in_optional_match():
    pytest.importorskip("polars")
    query = "MATCH (a) OPTIONAL MATCH (a)-[r]->(b)-[q]->(c) WHERE a.id < b.id RETURN a.id AS a, c.id AS c"
    with pytest.raises(NotImplementedError, match="cross-entity"):
        _cycle("polars").gfql(query, engine="polars")
