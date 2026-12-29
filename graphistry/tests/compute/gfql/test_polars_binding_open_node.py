"""Multi-hop binding rows when the next node has no filter: destinations are checked on the ids reached."""
import pytest

import graphistry
from graphistry.compute.ast import n
from graphistry.compute.gfql.index import index_trace

pd = pytest.importorskip("pandas")
pl = pytest.importorskip("polars")
row_pipeline = pytest.importorskip("graphistry.compute.gfql.lazy.engine.polars.row_pipeline")

ROUTE = "polars-open-node"


@pytest.fixture(autouse=True)
def small_node_tables_try_open_node(monkeypatch):
    monkeypatch.setattr(row_pipeline, "BINDING_OPEN_NODE_MIN_NODE_ROWS", 0)
BIG = 2 ** 53
# node 2 has two rows; 98 and 99 are no nodes, and 98 has a live edge onward
IDS = [0, 1, 2, 2, 3, 4, 5]
TAGS = ["s", "a", "b", "b2", "c", "d", "e"]
EDGES = [(0, 1), (0, 2), (0, 1), (1, 1), (1, 3), (2, 4), (2, 99), (0, 98), (98, 4), (3, 5), (4, 0), (None, 1), (1, None)]
TWO = "MATCH (a {seed: 1})-[]->()-[]->(d) "


def _graph(ids=IDS, edges=EDGES, id_type=pl.Int64, seed=0):
    nodes = pl.DataFrame({"id": pl.Series(ids, dtype=id_type), "tag": TAGS[: len(ids)]})
    nodes = nodes.with_columns((pl.col("id") == seed).fill_null(False).cast(pl.Int8).alias("seed"))
    frame = pl.DataFrame({"s": pl.Series([s for s, _ in edges], dtype=id_type),
                          "d": pl.Series([d for _, d in edges], dtype=id_type)})
    return graphistry.nodes(nodes, "id").edges(frame, "s", "d")


def _run(g, query):
    with index_trace() as steps:
        out = g.gfql(query, engine="polars")._nodes
    return out, [step["served"] for step in steps if step.get("seam") == "binding_open_node"]


def _same_without_route(g, query, monkeypatch):
    """Rows with the route on, after checking the previous plan gives the same bag."""
    on, _ = _run(g, query)
    with monkeypatch.context() as patch:
        patch.setattr(row_pipeline, "_defers_destination_check", lambda *args: None)
        off, served = _run(g, query)
    assert not any(served)
    assert on.schema == off.schema
    assert sorted(on.rows(), key=repr) == sorted(off.rows(), key=repr)
    return sorted(on.rows(), key=repr)


CASES = {
    "distinct": (TWO + "RETURN DISTINCT d.id AS k", [(1,), (3,), (4,)]),
    "bag": (TWO + "RETURN d.id AS k", [(1,), (1,), (3,), (3,), (4,)]),
    "three_hop_bag": ("MATCH (a {seed: 1})-[]->()-[]->()-[]->(d) RETURN d.id AS k", [(0,), (3,), (3,), (5,), (5,)]),
    "duplicate_end_id": ("MATCH (a {seed: 1})<-[]-()<-[]-(d) RETURN d.id AS k", [(2,), (2,)]),
    "duplicate_middle_id": ("MATCH (a {seed: 1})-[]->(m)-[]->(d) RETURN m.tag AS m, d.tag AS d",
                            [("a", "a"), ("a", "a"), ("a", "c"), ("a", "c"), ("b", "d"), ("b2", "d")]),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_rows_match_the_previous_plan(case, monkeypatch):
    query, expected = CASES[case]
    assert _same_without_route(_graph(), query, monkeypatch) == sorted(expected, key=repr)


@pytest.mark.route_engaged(ROUTE)
@pytest.mark.parametrize("case", sorted(set(CASES) - {"distinct"}))
def test_every_open_hop_is_served(case):
    query, _ = CASES[case]
    _, served = _run(_graph(), query)
    assert served and all(served)
    assert len(served) == (3 if case == "three_hop_bag" else 2)


@pytest.mark.route_engaged("cypher-fast")
def test_the_distinct_two_hop_is_served_by_the_seeded_route():
    query, expected = CASES["distinct"]
    with index_trace() as steps:
        out = _graph().gfql(query, engine="polars")._nodes
    assert sorted(out.rows(), key=repr) == sorted(expected, key=repr)
    assert any(step.get("seam") == "seeded_lazy_two_hop" and step.get("served") for step in steps)
    assert not any(step.get("seam") == "binding_open_node" for step in steps)


@pytest.mark.route_engaged(ROUTE)
def test_a_filtered_next_node_keeps_the_previous_plan_for_that_hop(monkeypatch):
    query = "MATCH (a {seed: 1})-[]->()-[]->(d {tag: 'c'}) RETURN d.id AS k"
    _, served = _run(_graph(), query)
    assert served == [True, False]
    assert _same_without_route(_graph(), query, monkeypatch) == [(3,), (3,)]


def test_undirected_rows_match_the_previous_plan(monkeypatch):
    query = "MATCH (a {seed: 1})-[]-()-[]-(d) RETURN d.id AS k"
    assert _same_without_route(_graph(), query, monkeypatch)


def test_order_skip_limit(monkeypatch):
    query = TWO + "RETURN d.id AS k ORDER BY k DESC SKIP 1 LIMIT 3"
    assert _same_without_route(_graph(), query, monkeypatch) == [(1,), (3,), (3,)]


def test_ids_above_the_float_integer_range(monkeypatch):
    g = _graph([0, BIG, BIG + 1], [(0, BIG + 1), (BIG + 1, BIG), (BIG + 1, BIG + 2)])
    assert _same_without_route(g, TWO + "RETURN d.id AS k", monkeypatch) == [(BIG,)]


def test_float_ids_with_nan_match_the_previous_plan(monkeypatch):
    nan = float("nan")
    g = _graph([0.0, 1.0, 2.0, nan], [(0.0, 1.0), (1.0, 2.0), (1.0, nan), (nan, 2.0), (0.0, nan)], id_type=pl.Float64)
    rows = _same_without_route(g, TWO + "RETURN d.id AS k", monkeypatch)
    assert (2.0,) in rows


def test_clean_graph_matches_pandas():
    ids, edges = [0, 1, 2, 3, 4], [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (2, 99)]
    nodes = pd.DataFrame({"id": ids, "seed": [1, 0, 0, 0, 0]})
    g_pd = graphistry.nodes(nodes, "id").edges(pd.DataFrame(edges, columns=["s", "d"]), "s", "d")
    g_pl = graphistry.nodes(pl.from_pandas(nodes), "id").edges(pl.from_pandas(g_pd._edges), "s", "d")
    query = TWO + "RETURN d.id AS k"
    want = g_pd.gfql(query, engine="pandas", index_policy="off")._nodes["k"].tolist()
    got = g_pl.gfql(query, engine="polars")._nodes["k"].to_list()
    assert sorted(got) == sorted(want) == [3, 3]


@pytest.mark.route_engaged(ROUTE)
def test_the_gate_declines_each_constraint():
    from graphistry.compute.gfql.lazy import ExecutionTarget, target_mode

    gate = row_pipeline._defers_destination_check
    assert gate(n(), None, None, {})
    assert gate(n(name="d"), None, {"other": []}, {"a": None})
    assert not gate(n(), None, None, {}, seeded=False)
    assert not gate(n({"tag": "c"}), None, None, {})
    assert not gate(n(), "label__X", None, {})
    assert not gate(n(name="d"), None, {"d": []}, {})
    assert not gate(n(name="a"), None, None, {"a": None})
    with target_mode(ExecutionTarget.GPU):
        assert not gate(n(), None, None, {})


def test_unseeded_walk_declines_and_matches_pandas():
    ids, edges = [0, 1, 2, 3], [(0, 1), (1, 2), (2, 3), (2, 99)]
    nodes = pd.DataFrame({"id": ids})
    g_pd = graphistry.nodes(nodes, "id").edges(pd.DataFrame(edges, columns=["s", "d"]), "s", "d")
    g_pl = graphistry.nodes(pl.from_pandas(nodes), "id").edges(pl.from_pandas(g_pd._edges), "s", "d")
    query = "MATCH (a)-[]->()-[]->(d) RETURN DISTINCT d.id AS k"
    with index_trace() as steps:
        got = g_pl.gfql(query, engine="polars")._nodes["k"].to_list()
    want = g_pd.gfql(query, engine="pandas", index_policy="off")._nodes["k"].tolist()
    assert sorted(got) == sorted(want) == [2, 3]
    assert [s["served"] for s in steps if s.get("seam") == "binding_open_node"] == [False, False]


def test_a_broad_start_filter_declines_like_an_unseeded_walk(monkeypatch):
    nodes = pl.DataFrame({"id": list(range(7)), "kind": ["p"] * 7})
    frame = pl.DataFrame({"s": [0, 1, 2, 3], "d": [1, 2, 3, 99]})
    g = graphistry.nodes(nodes, "id").edges(frame, "s", "d")
    query = "MATCH (a {kind: 'p'})-[]->()-[]->(d) RETURN d.id AS k"
    _, served = _run(g, query)
    assert served == [False, False]
    assert _same_without_route(g, query, monkeypatch) == [(2,), (3,)]
