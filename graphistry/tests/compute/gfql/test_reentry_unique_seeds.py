"""``... WITH DISTINCT m MATCH (m)-...``: unique carried seeds can restrict the grouped and two-hop count routes.

Expected values come from plain Python over the edge list. Controls must answer as with the routes off."""
from collections import Counter

import pandas as pd
import pytest

import graphistry
from graphistry.compute.gfql.index import index_trace
from graphistry.tests.compute.gfql.engagement import assert_fast_path, fast_path_decisions
from graphistry.tests.compute.gfql.routes.switch import routes_off

CITY = {0: "a", 1: "b", 2: "c", 3: "a", 4: "x", 5: "y", 6: "x", 7: None}
# parallel edges 1->4, self-loops on a seed (1) and beyond it (5), a missing city (7)
EDGES = [(0, 1), (0, 2), (3, 1), (3, 2), (1, 4), (1, 4), (1, 5), (2, 5), (4, 6), (5, 5), (1, 1), (2, 7)]
ENGINES = ["pandas", "polars"]
F = "[{rel: 'F'}]"
PREFIX = f"MATCH (p)-{F}->(m) WHERE p.id IN [0, 3] "
GROUPED = f"MATCH (m)-{F}->(t {{kind: 'P'}}) RETURN t.city AS city, count(*) AS n ORDER BY city"
TWO_HOP = f"MATCH (m)-{F}->(u)-{F}->(v) RETURN count(*) AS n"


def _graph(engine):
    nodes = pd.DataFrame({"id": list(CITY), "city": list(CITY.values()), "kind": ["P"] * len(CITY)})
    edges = pd.DataFrame(EDGES, columns=["s", "d"]).assign(rel="F")
    if engine == "polars":
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _rows(g, query, engine):
    out = g.gfql(query, engine=engine)._nodes
    out = out.to_pandas() if hasattr(out, "to_pandas") else out
    return [tuple(None if pd.isna(v) else v for v in row) for row in out.itertuples(index=False, name=None)]


def _seeds(distinct, starts=(0, 3)):
    found = [d for s, d in EDGES if s in starts]
    return sorted(set(found)) if distinct else found


def _grouped(seeds):
    counts = Counter(CITY[d] for seed in seeds for s, d in EDGES if s == seed)
    return sorted(counts.items(), key=lambda kv: (kv[0] is None, kv[0] or ""))


def _two_hop(seeds):
    return [(sum(1 for seed in seeds for i, (a, b) in enumerate(EDGES) if a == seed
                 for j, (c, _) in enumerate(EDGES) if c == b and i != j),)]


SHAPES = {"grouped": (GROUPED, _grouped, "single_hop_grouped_aggregate"),
          "two_hop": (TWO_HOP, _two_hop, "two_hop_count")}


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_distinct_seeds_give_the_counted_answer(shape, engine):
    suffix, expected, _ = SHAPES[shape]
    assert _rows(_graph(engine), PREFIX + "WITH DISTINCT m " + suffix, engine) == expected(_seeds(True))


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_distinct_seeds_are_served_by_the_count_route(shape, engine):
    """The new behaviour: red until the route accepts unique carried seeds."""
    suffix, _, route = SHAPES[shape]
    assert_fast_path(_graph(engine), PREFIX + "WITH DISTINCT m " + suffix, route, served=True, engine=engine)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_repeated_seeds_keep_their_multiplicity(shape, engine):
    suffix, expected, route = SHAPES[shape]
    g, query = _graph(engine), PREFIX + "WITH m " + suffix
    assert _rows(g, query, engine) == expected(_seeds(False))
    assert not fast_path_decisions(g, query, engine=engine).get(route)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_no_seeds_count_nothing(shape, engine):
    suffix, expected, _ = SHAPES[shape]
    query = f"MATCH (p)-{F}->(m) WHERE p.id IN [6] WITH DISTINCT m " + suffix
    assert _rows(_graph(engine), query, engine) == expected([])


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_the_suffix_alone_is_served_today(shape, engine):
    """Green before any change; if red, these shapes cannot show the new behaviour and need other queries."""
    suffix, _, route = SHAPES[shape]
    assert_fast_path(_graph(engine), suffix, route, served=True, engine=engine)


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("engine", ENGINES)
def test_without_order_by_the_same_rows_are_served(engine):
    """Row order without ORDER BY is not promised; the rows are."""
    g, query = _graph(engine), PREFIX + f"WITH DISTINCT m MATCH (m)-{F}->(t) RETURN t.id AS k, count(*) AS n"
    want = Counter(d for seed in _seeds(True) for s, d in EDGES if s == seed)
    assert sorted(_rows(g, query, engine)) == sorted(want.items())
    assert_fast_path(g, query, "single_hop_grouped_aggregate", served=True, engine=engine)


ROUTES = ("single_hop_grouped_aggregate", "two_hop_count")


def _served(g, query, engine, **kwargs):
    with index_trace() as trace:
        g.gfql(query, engine=engine, **kwargs)
    return [step.get("seam") for step in map(dict, trace) if step.get("served") and step.get("seam") in ROUTES]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_a_policy_keeps_the_general_path(shape, engine):
    query = PREFIX + "WITH DISTINCT m " + SHAPES[shape][0]
    assert not _served(_graph(engine), query, engine, policy={"preload": lambda context: None})


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_empty_seeds_keep_the_general_path(shape, engine):
    query = f"MATCH (p)-{F}->(m) WHERE p.id IN [6] WITH DISTINCT m " + SHAPES[shape][0]
    assert not _served(_graph(engine), query, engine)


@pytest.mark.parametrize("engine", ENGINES)
def test_a_null_seed_does_not_match_a_null_node_id(engine):
    nodes = pd.DataFrame({"id": [1.0, 2.0, 3.0, None], "city": ["a", "b", "c", "n"]})
    edges = pd.DataFrame({"s": [1.0, None, 2.0], "d": [2.0, 3.0, 3.0]}).assign(rel="F")
    if engine == "polars":
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    query = (f"MATCH (p) WHERE p.id IN [1, 3] OPTIONAL MATCH (p)-{F}->(m) WITH DISTINCT m "
             f"MATCH (m)-{F}->(t) RETURN t.city AS city, count(*) AS n ORDER BY city")
    routed = _outcome(g, query, engine)
    with routes_off(["cypher-fast"]):
        assert routed == _outcome(g, query, engine)


@pytest.mark.parametrize("engine", ENGINES)
def test_an_alias_named_like_a_column_keeps_the_general_path(engine):
    query = PREFIX.replace("(m)", "(city)") + f"WITH DISTINCT city MATCH (city)-{F}->(t) RETURN t.id AS k, count(*) AS n ORDER BY k"
    g = _graph(engine)
    routed = _outcome(g, query, engine)
    with routes_off(["cypher-fast"]):
        assert routed == _outcome(g, query, engine)
    if isinstance(routed, list):
        assert not _served(g, query, engine)


CONTROLS = {
    "two_carried_aliases": PREFIX + "WITH DISTINCT p, m " + TWO_HOP,
    "carried_scalar": PREFIX + "WITH DISTINCT m, p.city AS home " + TWO_HOP,
    "property_not_node": PREFIX + f"WITH DISTINCT m.id AS k MATCH (u)-{F}->(t) WHERE u.id = k RETURN count(*) AS n",
    "optional_prefix": f"MATCH (p) WHERE p.id IN [0, 6] OPTIONAL MATCH (p)-{F}->(m) WITH DISTINCT m " + TWO_HOP,
    "later_unwind": PREFIX + f"WITH DISTINCT m MATCH (m)-{F}->(t) UNWIND [1, 2] AS k RETURN count(*) AS n",
    "seed_not_first": PREFIX + f"WITH DISTINCT m MATCH (t)-{F}->(m) RETURN count(*) AS n",
    "three_hops": PREFIX + f"WITH DISTINCT m MATCH (m)-{F}->(t)-{F}->(u)-{F}->(v) RETURN count(*) AS n",
}


def _outcome(g, query, engine):
    try:
        return _rows(g, query, engine)
    except Exception as error:  # an unsupported form must stay unsupported
        return type(error).__name__


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("case", sorted(CONTROLS))
def test_control_answers_as_with_the_routes_off(case, engine):
    g, query = _graph(engine), CONTROLS[case]
    routed = _outcome(g, query, engine)
    with routes_off(["cypher-fast"]):
        assert routed == _outcome(g, query, engine)
    # an OPTIONAL prefix may be served: its null seed matches nothing
    if isinstance(routed, list) and case != "optional_prefix":
        seen = fast_path_decisions(g, query, engine=engine)
        assert not seen.get("single_hop_grouped_aggregate") and not seen.get("two_hop_count"), seen


@pytest.mark.parametrize("engine", ENGINES)
def test_limit_without_covering_order_by_keeps_general_path(engine):
    query = PREFIX + f"WITH DISTINCT m MATCH (m)-{F}->(t) RETURN t.city AS city, count(*) AS n LIMIT 1"
    g = _graph(engine)
    routed = _rows(g, query, engine)
    with routes_off(["cypher-fast"]):
        assert routed == _rows(g, query, engine)
    assert not _served(g, query, engine)


def test_unique_reentry_seeds_declines_empty_duplicate_and_missing():
    from graphistry.compute.gfql.cypher.reentry_plan import ReentryPlan
    from graphistry.compute.gfql_fast_paths import unique_reentry_seeds

    plan = ReentryPlan(reentry_alias_name="m", seed_only_distinct=True)
    assert unique_reentry_seeds(plan, pd.DataFrame({"other": [1]}), "id") is None
    assert unique_reentry_seeds(plan, pd.DataFrame({"id": [None]}), "id") is None
    assert unique_reentry_seeds(plan, pd.DataFrame({"id": [1, 1]}), "id") is None


def test_unique_reentry_seeds_declines_lazy_polars():
    pl = pytest.importorskip("polars")
    from graphistry.compute.gfql.cypher.reentry_plan import ReentryPlan
    from graphistry.compute.gfql_fast_paths import unique_reentry_seeds

    plan = ReentryPlan(reentry_alias_name="m", seed_only_distinct=True)
    assert unique_reentry_seeds(plan, pl.DataFrame({"id": [1]}).lazy(), "id") is None
