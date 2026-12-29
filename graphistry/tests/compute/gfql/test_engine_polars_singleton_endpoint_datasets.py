"""Queries that do and do not reach the one-id endpoint comparison, on graphs shaped like the flights, social
and follower datasets, across id types. Rows are compared with the general path and with pandas, and the ids
handed to each endpoint restriction are pinned per query."""
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Tuple
from unittest.mock import patch

import pytest

pl = pytest.importorskip("polars")
import graphistry  # noqa: E402
from graphistry.compute.gfql.lazy.engine.polars import row_pipeline  # noqa: E402
from graphistry.tests.compute.gfql.routes.switch import routes_off  # noqa: E402

ROUTES = ["polars-seed-first", "polars-destination-first"]
EQUALITY = [pl.String, pl.Int64, pl.Int32, pl.UInt32, pl.UInt64]
MEMBERSHIP_ONLY = [pl.Int16, pl.UInt8]
# source, destination, relationship kind, year, departure, arrival
ROWS = [
    (1, 2, "A", 2020, 100, 200), (1, 3, "A", 2020, 110, 210), (2, 4, "A", 2020, 300, 400), (3, 4, "A", 2020, 150, 250),
    (3, 4, "B", 2021, 320, 420), (1, 3, "B", 2021, 90, 190), (2, 5, "A", 2021, 310, 410), (4, 1, "A", 2020, 500, 600),
    (5, 4, "B", 2020, 50, 60), (1, 1, "A", 2020, 10, 20), (6, 4, "A", 2020, 5, 6), (1, 2, "A", 2020, 100, 200),
]
NODES = [(1, "west", "n1"), (2, "west", "n2"), (3, "east", "n3"), (4, "east", "n4"), (5, "west", "n5"), (6, "north", "n6")]


def _frames(dtype: Any) -> Tuple[Any, Any]:
    nodes = pl.DataFrame(NODES, schema=["id", "region", "name"], orient="row").with_columns(pl.col("id").cast(dtype))
    edges = pl.DataFrame(ROWS, schema=["s", "d", "kind", "year", "dep", "arr"], orient="row").with_columns(
        pl.col("s").cast(dtype), pl.col("d").cast(dtype))
    return nodes, edges


def _lit(dtype: Any, value: int) -> str:
    return f"'{value}'" if dtype == pl.String else str(value)


def _queries(dtype: Any) -> Dict[str, str]:
    """What each query takes is in ``TAKEN`` and ``BEHIND_THE_FAST_PATH``."""
    one, two, four, five = (_lit(dtype, v) for v in (1, 2, 4, 5))
    return {
        # flights: one origin, one destination, connection time between the hops
        "flights both ends": (
            f"MATCH (a)-[r1]->(b)-[r2]->(c) WHERE a.id = {one} AND c.id = {four} AND r1.arr < r2.dep "
            "RETURN r1.year AS year, count(*) AS n ORDER BY year"),
        "flights destination by name": (
            f"MATCH (a)-[r1]->(b)-[r2]->(c) WHERE a.id = {one} AND c.name = 'n4' AND r1.arr < r2.dep "
            "RETURN count(*) AS n"),
        "flights origin only": (
            f"MATCH (a)-[r1]->(b)-[r2]->(c) WHERE a.id = {one} AND r1.arr < r2.dep "
            "RETURN c.id AS c, count(*) AS n ORDER BY c"),
        "flights two origins and two destinations": (
            f"MATCH (a)-[r1]->(b)-[r2]->(c) WHERE a.id IN [{one}, {two}] AND c.id IN [{four}, {five}] AND r1.arr < r2.dep "
            "RETURN r1.year AS year, count(*) AS n ORDER BY year"),
        "flights by region": (
            "MATCH (a)-[r1]->(b)-[r2]->(c) WHERE a.region = 'west' AND c.region = 'east' AND r1.arr < r2.dep "
            "RETURN count(*) AS n"),
        "flights no endpoint filter": (
            "MATCH ()-[r1]->(n)-[r2]->() WHERE r1.year = 2020 AND r1.arr < r2.dep "
            "RETURN n.id AS n, count(*) AS c ORDER BY n"),
        # social: typed relationships between one person and one other
        "social typed both ends": (
            f"MATCH (p)-[k1 {{kind: 'A'}}]->(f)-[k2 {{kind: 'A'}}]->(g) WHERE p.id = {one} AND g.id = {four} "
            "RETURN f.id AS friend ORDER BY friend"),
        "social typed one person": (
            f"MATCH (p)-[k1 {{kind: 'A'}}]->(f)-[k2 {{kind: 'A'}}]->(g) WHERE p.id = {one} "
            "RETURN g.id AS g, count(*) AS n ORDER BY g"),
        "social typed several people": (
            f"MATCH (p)-[k1 {{kind: 'A'}}]->(f)-[k2 {{kind: 'A'}}]->(g) WHERE p.id IN [{one}, {two}, {five}] "
            "RETURN g.id AS g, count(*) AS n ORDER BY g"),
        # followers: one account's two-hop reach, and the two-seed form
        "followers one account": (
            f"MATCH (a)-[e1 {{kind: 'A'}}]->(b)-[e2 {{kind: 'A'}}]->(c) WHERE a.id = {one} "
            "RETURN c.id AS target, count(*) AS paths ORDER BY target"),
        "followers into one account": (
            f"MATCH (a)-[e1]->(b)-[e2]->(c) WHERE c.id = {four} AND a.region = 'west' "
            "RETURN a.id AS source, count(*) AS paths ORDER BY source"),
        "followers two accounts": (
            f"MATCH (a)-[e1 {{kind: 'A'}}]->(b)-[e2 {{kind: 'A'}}]->(c) WHERE a.id IN [{one}, {two}] "
            "RETURN c.id AS target, count(*) AS paths ORDER BY target"),
    }


NAMES = list(_queries(pl.Int64))


@contextmanager
def _small_tables_admitted() -> Iterator[None]:
    saved = dict(row_pipeline._seed_first_min_edge_rows_override)
    row_pipeline._seed_first_min_edge_rows_override.update({"no_prefilter": 0, "with_prefilter": 0})
    try:
        with patch.object(row_pipeline, "CPU_DESTINATION_FIRST_EDGES_PER_ID", 1), \
                patch.object(row_pipeline, "CPU_SEED_FIRST_MAX_SEED_SHARE", 1.0):
            yield
    finally:
        row_pipeline._seed_first_min_edge_rows_override.clear()
        row_pipeline._seed_first_min_edge_rows_override.update(saved)


def _rows(graph: Any, text: str, engine: str = "polars") -> List[Tuple[Any, ...]]:
    frame = graph.gfql(text, engine=engine)._nodes
    if engine == "pandas":
        return [tuple(r) for r in frame.itertuples(index=False, name=None)]
    return [tuple(r) for r in frame.rows()]


def _restrictions(graph: Any, text: str) -> List[Tuple[int, bool]]:
    """``(number of ids, used membership)`` per endpoint restriction the query took."""
    taken: List[Tuple[int, bool]] = []
    endpoint_ids = row_pipeline._endpoint_ids

    def spy(expr: Any, ids: Any) -> Any:
        with patch.object(row_pipeline, "is_in_ids", wraps=row_pipeline.is_in_ids) as membership:
            out = endpoint_ids(expr, ids)
        taken.append((len(ids), membership.called))
        return out

    with patch.object(row_pipeline, "_endpoint_ids", spy):
        graph.gfql(text, engine="polars")
    return taken


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("dtype", EQUALITY + MEMBERSHIP_ONLY, ids=str)
def test_rows_match_the_general_path_and_pandas(dtype: Any, name: str) -> None:
    nodes, edges = _frames(dtype)
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    frames = graphistry.nodes(nodes.to_pandas(), "id").edges(edges.to_pandas(), "s", "d")
    text = _queries(dtype)[name]
    with _small_tables_admitted():
        served = _rows(graph, text)
        with routes_off(ROUTES):
            general = _rows(graph, text)
    assert served == general == _rows(frames, text, engine="pandas")
    assert served not in ([], [(0,)])


#: Ids handed to each endpoint restriction, in hop order.
TAKEN = {
    "flights both ends": [1, 1], "flights destination by name": [1, 1], "flights origin only": [1],
    "flights two origins and two destinations": [2, 2], "flights by region": [3, 2],
    "flights no endpoint filter": [], "social typed both ends": [1, 1],
}
#: The seeded typed hop answers these first; the restrictions are reached only with that route off.
BEHIND_THE_FAST_PATH = {
    "social typed one person": [1], "followers one account": [1], "followers into one account": [3, 1],
    "social typed several people": [3], "followers two accounts": [2],
}


@pytest.mark.route_engaged(*ROUTES)
@pytest.mark.parametrize("name", sorted(TAKEN) + sorted(BEHIND_THE_FAST_PATH))
@pytest.mark.parametrize("dtype", EQUALITY + MEMBERSHIP_ONLY, ids=str)
def test_each_query_takes_the_restrictions_named(dtype: Any, name: str) -> None:
    nodes, edges = _frames(dtype)
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    with _small_tables_admitted(), routes_off(["cypher-fast"] if name in BEHIND_THE_FAST_PATH else []):
        taken = _restrictions(graph, _queries(dtype)[name])
    assert [count for count, _ in taken] == {**TAKEN, **BEHIND_THE_FAST_PATH}[name]
    assert all(membership == (count != 1 or dtype not in EQUALITY) for count, membership in taken)


MORE = {
    "label on the seed": (
        "MATCH (a:Person {{id: {one}}})-[r1]->(b)-[r2]->(c) WHERE r1.arr < r2.dep RETURN count(*) AS n", [1]),
    "date column across hops": (
        "MATCH (a)-[r1]->(b)-[r2]->(c) WHERE a.id = {one} AND c.id = {four} AND r1.day = r2.day "
        "RETURN count(*) AS n", [1, 1]),
    "undirected first step": (
        "MATCH (a)-[r1]-(b)-[r2]->(c) WHERE a.id = {one} AND c.id = {four} AND r1.arr < r2.dep "
        "RETURN count(*) AS n", [1]),
    "written backwards": (
        "MATCH (c)<-[r2]-(b)<-[r1]-(a) WHERE c.id = {four} AND a.id = {one} AND r1.arr < r2.dep "
        "RETURN count(*) AS n", [1, 1]),
    "three hops": (
        "MATCH (a)-[r1]->(b)-[r2]->(c)-[r3]->(d) WHERE a.id = {one} AND d.id = {one} "
        "AND r1.arr < r2.dep AND r2.arr < r3.dep RETURN count(*) AS n", [1, 1]),
    "no destination": (
        "MATCH (a)-[r1]->(b)-[r2]->(c) WHERE a.id = {one} AND c.id = {gone} AND r1.arr < r2.dep "
        "RETURN count(*) AS n", [1, 0]),
}


@pytest.mark.route_engaged(*ROUTES)
@pytest.mark.parametrize("name", sorted(MORE))
@pytest.mark.parametrize("dtype", [pl.String, pl.Int64], ids=str)
def test_more_shapes_take_the_restrictions_named(dtype: Any, name: str) -> None:
    nodes, edges = _frames(dtype)
    nodes = nodes.with_columns(pl.lit(True).alias("label__Person"))
    edges = edges.with_columns(pl.date(pl.col("year"), 1, 1).alias("day"))
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    template, counts = MORE[name]
    text = template.format(one=_lit(dtype, 1), four=_lit(dtype, 4), gone=_lit(dtype, 99))
    with _small_tables_admitted():
        taken = _restrictions(graph, text)
        served = _rows(graph, text)
        with routes_off(ROUTES):
            assert served == _rows(graph, text)
    assert [count for count, _ in taken] == counts
    assert all(membership == (count != 1) for count, membership in taken)
    frames = graphistry.nodes(nodes.to_pandas(), "id").edges(edges.to_pandas(), "s", "d")
    assert served == _rows(frames, text, engine="pandas")
