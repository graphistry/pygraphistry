"""Regression tests for Cypher WITH DISTINCT over whole-node binding rows (#2891)."""
from __future__ import annotations

from typing import Any, List, Optional, Tuple

import pandas as pd
import pytest

import graphistry
from graphistry.compute.exceptions import GFQLValidationError
from graphistry.compute.gfql.cypher.lowering import compile_cypher_query
from graphistry.compute.gfql.cypher.parser import parse_cypher
from graphistry.tests.gpu_lanes import CUDF_LANE, POLARS_GPU_LANE

try:
    import polars as pl
except ImportError:
    pl = None


ENGINES = [
    pytest.param("pandas"),
    pytest.param("polars", marks=pytest.mark.skipif(pl is None, reason="polars is not installed")),
    pytest.param("cudf", marks=pytest.mark.skipif(not CUDF_LANE, reason="requires the cuDF test lane")),
    pytest.param(
        "polars-gpu",
        marks=pytest.mark.skipif(not POLARS_GPU_LANE, reason="requires the Polars-GPU test lane"),
    ),
]


def _build_graph(
    engine: str,
    edges_df: pd.DataFrame,
    nodes_df: Optional[pd.DataFrame] = None,
    *,
    edge_col: Optional[str] = None,
) -> Any:  # hygiene-ok: explicit-any -- Plottable bound with engine-specific frame types
    if engine in {"polars", "polars-gpu"}:
        edges_payload: Any = pl.from_pandas(edges_df)
        nodes_payload: Any = pl.from_pandas(nodes_df) if nodes_df is not None else None
    elif engine == "cudf":
        import cudf

        edges_payload = cudf.from_pandas(edges_df)
        nodes_payload = cudf.from_pandas(nodes_df) if nodes_df is not None else None
    else:
        edges_payload = edges_df
        nodes_payload = nodes_df

    g = graphistry.edges(edges_payload, "s", "d", edge=edge_col)
    if nodes_payload is not None:
        g = g.nodes(nodes_payload, "id")
    return g


def _to_records(result: Any) -> List[dict]:  # hygiene-ok: explicit-any -- engine-agnostic test helper
    df = result._nodes
    if hasattr(df, "to_pandas"):
        df = df.to_pandas()
    return df.to_dict("records")


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("with_edge_id", [False, True], ids=["no-eid", "bound-eid"])
@pytest.mark.parametrize("with_nodes_table", [True, False], ids=["with-nodes", "edges-only"])
def test_with_distinct_node_pair_collapses_parallel_relationships(
    engine: str,
    with_edge_id: bool,
    with_nodes_table: bool,
) -> None:
    edges_data = {"s": [1, 1], "d": [2, 2], "w": [5, 6]}
    if with_edge_id:
        edges_data["eid"] = ["e1", "e2"]
    edges_df = pd.DataFrame(edges_data)
    nodes_df = pd.DataFrame({"id": [1, 2]}) if with_nodes_table else None

    g = _build_graph(engine, edges_df, nodes_df, edge_col="eid" if with_edge_id else None)
    rows = _to_records(
        g.gfql("MATCH (a)-[r]->(b) WITH DISTINCT a, b RETURN count(*) AS v", engine=engine, language="cypher")
    )
    assert rows == [{"v": 1}]


@pytest.mark.parametrize("engine", ENGINES)
def test_with_distinct_vs_bag_across_multiple_node_pairs(engine: str) -> None:
    edges_df = pd.DataFrame({"s": [1, 1, 1], "d": [2, 2, 3], "eid": ["e1", "e2", "e3"], "w": [5, 6, 7]})
    nodes_df = pd.DataFrame({"id": [1, 2, 3]})
    g = _build_graph(engine, edges_df, nodes_df, edge_col="eid")

    distinct_count = _to_records(
        g.gfql("MATCH (a)-[r]->(b) WITH DISTINCT a, b RETURN count(*) AS v", engine=engine, language="cypher")
    )
    assert distinct_count == [{"v": 2}]

    distinct_pairs = _to_records(
        g.gfql(
            "MATCH (a)-[r]->(b) WITH DISTINCT a, b RETURN a.id AS aid, b.id AS bid",
            engine=engine,
            language="cypher",
        )
    )
    assert sorted((r["aid"], r["bid"]) for r in distinct_pairs) == [(1, 2), (1, 3)]

    bag_count = _to_records(
        g.gfql("MATCH (a)-[r]->(b) WITH a, b RETURN count(*) AS v", engine=engine, language="cypher")
    )
    assert bag_count == [{"v": 3}]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    ("weights", "expected_count"),
    [
        ([5, 6], 2),
        ([5, 5], 1),
    ],
    ids=["distinct-edge-weight", "equal-edge-weight"],
)
def test_with_distinct_mixed_whole_node_and_scalar_projection(
    engine: str,
    weights: List[int],
    expected_count: int,
) -> None:
    edges_df = pd.DataFrame({"s": [1, 1], "d": [2, 2], "eid": ["e1", "e2"], "w": weights})
    nodes_df = pd.DataFrame({"id": [1, 2], "name": ["alpha", "beta"]})
    g = _build_graph(engine, edges_df, nodes_df, edge_col="eid")

    node_prop_rows = _to_records(
        g.gfql(
            "MATCH (a)-[r]->(b) WITH DISTINCT a, b, b.name AS name RETURN count(*) AS v",
            engine=engine,
            language="cypher",
        )
    )
    assert node_prop_rows == [{"v": 1}]

    edge_prop_rows = _to_records(
        g.gfql(
            "MATCH (a)-[r]->(b) WITH DISTINCT a, b, r.w AS w RETURN count(*) AS v",
            engine=engine,
            language="cypher",
        )
    )
    assert edge_prop_rows == [{"v": expected_count}]


@pytest.mark.parametrize("engine", ENGINES)
def test_with_distinct_followed_by_where_order_limit_and_chained_with(engine: str) -> None:
    edges_df = pd.DataFrame({"s": [1, 1, 1], "d": [2, 2, 3], "w": [5, 6, 7]})
    nodes_df = pd.DataFrame({"id": [1, 2, 3]})
    g = _build_graph(engine, edges_df, nodes_df)

    where_rows = _to_records(
        g.gfql(
            "MATCH (a)-[r]->(b) WITH DISTINCT a, b WHERE a.id = 1 RETURN count(*) AS v",
            engine=engine,
            language="cypher",
        )
    )
    assert where_rows == [{"v": 2}]

    limit_rows = _to_records(
        g.gfql(
            "MATCH (a)-[r]->(b) WITH DISTINCT a, b ORDER BY b.id DESC LIMIT 1 RETURN b.id AS bid",
            engine=engine,
            language="cypher",
        )
    )
    assert limit_rows == [{"bid": 3}]

    chained_rows = _to_records(
        g.gfql(
            "MATCH (a)-[r]->(b) WITH DISTINCT a, b WITH a, b RETURN count(*) AS v",
            engine=engine,
            language="cypher",
        )
    )
    assert chained_rows == [{"v": 2}]


@pytest.mark.parametrize("engine", ENGINES)
def test_with_followed_by_return_distinct_whole_nodes(engine: str) -> None:
    edges_df = pd.DataFrame({"s": [1, 1], "d": [2, 2], "eid": ["e1", "e2"], "w": [5, 6]})
    nodes_df = pd.DataFrame({"id": [1, 2]})
    g = _build_graph(engine, edges_df, nodes_df, edge_col="eid")

    rows = _to_records(
        g.gfql("MATCH (a)-[r]->(b) WITH a, b RETURN DISTINCT a, b", engine=engine, language="cypher")
    )
    assert [(row["a.id"], row["b.id"]) for row in rows] == [(1, 2)]


@pytest.mark.parametrize("engine", ENGINES)
def test_with_distinct_subset_over_cartesian_match_drops_unprojected_alias(engine: str) -> None:
    edges_df = pd.DataFrame({"s": [1], "d": [2]})
    nodes_df = pd.DataFrame({"id": [1, 2]})
    g = _build_graph(engine, edges_df, nodes_df)

    rows = _to_records(
        g.gfql("MATCH (a), (b), (c) WITH DISTINCT a, b RETURN count(*) AS v", engine=engine, language="cypher")
    )
    assert rows == [{"v": 4}]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("MATCH (a)-[r]->(b) WITH DISTINCT a AS x, b AS y, b.v AS a RETURN count(*) AS n", [(5,)]),
        ("MATCH (a)-[r]->(b) WITH DISTINCT a AS x, b AS y, 1 AS a RETURN count(*) AS n", [(5,)]),
        ("MATCH (a)-[r]->(b) WITH DISTINCT a, b WITH DISTINCT a RETURN a.id AS i", [(1,), (2,), (3,)]),
        ("MATCH (a), (b) WITH DISTINCT a RETURN a.id AS i", [(1,), (2,), (3,), (4,)]),
        ("MATCH (a)-[r]->(b)-[q]->(c) WITH DISTINCT a, c RETURN count(*) AS n", [(6,)]),
        ("MATCH (a)-[r]-(b) WITH DISTINCT a, b RETURN count(*) AS n", [(7,)]),
    ],
    ids=[
        "scalar-named-like-a-node", "constant-named-like-a-node", "chained",
        "one-of-two-nodes", "two-hop-ends", "undirected",
    ],
)
def test_with_distinct_keys_on_the_projected_nodes(engine: str, query: str, expected: List[Tuple[int, ...]]) -> None:
    edges_df = pd.DataFrame({"s": [1, 1, 2, 1, 3, 3, 2], "d": [2, 2, 1, 3, 3, 3, 4], "w": [5, 6, 5, 5, 7, 8, 5]})
    nodes_df = pd.DataFrame({"id": [1, 2, 3, 4], "v": [5, 6, 5, 5]})
    rows = _to_records(_build_graph(engine, edges_df, nodes_df).gfql(query, engine=engine))
    assert sorted(tuple(row.values()) for row in rows) == expected


@pytest.mark.parametrize(
    "query",
    [
        "MATCH (a), (b) WITH DISTINCT a WHERE b.v = 6 RETURN a.id AS i",
        "MATCH (a)-[r]->(b) WHERE a.v = 5 OR b.v = 6 WITH DISTINCT a, b WHERE r.w = 6 RETURN count(*) AS n",
        "MATCH (a), (b) WITH DISTINCT a.v AS av, b ORDER BY a.id DESC LIMIT 1 RETURN av",
        "MATCH (a), (b) WITH DISTINCT a WHERE id(b) = 1 RETURN a.id AS i",
        "MATCH (a), (b) WITH DISTINCT a, b.v AS b WHERE b.id = 1 RETURN a.id AS i",
        "MATCH (a), (b) WITH DISTINCT b.v AS b, a ORDER BY b.id DESC LIMIT 1 RETURN a.id AS i",
        "MATCH (a), (b) WITH a, b.v AS w WITH DISTINCT a WHERE w = 6 RETURN a.id AS i",
        "MATCH (a), (b) WITH a, b.v AS w WITH DISTINCT a ORDER BY w LIMIT 1 RETURN a.id AS i",
    ],
    ids=[
        "where-node", "where-relationship", "order-by", "where-id-function", "where-property-of-a-scalar",
        "order-by-property-of-a-scalar", "where-earlier-scalar", "order-by-earlier-scalar",
    ],
)
def test_with_distinct_rejects_a_filter_or_sort_on_an_alias_it_drops(query: str) -> None:
    with pytest.raises(GFQLValidationError, match="does not project"):
        compile_cypher_query(parse_cypher(query))


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("MATCH (a), (b) WITH DISTINCT a WHERE a.v = 6 RETURN a.id AS i", [2]),
        ("MATCH (a), (b) WITH DISTINCT a ORDER BY a.id DESC LIMIT 1 RETURN a.id AS i", [4]),
        ("MATCH (a), (b) WITH DISTINCT a.v AS av, b ORDER BY a.v DESC, b.id LIMIT 1 RETURN av AS i", [6]),
        ("MATCH (a), (b) WITH DISTINCT a.v AS av, b WHERE av = 6 RETURN count(*) AS i", [4]),
        ("MATCH (a), (b) WITH DISTINCT a.v AS av, b WHERE a.v = 6 RETURN count(*) AS i", [4]),
        ("MATCH (a), (b) WITH DISTINCT a.v AS av, b ORDER BY a.v + 1 DESC, b.id LIMIT 1 RETURN av AS i", [6]),
        ("MATCH (a), (b) WITH DISTINCT a.v+1 AS k, b ORDER BY a.v + 1 DESC, b.id LIMIT 1 RETURN k AS i", [7]),
        ("MATCH (a), (b) WITH DISTINCT a AS x, b ORDER BY x.v DESC, b.id LIMIT 1 RETURN b.id AS i", [1]),
        ("MATCH (a), (b) WITH DISTINCT b.id AS k, b.v AS b, a WHERE b = 6 RETURN count(*) AS i", [4]),
        ("MATCH (a), (b) WITH a, b.v AS w WITH DISTINCT a, w WHERE w = 6 RETURN count(*) AS i", [4]),
    ],
    ids=[
        "where-kept-node", "order-by-kept-node", "order-by-projected-expression", "where-output-name",
        "where-projected-expression", "order-by-over-projected-expression", "order-by-other-spacing",
        "order-by-renamed-node", "where-scalar-named-like-a-node", "where-kept-earlier-scalar",
    ],
)
def test_with_distinct_filters_and_sorts_on_what_it_projects(engine: str, query: str, expected: List[int]) -> None:
    nodes_df = pd.DataFrame({"id": [1, 2, 3, 4], "v": [5, 6, 5, 5]})
    g = _build_graph(engine, pd.DataFrame({"s": [1], "d": [2]}), nodes_df)
    assert [row["i"] for row in _to_records(g.gfql(query, engine=engine))] == expected


def test_with_distinct_filter_may_bind_a_local_named_like_a_dropped_alias() -> None:
    g = _build_graph("pandas", pd.DataFrame({"s": [1], "d": [2]}), pd.DataFrame({"id": [1, 2, 3, 4], "v": [5, 6, 5, 5]}))
    query = "MATCH (a), (b) WITH DISTINCT a WHERE any(b IN [6] WHERE b = a.v) RETURN a.id AS i"
    assert _to_records(g.gfql(query, engine="pandas")) == [{"i": 2}]


def test_with_distinct_compiles_explicit_node_subset() -> None:
    compiled = compile_cypher_query(parse_cypher("MATCH (a)-[r]->(b) WITH DISTINCT a, b RETURN count(*) AS v"))
    distinct_ops = [op for op in compiled.chain.chain if getattr(op, "function", None) == "distinct"]
    assert len(distinct_ops) == 1
    assert distinct_ops[0].params.get("subset") == ["a", "b"]
