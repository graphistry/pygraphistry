"""Indexed connected bindings honor Cypher relationship uniqueness (#2177).

A MATCH pattern may not bind one relationship to two of its hops. The indexed
bindings paths must return exactly the canonical rows for repeated-type, untyped,
mixed-direction and undirected multi-hop patterns, including self-loops and
parallel edges; distinct-type hops skip the reuse filter.
"""
from graphistry.tests.gpu_lanes import CUDF_LANE
import os
import random
from typing import Any, List

import numpy as np
import pandas as pd
import pytest

import graphistry
from graphistry.compute.gfql.index import index_trace


def _engines() -> List[str]:
    engines = ["pandas"]
    try:
        import polars  # noqa: F401
        engines.append("polars")
    except ImportError:
        pass
    if CUDF_LANE:
        engines.append("cudf")
    return engines


def _bind(nodes: pd.DataFrame, edges: pd.DataFrame, engine: str) -> Any:
    if engine == "polars":
        import polars as pl
        return graphistry.nodes(pl.from_pandas(nodes), "id").edges(pl.from_pandas(edges), "s", "d")
    if engine == "cudf":
        cudf = pytest.importorskip("cudf")
        return graphistry.nodes(cudf.from_pandas(nodes), "id").edges(cudf.from_pandas(edges), "s", "d")
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _rows(result: Any) -> List[tuple]:
    frame = result._nodes
    if not hasattr(frame, "iloc") or hasattr(frame, "to_arrow"):
        frame = frame.to_pandas()
    return sorted(map(tuple, frame.astype(object).values.tolist()), key=repr)


PATTERNS = [
    "MATCH (a {k: 0})-[r1:K]->(b)-[r2:K]->(c) RETURN a.id AS a, b.id AS b, c.id AS c",
    "MATCH (a {k: 0})-[r1]->(b)-[r2]->(c) RETURN a.id AS a, b.id AS b, c.id AS c",
    "MATCH (a {k: 0})-[r1:K]->(b)<-[r2:K]-(c) RETURN a.id AS a, b.id AS b, c.id AS c",
    "MATCH (a {k: 0})-[r1:K]-(b)-[r2:K]-(c) RETURN a.id AS a, b.id AS b, c.id AS c",
    "MATCH (a {k: 0})-[r1]-(b)-[r2]-(c) RETURN a.id AS a, b.id AS b, c.id AS c",
    "MATCH (a {k: 0})-[:K]-(b)<-[:C]-(c) RETURN a.id AS a, b.id AS b, c.id AS c",
    "MATCH (a {k: 0})-[r1:K]-(b)<-[r2:C]-(c)-[r3:T]->(d) RETURN a.id AS a, b.id AS b, c.id AS c, d.id AS d",
]


def _random_graph(seed: int) -> Any:
    rng = random.Random(seed)
    ids = list(range(rng.randint(2, 7)))
    nodes = pd.DataFrame({"id": ids, "k": [rng.choice([0, 1]) for _ in ids]})
    m = rng.randint(0, 14)
    edges = pd.DataFrame({
        "s": pd.Series([rng.choice(ids) for _ in range(m)], dtype="int64"),
        "d": pd.Series([rng.choice(ids) for _ in range(m)], dtype="int64"),
        "type": pd.Series([rng.choice(["K", "C", "T"]) for _ in range(m)], dtype="object"),
    })
    return nodes, edges


@pytest.mark.parametrize("engine", _engines())
@pytest.mark.parametrize("query", PATTERNS)
@pytest.mark.parametrize("check_engagement", [
    False,
    pytest.param(True, marks=pytest.mark.route_engaged("indexed-kernel")),
])
def test_indexed_bindings_match_canonical_rows(engine: str, query: str, check_engagement: bool) -> None:
    served = 0
    for seed in range(40):
        nodes, edges = _random_graph(seed)
        g = _bind(nodes, edges, engine)
        canonical = _rows(g.gfql(query, engine=engine, index_policy="off"))
        indexed_graph = g.gfql_index_all(engine=engine)
        with index_trace() as steps:
            indexed = _rows(indexed_graph.gfql(query, engine=engine, index_policy="force"))
        served += any(s.get("seam") == "connected_bindings" and s.get("served") for s in steps)
        assert indexed == canonical, f"seed={seed}\nnodes={nodes.to_dict('records')}\nedges={edges.to_dict('records')}"
    if check_engagement:
        assert served, "the indexed bindings path never served; the comparison proves nothing"


@pytest.mark.parametrize("engine", _engines())
@pytest.mark.parametrize("check_engagement", [
    False,
    pytest.param(True, marks=pytest.mark.route_engaged("indexed-kernel")),
])
def test_default_policy_does_not_reuse_a_relationship(engine: str, check_engagement: bool) -> None:
    """Under the default ``use`` policy a selective seed is served by the index and stays exact."""
    rng = np.random.default_rng(0)
    n_nodes, n_edges = 2000, 20000
    edges = pd.concat([
        pd.DataFrame({"s": [0], "d": [5], "type": ["K"]}),
        pd.DataFrame({"s": rng.integers(1, n_nodes, n_edges), "d": rng.integers(1, n_nodes, n_edges), "type": "K"}),
    ], ignore_index=True)
    nodes = pd.DataFrame({"id": np.arange(n_nodes), "k": [0] + [1] * (n_nodes - 1)})
    query = "MATCH (a {k: 0})-[r1:K]->(b)<-[r2:K]-(c) RETURN a.id AS a, b.id AS b, c.id AS c"
    g = _bind(nodes, edges, engine)
    canonical = _rows(g.gfql(query, engine=engine, index_policy="off"))
    with index_trace() as steps:
        indexed = _rows(g.gfql_index_all(engine=engine).gfql(query, engine=engine, index_policy="use"))
    if check_engagement:
        assert any(s.get("seam") == "connected_bindings" and s.get("served") for s in steps)
    assert (0, 5, 0) not in indexed
    assert indexed == canonical


@pytest.mark.parametrize("engine", _engines())
def test_internal_hop_column_does_not_shadow_user_alias(engine: str) -> None:
    nodes = pd.DataFrame({"id": [0, 1, 2], "k": [0, 1, 1]})
    edges = pd.DataFrame({"s": [0, 1], "d": [1, 2], "type": ["K", "K"]})
    query = (
        "MATCH (__gfql_ib_hop_edge_1__ {k: 0})-[r1:K]->(b)-[r2:K]->(c) "
        "RETURN __gfql_ib_hop_edge_1__.id AS a, b.id AS b, c.id AS c"
    )
    g = _bind(nodes, edges, engine).gfql_index_all(engine=engine)
    canonical = _rows(g.gfql(query, engine=engine, index_policy="off"))
    with index_trace() as steps:
        indexed = _rows(g.gfql(query, engine=engine, index_policy="force"))
    assert canonical == [(0, 1, 2)]
    assert indexed == canonical
    assert not any(s.get("seam") == "connected_bindings" and s.get("served") for s in steps)


@pytest.mark.parametrize("engine", _engines())
@pytest.mark.parametrize("check_engagement", [
    False,
    pytest.param(True, marks=pytest.mark.route_engaged("indexed-kernel")),
])
def test_property_seeded_path_reuses_nodes_but_not_relationships(engine: str, check_engagement: bool) -> None:
    """A node-property seed reaches the same edge-identity guard as scan seeding."""
    nodes = pd.DataFrame({"id": range(100), "k": [0] + [1] * 99})
    edges = pd.DataFrame({"s": [0, 0, 1], "d": [0, 1, 0], "type": ["K"] * 3})
    query = (
        "MATCH (a {k: 0})-[r1:K]->(b)-[r2:K]->(c) "
        "RETURN a.id AS a, b.id AS b, c.id AS c"
    )
    plain = _bind(nodes, edges, engine)
    canonical = _rows(plain.gfql(query, engine=engine, index_policy="off"))
    with index_trace() as no_property_steps:
        no_property = _rows(
            plain.gfql_index_all(engine=engine).gfql(query, engine=engine, index_policy="force")
        )
    indexed = plain.gfql_index_all(engine=engine).gfql_index_node_props(["k"], engine=engine)
    with index_trace() as steps:
        actual = _rows(indexed.gfql(query, engine=engine, index_policy="force"))

    assert canonical == [(0, 0, 1), (0, 1, 0)]
    assert no_property == canonical
    assert not any(s.get("seam") == "connected_bindings" and s.get("served") for s in no_property_steps)
    assert actual == canonical
    if check_engagement:
        assert any(s.get("seam") == "connected_bindings" and s.get("served") for s in steps)


_LOOP_NODE_TABLES = {"descending": [2**53 + 1, 2**53], "ascending": [2**53, 2**53 + 1]}


@pytest.mark.route_engaged("indexed-kernel")
@pytest.mark.parametrize("order", ["descending", "ascending"])
def test_colliding_self_loops_return_no_rows_from_the_indexed_route(order: str) -> None:
    nodes = pd.DataFrame({"id": np.asarray(_LOOP_NODE_TABLES[order], dtype="int64")})
    edges = pd.DataFrame({
        "s": np.asarray([2**53, 2**53 + 1], dtype="uint64"),
        "d": np.asarray([2**53, 2**53 + 1], dtype="int64"),
        "edge_type": ["FOLLOWS", "FOLLOWS"],
    })
    query = (
        "MATCH (a)-[e1 {edge_type: 'FOLLOWS'}]->(b)-[e2 {edge_type: 'FOLLOWS'}]->(c) "
        f"WHERE a.id IN [{2**53}, {2**53 + 1}] RETURN c.id AS target_id ORDER BY target_id"
    )
    resident = _bind(nodes, edges, "pandas").gfql_index_all(engine="pandas")
    with index_trace() as steps:
        indexed = resident.gfql(query, engine="pandas", index_policy="force")
    served = [s for s in steps if s.get("seam") == "connected_bindings" and s.get("served")]
    assert len(served) == 1, steps
    assert [int(v) for v in indexed._nodes["target_id"]] == [], order


_LIMIT = 2**53
_PARTNER, _SEED, _MIDDLE, _TARGET, _DECOY_END = (_LIMIT + k for k in (0, 1, 2, 3, 5))
_FOLLOWS = [(_SEED, _MIDDLE), (_MIDDLE, _TARGET), (_PARTNER, _DECOY_END)]


@pytest.mark.parametrize("check_engagement", [
    False,
    pytest.param(True, marks=pytest.mark.route_engaged("indexed-kernel")),
])
def test_signed_seed_on_unsigned_ids_is_exact(check_engagement: bool) -> None:
    nodes = pd.DataFrame({
        "id": np.asarray([_PARTNER, _SEED, _MIDDLE, _TARGET, _DECOY_END], dtype="uint64"),
    })
    edges = pd.DataFrame({
        "s": np.asarray([source for source, _ in _FOLLOWS], dtype="uint64"),
        "d": np.asarray([destination for _, destination in _FOLLOWS], dtype="uint64"),
        "edge_type": ["FOLLOWS"] * len(_FOLLOWS),
    })
    query = (
        "MATCH (a)-[e1 {edge_type: 'FOLLOWS'}]->(b)-[e2 {edge_type: 'FOLLOWS'}]->(c) "
        f"WHERE a.id IN [{_SEED}] "
        "RETURN DISTINCT c.id AS target_id ORDER BY target_id LIMIT 1000"
    )
    resident = _bind(nodes, edges, "pandas").gfql_index_all(engine="pandas")
    with index_trace() as scan_steps:
        scan_result = resident.gfql(query, engine="pandas", index_policy="off")
    with index_trace() as indexed_steps:
        indexed_result = resident.gfql(query, engine="pandas", index_policy="use")
    assert [int(target) for target in scan_result._nodes["target_id"]] == [_TARGET], "scan"
    assert [int(target) for target in indexed_result._nodes["target_id"]] == [_TARGET], "indexed"
    if check_engagement:
        scan_seams = [step for step in scan_steps if step.get("seam") == "connected_bindings"]
        indexed_seams = [
            step for step in indexed_steps if step.get("seam") == "connected_bindings"
        ]
        assert [(seam["served"], seam["reason"]) for seam in scan_seams] == [
            (False, "index_policy_off")
        ]
        assert [(seam["served"], seam["reason"], seam["path"]) for seam in indexed_seams] == [
            (True, "served", "index")
        ], indexed_seams
        hops = indexed_seams[0]["hop_details"]
        assert [hop["frontier_n"] for hop in hops] == [1, 1], indexed_seams


@pytest.mark.parametrize("check_engagement", [
    False,
    pytest.param(True, marks=pytest.mark.route_engaged("indexed-kernel")),
])
def test_indexed_join_preserves_edge_weights_and_endpoint_types(
    check_engagement: bool,
) -> None:
    """Internal join keys may change dtype, but projected edge properties may not."""
    nodes = pd.DataFrame({"id": [1, 2, 3]})
    edges = pd.DataFrame({
        "s": np.asarray([2, 3], dtype="uint64"),
        "d": np.asarray([3, 1], dtype="uint64"),
        "weight": [11, 22],
    })
    query = (
        "MATCH (a)-[e1]-(b)-[e2]->(c) WHERE a.id IN [2] "
        "RETURN e1.weight AS first_weight, e2.weight AS second_weight, "
        "e1.s AS source_id, e2.d AS target_id"
    )
    graph = _bind(nodes, edges, "pandas").gfql_index_all(engine="pandas")
    with index_trace() as steps:
        result = graph.gfql(query, engine="pandas", index_policy="force")._nodes
    assert result.to_dict("records") == [
        {"first_weight": 11, "second_weight": 22, "source_id": 2, "target_id": 1}
    ]
    assert result["source_id"].dtype == edges["s"].dtype
    assert result["target_id"].dtype == edges["d"].dtype
    if check_engagement:
        assert any(step.get("seam") == "connected_bindings" and step.get("served") for step in steps)


@pytest.mark.parametrize("check_engagement", [
    False,
    pytest.param(True, marks=pytest.mark.route_engaged("indexed-kernel")),
])
def test_nullable_unsigned_endpoints_against_signed_nodes_keep_dtype_and_ignore_na(
    check_engagement: bool,
) -> None:
    nodes = pd.DataFrame({"id": np.asarray([1, 2, 3, 5], dtype="int64")})
    edges = pd.DataFrame({
        "s": pd.array([2, 3, 2, 0], dtype="UInt64"),
        "d": pd.array([3, 1, None, 5], dtype="UInt64"),
        "weight": np.asarray([11, 22, 33, 44], dtype="int16"),
    })
    query = (
        "MATCH (a)-[e1]->(b)-[e2]->(c) WHERE a.id IN [2] "
        "RETURN e1.s AS s1, e1.d AS d1, e2.s AS s2, e2.d AS d2, c.id AS target"
    )
    graph = _bind(nodes, edges, "pandas").gfql_index_all(engine="pandas")
    with index_trace() as steps:
        result = graph.gfql(query, engine="pandas", index_policy="force")._nodes
    assert result.to_dict("records") == [{"s1": 2, "d1": 3, "s2": 3, "d2": 1, "target": 1}]
    assert [str(result[name].dtype) for name in ("s1", "d1", "s2", "d2")] == ["UInt64"] * 4
    if check_engagement:
        seams = [step for step in steps if step.get("seam") == "connected_bindings"]
        assert [(seam["served"], seam["path"]) for seam in seams] == [(True, "index")], seams


@pytest.mark.parametrize("engine", [engine for engine in _engines() if engine != "polars"])
@pytest.mark.parametrize("node_dtype,edge_dtype", [
    pytest.param("int64", "UInt64", id="signed_nodes_unsigned_edges"),
    pytest.param("uint64", "Int64", id="unsigned_nodes_signed_edges"),
])
@pytest.mark.parametrize("check_engagement", [
    False,
    pytest.param(True, marks=pytest.mark.route_engaged("indexed-kernel")),
])
def test_nullable_mixed_signedness_large_ids_ignore_na_and_never_merge_through_float(
    engine: str, node_dtype: str, edge_dtype: str, check_engagement: bool,
) -> None:
    ids = [0, _PARTNER, _SEED, _MIDDLE, _TARGET, _DECOY_END, _LIMIT + 6]
    pairs = [
        (_SEED, _MIDDLE), (_MIDDLE, _TARGET), (_SEED, None), (0, _MIDDLE),
        (_PARTNER, _DECOY_END), (_DECOY_END, _LIMIT + 6),
    ]
    nodes = pd.DataFrame({"id": np.asarray(ids, dtype=node_dtype)})
    edges = pd.DataFrame({
        "s": pd.array([source for source, _ in pairs], dtype=edge_dtype),
        "d": pd.array([destination for _, destination in pairs], dtype=edge_dtype),
    })
    kept = [
        (index, source, destination)
        for index, (source, destination) in enumerate(pairs)
        if source is not None and destination is not None
    ]
    expected = sorted(
        (destination2, source1)
        for index1, source1, destination1 in kept
        for index2, source2, destination2 in kept
        if index1 != index2 and source1 == _SEED and source2 == destination1
    )
    assert expected == [(_TARGET, _SEED)]
    query = (
        "MATCH (a)-[e1]->(b)-[e2]->(c) "
        f"WHERE a.id IN [{_SEED}] "
        "RETURN c.id AS target_id, e1.s AS source_id"
    )
    graph = _bind(nodes, edges, engine).gfql_index_all(engine=engine)
    with index_trace() as steps:
        frame = graph.gfql(query, engine=engine, index_policy="force")._nodes
    if engine == "cudf":
        cudf = pytest.importorskip("cudf")
        assert isinstance(frame, cudf.DataFrame)
    assert frame["source_id"].dtype == graph._edges["s"].dtype
    assert str(frame["source_id"].dtype).lower() == edge_dtype.lower()
    if engine == "cudf":
        frame = frame.to_pandas()
    got = sorted(zip((int(v) for v in frame["target_id"]), (int(v) for v in frame["source_id"])))
    assert got == expected, got
    if check_engagement:
        seams = [step for step in steps if step.get("seam") == "connected_bindings"]
        assert [(seam["served"], seam["path"]) for seam in seams] == [(True, "index")], seams


@pytest.mark.parametrize("engine", [engine for engine in _engines() if engine != "polars"])
@pytest.mark.parametrize("check_engagement", [
    False,
    pytest.param(True, marks=pytest.mark.route_engaged("indexed-kernel")),
])
@pytest.mark.parametrize("restrict", [False, True])
def test_mixed_seed_list_keeps_both_unsigned_targets(engine: str, check_engagement: bool, restrict: bool) -> None:
    from graphistry.compute.ast import e_forward, n, rows, select

    high = 2**63
    nodes = pd.DataFrame({"id": np.asarray([_PARTNER, _SEED, high, 1, 2, 3, 4, 5, 6], dtype="uint64")})
    edges = pd.DataFrame({
        "s": np.asarray([_PARTNER, _SEED, high, 1, 2, 3], dtype="uint64"),
        "d": np.asarray([1, 2, 3, 4, 5, 6], dtype="uint64"),
    })
    nodes["keep"] = nodes["id"] == _SEED
    query = [
        n({"id": [_SEED, high], **({"keep": True} if restrict else {})}, name="a"), e_forward(name="e"), n(name="b"),
        e_forward(name="f"), n(name="c"), rows(), select([("target", "c.id")]),
    ]
    graph = _bind(nodes, edges, engine).gfql_index_all(engine=engine)
    with index_trace() as steps:
        frame = graph.gfql(query, engine=engine, index_policy="force")._nodes
    targets = frame["target"]
    assert sorted(targets.to_arrow().to_pylist() if engine == "cudf" else list(targets)) == ([5] if restrict else [5, 6])
    if check_engagement:
        assert any(step.get("seam") == "connected_bindings" and step["served"] for step in steps)


def test_seed_membership_declines_overridden_predicate() -> None:
    from graphistry.compute.gfql.index.bindings import _membership_seed_ids
    from graphistry.compute.predicates.is_in import IsIn

    class OddOnly(IsIn):
        def __call__(self, series):
            return super().__call__(series) & (series % 2 == 1)

    assert _membership_seed_ids(IsIn([1, 2])) == [1, 2]
    assert _membership_seed_ids(OddOnly([1, 2])) is None

    class PredicateList(OddOnly, list):
        pass

    assert _membership_seed_ids(PredicateList([1, 2])) is None
