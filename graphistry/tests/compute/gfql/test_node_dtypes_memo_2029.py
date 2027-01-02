"""#2029: node dtype reads (the object-column string-content gate) are memoized per frame.

The compile cache key asks for node dtypes on every string query; reading them scans every
object column's values, which on a wide node table cost more than the query. The memo keys on
frame identity plus a length/columns fingerprint (the resident indexes' contract).
"""
import os
from pathlib import Path

import pandas as pd
import pytest

import graphistry
from graphistry.compute import filter_by_dict as fbd
from graphistry.compute.gfql import node_dtypes_memo as memo
from graphistry.compute.gfql_unified import gfql_clear_caches


@pytest.fixture(autouse=True)
def _clean():
    memo.clear_node_dtypes_memo()
    yield
    memo.clear_node_dtypes_memo()


def _graph(rows=200):
    nodes = pd.DataFrame({"id": range(rows), "name": [f"n{i}" for i in range(rows)],
                          "mixed": [i if i % 2 else f"s{i}" for i in range(rows)], "type": "T"})
    edges = pd.DataFrame({"s": range(rows - 1), "d": range(1, rows)})
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _count_scans(monkeypatch):
    calls = {"n": 0}
    real = fbd._object_column_holds_non_strings

    def spy(frame, column, dtype):
        calls["n"] += 1
        return real(frame, column, dtype)

    monkeypatch.setattr(fbd, "_object_column_holds_non_strings", spy)
    return calls


def test_second_read_of_the_same_frame_does_not_rescan(monkeypatch):
    g = _graph()
    calls = _count_scans(monkeypatch)
    first = fbd._read_node_dtypes(g, "pandas")
    scans = calls["n"]
    assert scans > 0 and "mixed" not in first and "name" in first  # the gate still decides
    again = fbd._read_node_dtypes(g, "pandas")
    assert again == first and calls["n"] == scans, "memo hit must not rescan columns"


def test_a_rebound_or_grown_frame_is_read_again(monkeypatch):
    g = _graph()
    calls = _count_scans(monkeypatch)
    fbd._read_node_dtypes(g, "pandas")
    scans = calls["n"]
    g2 = g.nodes(g._nodes.copy(), "id")  # new frame object, same shape
    fbd._read_node_dtypes(g2, "pandas")
    assert calls["n"] > scans, "a different frame object is a memo miss"
    scans = calls["n"]
    g._nodes.drop(g._nodes.index[-1], inplace=True)  # same object, length changed
    fbd._read_node_dtypes(g, "pandas")
    assert calls["n"] > scans, "a changed fingerprint is a memo miss"


def test_engines_have_separate_entries_and_clear_caches_empties_the_memo(monkeypatch):
    pytest.importorskip("polars")
    g = _graph()
    calls = _count_scans(monkeypatch)
    fbd._read_node_dtypes(g, "pandas")
    fbd._read_node_dtypes(g, "polars")
    assert len(memo._NODE_DTYPES_MEMO) == 2
    gfql_clear_caches()
    assert len(memo._NODE_DTYPES_MEMO) == 0
    before = calls["n"]
    fbd._read_node_dtypes(g, "pandas")
    assert calls["n"] > before


def test_same_shape_in_place_object_mutation_and_recovery():
    """Same-shape in-place mutation of an object column from all-strings to mixed
    string/int keeps (id, shape, columns), so rebinding the same object stays stale
    until a fresh copy is bound or gfql_clear_caches() is called."""
    nodes = pd.DataFrame({
        "id": range(10),
        "name": pd.Series([f"n{i}" for i in range(10)], dtype=object),
    })
    g = graphistry.nodes(nodes, "id")
    first = fbd._read_node_dtypes(g, "pandas")
    assert "name" in first

    g._nodes.loc[0, "name"] = 42  # same-shape in-place mutation: all-strings -> mixed

    # Negative: same object (even rebound) hits the memo and keeps stale verdict
    rebound_same = g.nodes(g._nodes, "id")
    assert "name" in fbd._read_node_dtypes(g, "pandas")
    assert "name" in fbd._read_node_dtypes(rebound_same, "pandas")

    # Recovery 1: binding a fresh copy misses the memo and rescans
    rebound_copy = g.nodes(g._nodes.copy(), "id")
    assert "name" not in fbd._read_node_dtypes(rebound_copy, "pandas")

    # Recovery 2: gfql_clear_caches() flushes the memo so the mutated frame rescans
    gfql_clear_caches()
    assert "name" not in fbd._read_node_dtypes(g, "pandas")


def test_string_queries_hit_the_memo_end_to_end(monkeypatch):
    g = _graph()
    calls = _count_scans(monkeypatch)
    q = "MATCH (a {id: 3}) RETURN a.name AS name"
    first = g.gfql(q, engine="pandas")
    scans = calls["n"]
    assert scans > 0
    second = g.gfql(q, engine="pandas")
    assert calls["n"] == scans
    assert first._nodes["name"].tolist() == second._nodes["name"].tolist() == ["n3"]


@pytest.mark.parametrize("engine", ["polars", "polars-gpu"])
def test_lazy_polars_dtype_read_uses_schema_without_materializing(tmp_path, engine):
    pl = pytest.importorskip("polars")
    path = tmp_path / "nodes.parquet"
    pl.DataFrame({"id": [1, 2], "name": ["a", "b"]}).write_parquet(path)
    graph = graphistry.nodes(pl.scan_parquet(path), "id")
    schema_reads = []
    from unittest.mock import patch

    original_schema = pl.LazyFrame.collect_schema

    def schema_spy(frame):
        schema_reads.append(frame)
        return original_schema(frame)

    def unexpected_collect(*args, **kwargs):
        pytest.fail("Polars dtype inspection must not materialize a LazyFrame")

    with patch.object(pl.LazyFrame, "collect_schema", schema_spy), patch.object(
        pl.LazyFrame, "collect", unexpected_collect,
    ):
        dtypes = fbd._read_node_dtypes(graph, engine)
    assert dtypes["id"] == pl.Int64
    assert dtypes["name"] == pl.String
    assert schema_reads == [graph._nodes]


@pytest.mark.parametrize("engine", ["polars", "polars-gpu"])
def test_node_only_lazy_chain_does_not_collect_unused_edges(tmp_path, engine):
    pl = pytest.importorskip("polars")
    from unittest.mock import patch
    from graphistry.compute.ast import n
    from graphistry.compute.gfql import lazy

    if engine == "polars-gpu":
        pytest.importorskip("cudf_polars")
    nodes_path = tmp_path / "nodes.parquet"
    edges_path = tmp_path / "edges.parquet"
    pl.DataFrame({"id": [1, 2], "name": ["a", "b"]}).write_parquet(nodes_path)
    pl.DataFrame({"src": [1], "dst": [2]}).write_parquet(edges_path)
    graph = graphistry.nodes(pl.scan_parquet(nodes_path), "id").edges(
        pl.scan_parquet(edges_path), "src", "dst",
    )
    calls = []
    original_collect = lazy.collect

    def collect_spy(frame, **kwargs):
        calls.append(frame)
        return original_collect(frame, **kwargs)

    def unexpected_cpu_collect(*args, **kwargs):
        pytest.fail("lazy chain inputs must use the active collection target")

    with patch.object(lazy, "collect", collect_spy), patch.object(
        lazy, "collect_cpu", unexpected_cpu_collect,
    ):
        result = graph.chain([n({"id": 1})], engine=engine)

    assert result._nodes["id"].to_list() == [1]
    # polars-gpu filters the collected node frame with a second GPU collect.
    assert len(calls) == (2 if engine == "polars-gpu" else 1) and calls[0] is graph._nodes
    assert isinstance(result._edges, pl.LazyFrame)


@pytest.mark.parametrize("engine", ["polars", "polars-gpu"])
@pytest.mark.parametrize("edge_type", ["FOLLOWS", "MISSING"])
@pytest.mark.parametrize("direction", ["forward", "reverse"])
@pytest.mark.route_engaged("cypher-fast")
def test_lazy_seeded_cypher_projection_collect_bound_and_matches_eager(
    tmp_path, engine, edge_type, direction,
):
    pl = pytest.importorskip("polars")
    from polars.testing import assert_frame_equal
    from unittest.mock import patch

    if engine == "polars-gpu":
        pytest.importorskip("cudf_polars")
    nodes = pl.DataFrame({
        "id": [0, 1, 2, 3, 4, 5],
        "name": ["a", "b", "c", "d", "e", "f"],
        "__gfql_seeded_lazy_from__": [10, 11, 12, 13, 14, 15],
    })
    edges = pl.DataFrame({
        "src": [0, 0, 0, 1, 2, 3, None],
        "dst": [1, 2, 2, 2, 3, 0, 1],
        "edge_type": ["FOLLOWS", "FOLLOWS", "FOLLOWS", "FOLLOWS", "LIKES", "FOLLOWS", "FOLLOWS"],
        "__gfql_seeded_lazy_from__": [20, 21, 22, 23, 24, 25, 26],
    })
    node_path = tmp_path / "seed-nodes.parquet"
    edge_path = tmp_path / "seed-edges.parquet"
    nodes.write_parquet(node_path)
    edges.write_parquet(edge_path)
    eager = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    lazy_graph = graphistry.nodes(pl.scan_parquet(node_path), "id").edges(
        pl.scan_parquet(edge_path), "src", "dst",
    )
    pandas_eager = graphistry.nodes(nodes.to_pandas(), "id").edges(
        edges.to_pandas(), "src", "dst",
    )
    pattern = (
        "MATCH (a)-[e {edge_type: 'FOLLOWS'}]->(b) "
        if direction == "forward"
        else "MATCH (a)<-[e {edge_type: 'FOLLOWS'}]-(b) "
    )
    query = (
        pattern + "WHERE a.id IN [0, 1] "
        "RETURN a.id AS src_id, b.id AS dst_id "
        "ORDER BY src_id, dst_id LIMIT 10000"
    )
    query = query.replace("FOLLOWS", edge_type)
    _expected_pandas = pandas_eager.gfql(query, engine="pandas")
    expected = eager.gfql(query, engine="polars")
    import graphistry.compute.gfql_fast_paths as gfql_fast_paths

    calls = []
    original_collect = pl.LazyFrame.collect

    def collect_spy(frame, *args, **kwargs):
        result = original_collect(frame, *args, **kwargs)
        calls.append(result.height)
        return result

    with patch.object(pl.LazyFrame, "collect", collect_spy):
        with patch.object(gfql_fast_paths, "execute_seeded_lazy_single_hop", return_value=None):
            _baseline = lazy_graph.gfql(query, engine=engine)
        baseline_heights = list(calls)
        calls.clear()
        actual = lazy_graph.gfql(query, engine=engine)

    baseline_full = sum(height in {nodes.height, edges.height} for height in baseline_heights)
    candidate_full = sum(height in {nodes.height, edges.height} for height in calls)
    assert len(calls) <= len(baseline_heights)
    if engine == "polars":
        assert candidate_full < baseline_full
        assert max(calls, default=0) < min(nodes.height, edges.height)
    else:
        # The seeded lazy route serves engine="polars" only, so polars-gpu does the full collects of the baseline.
        assert candidate_full == baseline_full
    assert_frame_equal(
        actual._nodes.sort(["src_id", "dst_id"]),
        expected._nodes.sort(["src_id", "dst_id"]),
    )
    assert actual._nodes.sort(["src_id", "dst_id"]).rows() == sorted(
        _expected_pandas._nodes[["src_id", "dst_id"]].itertuples(index=False, name=None)
    )
    assert isinstance(actual._edges, pl.DataFrame) and actual._edges.height == 0


def test_lazy_seeded_one_hop_admission_boundaries():
    from graphistry.compute.ast import ASTEdge, ASTNode
    from graphistry.compute.gfql.lazy.engine.polars.chain_specializations.seeded_lazy import (
        execute_seeded_lazy_single_hop,
    )
    pl = pytest.importorskip("polars")

    nodes = pl.DataFrame({"id": [0, 1], "kind": ["A", "B"]})
    edges = pl.DataFrame({"src": [0], "dst": [1], "edge_type": ["T"]})
    n0 = ASTNode(filter_dict={"id": 0})
    e1 = ASTEdge(direction="forward")
    n2 = ASTNode()
    select_items = [
        ("seed", "seed", "id"), ("edge_type", "edge", "edge_type"), ("target", "dst", "id"),
    ]
    assert execute_seeded_lazy_single_hop(
        nodes.lazy(), edges.lazy(), n0, e1, n2, select_items, "src", "dst", "id",
    ) is not None

    e1.direction = "undirected"
    n0.query = "id > 0"
    e1.source_node_match = {"kind": "A"}
    n0.filter_dict = {"missing": 0}
    n2.filter_dict = {"missing": 0}
    e1.edge_match = {"missing": "T"}
    assert execute_seeded_lazy_single_hop(
        nodes.lazy(), edges.lazy(), n0, e1, n2, select_items, "src", "dst", "id",
    ) is None

    e1.direction, n0.query, e1.source_node_match = "forward", None, None
    n0.filter_dict, n2.filter_dict, e1.edge_match = {"id": 0}, None, None
    for bad_items in (
        [("value", "bad", "id")], [("value", "edge", "src")], [("value", "dst", "missing")],
    ):
        assert execute_seeded_lazy_single_hop(
            nodes.lazy(), edges.lazy(), n0, e1, n2, bad_items, "src", "dst", "id",
        ) is None

    missing_nodes = pl.DataFrame({"other": [0, 1]})
    assert execute_seeded_lazy_single_hop(
        missing_nodes.lazy(), edges.lazy(), n0, e1, n2, select_items, "src", "dst", "id",
    ) is None
    dtype_nodes = pl.DataFrame({"id": pl.Series([0, 1], dtype=pl.Int32)})
    dtype_edges = pl.DataFrame({"src": pl.Series([0], dtype=pl.Int64), "dst": pl.Series([1], dtype=pl.Int64)})
    assert execute_seeded_lazy_single_hop(
        dtype_nodes.lazy(), dtype_edges.lazy(), n0, e1, n2, select_items, "src", "dst", "id",
    ) is None

    missing = ASTNode(filter_dict={"id": 5})
    result = execute_seeded_lazy_single_hop(
        nodes.lazy(), edges.lazy(), missing, e1, n2, select_items, "src", "dst", "id",
    )
    assert result is not None and result[0].height == 0
    nullable_nodes = pl.DataFrame({"id": [0, None], "kind": ["A", "B"]})
    null_seed = ASTNode(filter_dict={"id": None})
    result = execute_seeded_lazy_single_hop(
        nullable_nodes.lazy(), edges.lazy(), null_seed, e1, n2, select_items, "src", "dst", "id",
    )
    assert result is not None and result[0].height == 0


@pytest.mark.parametrize("engine", ["pandas", "cudf"])
def test_lazy_polars_scan_honors_non_polars_requested_engine(tmp_path, engine):
    pl = pytest.importorskip("polars")
    if engine == "cudf":
        pytest.importorskip("cudf")
    import graphistry

    nodes = pl.DataFrame({"id": [0, 1, 2]})
    edges = pl.DataFrame({"src": [0, 1], "dst": [1, 2]})
    node_path = tmp_path / "nodes.parquet"
    edge_path = tmp_path / "edges.parquet"
    nodes.write_parquet(node_path)
    edges.write_parquet(edge_path)
    graph = graphistry.nodes(pl.scan_parquet(node_path), "id").edges(
        pl.scan_parquet(edge_path), "src", "dst"
    )
    result = graph.gfql(
        "MATCH (a {id: 0})-[e]->(b) RETURN a.id AS s, b.id AS d",
        engine=engine,
        language="cypher",
    )
    if engine == "cudf":
        import cudf
        assert isinstance(result._nodes, cudf.DataFrame)
        assert isinstance(result._edges, cudf.DataFrame)
    else:
        assert isinstance(result._nodes, pd.DataFrame)
        assert isinstance(result._edges, pd.DataFrame)
    result_nodes = result._nodes.to_pandas() if engine == "cudf" else result._nodes
    assert result_nodes.to_dict("records") == [{"s": 0, "d": 1}]


def test_lazy_filter_by_ids_uses_semi_join_above_threshold(monkeypatch):
    pl = pytest.importorskip("polars")
    import graphistry.compute.gfql.lazy.engine.polars.hop_parquet as hop_parquet
    from graphistry.compute.gfql.lazy.engine.polars.chain_specializations.seeded_lazy import (
        filter_lazy_by_ids,
    )

    ids = pl.Series("id", [1, 2, 3])
    monkeypatch.setattr(hop_parquet, "_MAX_PREDICATE_IDS", 1)
    filtered = filter_lazy_by_ids(
        pl.LazyFrame({"id": [1, 2, 3, 4], "value": ["a", "b", "c", "d"]}),
        "id",
        ids,
    )
    assert filtered.collect().to_dicts() == [
        {"id": 1, "value": "a"},
        {"id": 2, "value": "b"},
        {"id": 3, "value": "c"},
    ]


def test_lazy_seeded_empty_result_preserves_edge_schema(tmp_path):
    pl = pytest.importorskip("polars")
    from graphistry.compute.gfql.cypher.lowering import compile_cypher_query
    from graphistry.compute.gfql.cypher.parser import parse_cypher
    from graphistry.compute.gfql_fast_paths import execute_seeded_lazy_single_hop

    nodes = pl.DataFrame({"id": [0, 1], "kind": ["seed", "missing"]})
    edges = pl.DataFrame({"src": [0], "dst": [1], "edge_type": ["T"]})
    node_path = tmp_path / "nodes.parquet"
    edge_path = tmp_path / "edges.parquet"
    nodes.write_parquet(node_path)
    edges.write_parquet(edge_path)
    graph = graphistry.nodes(pl.scan_parquet(node_path), "id").edges(
        pl.scan_parquet(edge_path), "src", "dst"
    )
    compiled = compile_cypher_query(
        parse_cypher(
            "MATCH (a {id: 0})-[e {edge_type: 'T'}]->(b {kind: 'absent'}) "
            "RETURN a.id AS s, b.id AS d"
        )
    )
    n0, e1, n2, _, _ = compiled.chain.chain
    nodes_result, edges_result = execute_seeded_lazy_single_hop(
        graph, n0, e1, n2,
        [("s", "seed", "id"), ("edge_kind", "edge", "edge_type"), ("d", "dst", "id")],
        "src", "dst", "id",
    )
    assert nodes_result.height == 0
    expected_node_schema = pl.DataFrame(
        schema={"s": pl.Int64, "edge_kind": pl.String, "d": pl.Int64}
    ).schema
    assert nodes_result.schema == expected_node_schema
    expected_edge_schema = pl.DataFrame(
        schema={"e": pl.Boolean, **dict(edges.schema)}
    ).schema
    assert edges_result.height == 0
    assert edges_result.schema == expected_edge_schema


def test_lazy_seeded_route_is_repeat_run_deterministic(tmp_path):
    pl = pytest.importorskip("polars")
    import graphistry

    nodes = pl.DataFrame({"id": list(range(100))})
    edges = pl.DataFrame({
        "src": [value % 8 for value in range(400)],
        "dst": [(value * 7 + 1) % 100 for value in range(400)],
    })
    node_path = tmp_path / "nodes.parquet"
    edge_path = tmp_path / "edges.parquet"
    nodes.write_parquet(node_path)
    edges.write_parquet(edge_path)
    graph = graphistry.nodes(pl.scan_parquet(node_path), "id").edges(
        pl.scan_parquet(edge_path), "src", "dst"
    )
    query = "MATCH (a)-[e]->(b) WHERE a.id IN [0, 1] RETURN a.id AS s, b.id AS d"
    runs = [graph.gfql(query, engine="polars")._nodes.rows() for _ in range(5)]
    limited = [graph.gfql(query + " LIMIT 5", engine="polars")._nodes.rows() for _ in range(5)]
    assert runs == [runs[0]] * 5
    assert limited == [limited[0]] * 5


def _shape_case(case):
    import polars as pl

    if case == "basic":
        nodes, edges = pl.DataFrame({"id": [0, 1, 2]}), pl.DataFrame({"src": [0, 1], "dst": [1, 2]})
        query = "MATCH (a)-[e]->(b) WHERE a.id IN [0, 1] RETURN a.id AS s, b.id AS d"
    elif case == "all-properties":
        nodes = pl.DataFrame({"id": [0, 1, 2], "name": ["a", "b", "c"]})
        edges = pl.DataFrame({"src": [0, 1], "dst": [1, 2], "kind": ["K", "L"]})
        query = "MATCH (a)-[e]->(b) WHERE a.id IN [0] RETURN a.name AS an, e.kind AS ek, b.name AS bn"
    elif case == "dst-filter":
        nodes, edges = pl.DataFrame({"id": [0, 1, 2]}), pl.DataFrame({"src": [0, 0], "dst": [1, 2]})
        query = "MATCH (a)-[e]->(b {id: 2}) WHERE a.id IN [0] RETURN a.id AS s, b.id AS d"
    elif case == "suffix":
        nodes, edges = pl.DataFrame({"id": [0, 1, 2]}), pl.DataFrame({"src": [0, 0, 1], "dst": [1, 2, 2]})
        query = "MATCH (a)-[e]->(b) WHERE a.id IN [0, 1] RETURN DISTINCT a.id AS s, b.id AS d ORDER BY s, d SKIP 1 LIMIT 2"
    elif case == "self-loop":
        nodes, edges = pl.DataFrame({"id": [0, 1]}), pl.DataFrame({"src": [0], "dst": [0]})
        query = "MATCH (a)-[e]->(b) WHERE a.id IN [0] RETURN a.id AS s, b.id AS d"
    elif case == "parallel":
        nodes, edges = pl.DataFrame({"id": [0, 1]}), pl.DataFrame({"src": [0, 0], "dst": [1, 1]})
        query = "MATCH (a)-[e]->(b) WHERE a.id IN [0] RETURN a.id AS s, b.id AS d"
    elif case == "string":
        nodes = pl.DataFrame({"id": ["a", "b", "c"]})
        edges = pl.DataFrame({"src": ["a", "b"], "dst": ["b", "c"]})
        query = "MATCH (a)-[e]->(b) WHERE a.id IN ['a'] RETURN a.id AS s, b.id AS d"
    elif case == "null-endpoints":
        nodes, edges = pl.DataFrame({"id": [0, 1]}), pl.DataFrame({"src": [0, None], "dst": [None, 1]})
        query = "MATCH (a)-[e]->(b) WHERE a.id IN [0] RETURN a.id AS s, b.id AS d"
    elif case == "dtype-mismatch":
        nodes = pl.DataFrame({"id": pl.Series([0, 1], dtype=pl.Int32)})
        edges = pl.DataFrame({"src": pl.Series([0, 1], dtype=pl.Int64), "dst": pl.Series([1, 0], dtype=pl.Int64)})
        query = "MATCH (a)-[e]->(b) WHERE a.id IN [0] RETURN a.id AS s, b.id AS d"
    else:
        nodes, edges = pl.DataFrame({"id": [0, 1]}), pl.DataFrame({"src": [0], "dst": [1]})
        query = "MATCH (a)-[e]->(b) RETURN a.id AS s, b.id AS d"
    return nodes, edges, query


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize(
    "case",
    ["basic", "all-properties", "dst-filter", "suffix", "self-loop", "parallel", "string", "null-endpoints", "dtype-mismatch", "unseeded"],
)
def test_lazy_seeded_projection_shape_matrix(tmp_path, case):
    pl = pytest.importorskip("polars")
    import graphistry
    import graphistry.compute.gfql_fast_paths as gfql_fast_paths
    from unittest.mock import patch

    nodes, edges, query = _shape_case(case)
    node_path = tmp_path / "nodes.parquet"
    edge_path = tmp_path / "edges.parquet"
    nodes.write_parquet(node_path)
    edges.write_parquet(edge_path)
    graph = graphistry.nodes(pl.scan_parquet(node_path), "id").edges(
        pl.scan_parquet(edge_path), "src", "dst"
    )
    real_route = gfql_fast_paths.execute_seeded_lazy_single_hop
    route_calls = []

    def route_spy(*args, **kwargs):
        route_calls.append(True)
        return real_route(*args, **kwargs)

    with patch.object(gfql_fast_paths, "execute_seeded_lazy_single_hop", route_spy):
        result = graph.gfql(query, engine="polars", language="cypher")
    expected_frame = graphistry.nodes(nodes.to_pandas(), "id").edges(
        edges.to_pandas(), "src", "dst"
    ).gfql(query, engine="pandas", language="cypher")._nodes
    assert result._nodes.to_pandas().to_dict("records") == expected_frame.to_dict("records")
    assert route_calls == [] if case == "unseeded" else route_calls == [True]

@pytest.mark.parametrize("engine", ["polars", "polars-gpu"])
@pytest.mark.parametrize("edge_type", ["FOLLOWS", "MISSING"])
@pytest.mark.parametrize("direction", ["forward", "reverse"])
@pytest.mark.parametrize("duplicate_seed", [False, True])
def test_lazy_seeded_cypher_projection_matches_general_path_when_route_declines(
    tmp_path: Path, engine: str, edge_type: str, direction: str, duplicate_seed: bool,
) -> None:
    pl = pytest.importorskip("polars")
    from polars.testing import assert_frame_equal
    if engine == "polars-gpu":
        pytest.importorskip("cudf_polars")
    nodes = pl.DataFrame({
        "id": [0, 1, 2, 3],
        "name": ["a", "b", "c", "d"],
        "__gfql_seeded_lazy_from__": [10, 11, 12, 13],
    })
    edges = pl.DataFrame({
        "src": [0, 0, 0, 1, 2, 3, None],
        "dst": [1, 2, 2, 2, 3, 0, 1],
        "edge_type": ["FOLLOWS", "FOLLOWS", "FOLLOWS", "FOLLOWS", "LIKES", "FOLLOWS", "FOLLOWS"],
        "__gfql_seeded_lazy_from__": [20, 21, 22, 23, 24, 25, 26],
    })
    if duplicate_seed:
        nodes = pl.concat([nodes, nodes.filter(pl.col("id") == 0)])
    node_path = tmp_path / "seed-nodes.parquet"
    edge_path = tmp_path / "seed-edges.parquet"
    nodes.write_parquet(node_path)
    edges.write_parquet(edge_path)
    eager = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    lazy_graph = graphistry.nodes(pl.scan_parquet(node_path), "id").edges(
        pl.scan_parquet(edge_path), "src", "dst",
    )
    pattern = (
        "MATCH (a)-[e {edge_type: 'FOLLOWS'}]->(b) "
        if direction == "forward"
        else "MATCH (a)<-[e {edge_type: 'FOLLOWS'}]-(b) "
    )
    query = (
        pattern + "WHERE a.id IN [0, 1] "
        "RETURN a.id AS src_id, b.id AS dst_id "
        "ORDER BY src_id, dst_id LIMIT 10000"
    )
    query = query.replace("FOLLOWS", edge_type)
    expected = eager.gfql(query, engine="polars")
    import graphistry.compute.gfql_fast_paths as gfql_fast_paths
    from unittest.mock import patch

    with patch.object(gfql_fast_paths, "execute_seeded_lazy_single_hop", return_value=None):
        actual = lazy_graph.gfql(query, engine=engine)
    assert_frame_equal(
        actual._nodes.sort(["src_id", "dst_id"]),
        expected._nodes.sort(["src_id", "dst_id"]),
    )
    assert isinstance(actual._edges, pl.DataFrame) and actual._edges.height == 0
def _two_hop_graph(tmp_path, *, duplicate_seed=False, self_loop=False, missing_outgoing=False):
    pl = pytest.importorskip("polars")
    nodes = pl.DataFrame({"id": list(range(6)), "kind": ["A", "B", "C", "D", "E", "F"]})
    edges = pl.DataFrame({
        "src": [0, 1, 2, 0, 1, 3],
        "dst": [1, 2, 3, 4, 3, 4],
        "edge_type": ["T"] * 6,
    })
    if self_loop:
        edges = pl.concat([edges, pl.DataFrame({"src": [1], "dst": [1], "edge_type": ["T"]})])
    if missing_outgoing:
        edges = pl.DataFrame({"src": [0], "dst": [1], "edge_type": ["T"]})
    if duplicate_seed:
        nodes = pl.concat([nodes, nodes.filter(pl.col("id") == 0)])
    node_path = tmp_path / "two-hop-nodes.parquet"
    edge_path = tmp_path / "two-hop-edges.parquet"
    nodes.write_parquet(node_path)
    edges.write_parquet(edge_path)
    return nodes, edges, pl.scan_parquet(node_path), pl.scan_parquet(edge_path)


@pytest.mark.parametrize("direction", ["forward", "reverse"])
@pytest.mark.parametrize("spelling", ["edge-map", "where"])
@pytest.mark.route_engaged("cypher-fast")
def test_lazy_seeded_two_hop_matches_eager(tmp_path, direction, spelling):
    pytest.importorskip("polars")
    import graphistry
    from graphistry.tests.compute.gfql.engagement import fast_path_decisions

    nodes, edges, node_scan, edge_scan = _two_hop_graph(tmp_path)
    pattern = (
        "MATCH (a)-[e1]->(b)-[e2]->(c) "
        if direction == "forward"
        else "MATCH (a)<-[e1]-(b)<-[e2]-(c) "
    )
    if spelling == "edge-map":
        query = pattern.replace("[e1]", "[e1 {edge_type: 'T'}]").replace(
            "[e2]", "[e2 {edge_type: 'T'}]"
        )
        query += "WHERE a.id IN [0, 1] "
    else:
        query = pattern + "WHERE a.id IN [0, 1] AND e1.edge_type = 'T' AND e2.edge_type = 'T' "
    query += "RETURN DISTINCT c.id AS target_id ORDER BY target_id LIMIT 1000"
    lazy_graph = graphistry.nodes(node_scan, "id").edges(edge_scan, "src", "dst")
    expected = graphistry.nodes(nodes, "id").edges(edges, "src", "dst").gfql(
        query, engine="polars"
    )._nodes
    actual = lazy_graph.gfql(query, engine="polars")._nodes
    assert actual.rows() == expected.rows()
    expected_pandas = graphistry.nodes(nodes.to_pandas(), "id").edges(
        edges.to_pandas(), "src", "dst"
    ).gfql(query, engine="pandas")._nodes
    assert actual.rows() == sorted(expected_pandas.itertuples(index=False, name=None))
    if spelling == "edge-map":
        seen = fast_path_decisions(lazy_graph, query, engine="polars")
        assert seen.get("seeded_lazy_two_hop") is True
    else:
        seen = fast_path_decisions(lazy_graph, query, engine="polars")
        assert seen.get("seeded_lazy_two_hop") is True


@pytest.mark.parametrize("suffix", ["", " ORDER BY target_id", " LIMIT 100", " ORDER BY target_id LIMIT 2"])
@pytest.mark.route_engaged("cypher-fast")
def test_lazy_seeded_two_hop_where_suffixes_bounded_collects(
    tmp_path, monkeypatch, suffix,
):
    pytest.importorskip("polars")
    import graphistry
    import graphistry.compute.gfql.lazy.engine.polars.chain_specializations.seeded_lazy as seeded_lazy
    from graphistry.tests.compute.gfql.engagement import fast_path_decisions
    from unittest.mock import patch

    nodes, edges, node_scan, edge_scan = _two_hop_graph(tmp_path)
    graph = graphistry.nodes(node_scan, "id").edges(edge_scan, "src", "dst")
    query = (
        "MATCH (a)-[e1]->(b)-[e2]->(c) WHERE a.id IN [0, 1] "
        "AND e1.edge_type = 'T' AND e2.edge_type = 'T' "
        "RETURN DISTINCT c.id AS target_id" + suffix
    )
    expected = graphistry.nodes(nodes.to_pandas(), "id").edges(
        edges.to_pandas(), "src", "dst"
    ).gfql(query, engine="pandas")._nodes
    seen = fast_path_decisions(graph, query, engine="polars")
    assert seen.get("seeded_lazy_two_hop") is True

    calls = []
    original_helper_collect = seeded_lazy._collect

    def helper_collect_spy(frame, *args, **kwargs):
        result = original_helper_collect(frame, *args, **kwargs)
        calls.append(result.height)
        return result

    with patch.object(seeded_lazy, "_collect", helper_collect_spy):
        actual = graph.gfql(query, engine="polars")._nodes
    assert len(calls) == 5
    assert max(calls) < min(nodes.height, edges.height)
    assert _normalized_two_hop_rows(actual) == _normalized_two_hop_rows(expected)

    monkeypatch.setenv("GFQL_ROUTES_OFF", "cypher-fast")
    fallback_seen = fast_path_decisions(graph, query, engine="polars")
    fallback = graph.gfql(query, engine="polars")._nodes
    assert "seeded_lazy_two_hop" not in fallback_seen
    assert _normalized_two_hop_rows(fallback) == _normalized_two_hop_rows(expected)


def test_lazy_seeded_two_hop_short_where_gpu_bypass(tmp_path, monkeypatch):
    pytest.importorskip("polars")
    import graphistry
    from types import SimpleNamespace
    from graphistry.compute.gfql.cypher.lowering import compile_cypher_query
    from graphistry.compute.gfql.cypher.parser import parse_cypher
    from graphistry.compute.gfql.lazy.engine.polars.chain_specializations.seeded_lazy import (
        try_execute_seeded_lazy_two_hop,
    )

    pytest.importorskip("cudf_polars")
    nodes, edges, node_scan, edge_scan = _two_hop_graph(tmp_path)
    graph = graphistry.nodes(node_scan, "id").edges(edge_scan, "src", "dst")
    query = (
        "MATCH (a)-[e1]->(b)-[e2]->(c) WHERE a.id IN [0, 1] "
        "AND e1.edge_type = 'T' AND e2.edge_type = 'T' "
        "RETURN DISTINCT c.id AS target_id"
    )
    compiled = compile_cypher_query(parse_cypher(query))
    assert len(compiled.chain.chain) == 4
    assert try_execute_seeded_lazy_two_hop(
        graph, compiled, SimpleNamespace(route="row_pipeline"), engine="polars-gpu",
        policy=None, context=SimpleNamespace(), start_nodes=None,
    ) is None
    expected = graphistry.nodes(nodes.to_pandas(), "id").edges(
        edges.to_pandas(), "src", "dst"
    ).gfql(query, engine="pandas")._nodes
    default_gpu = graph.gfql(query, engine="polars-gpu")._nodes
    assert _normalized_two_hop_rows(default_gpu) == _normalized_two_hop_rows(expected)

    monkeypatch.setenv("GFQL_ROUTES_OFF", "cypher-fast")
    forced_off = graph.gfql(query, engine="polars-gpu")._nodes
    assert _normalized_two_hop_rows(forced_off) == _normalized_two_hop_rows(
        expected
    )


@pytest.mark.route_engaged("cypher-fast")
def test_lazy_seeded_two_hop_configured_destination_and_attach_columns(tmp_path):
    pytest.importorskip("polars")
    pl = pytest.importorskip("polars")
    import graphistry
    from types import SimpleNamespace
    from graphistry.compute.gfql.cypher.lowering import compile_cypher_query
    from graphistry.compute.gfql.cypher.parser import parse_cypher
    from graphistry.compute.gfql.lazy.engine.polars.chain_specializations.seeded_lazy import (
        try_execute_seeded_lazy_two_hop,
    )
    from graphistry.tests.compute.gfql.engagement import fast_path_decisions

    nodes = pl.DataFrame({"id": [0, 1, 2, 3], "kind": ["A", "M", "X", "Y"]})
    edges = pl.DataFrame({
        "eid": [10, 11, 12],
        "src": [0, 1, 1],
        "target": [1, 2, 3],
        "edge_type": ["T", "T", "T"],
    })
    node_path, edge_path = tmp_path / "dest-nodes.parquet", tmp_path / "dest-edges.parquet"
    nodes.write_parquet(node_path)
    edges.write_parquet(edge_path)
    graph = graphistry.nodes(pl.scan_parquet(node_path), "id").edges(
        pl.scan_parquet(edge_path), "src", "target", edge="eid"
    )
    query = (
        "MATCH (a)-[e1 {edge_type: 'T'}]->(b)-[e2 {edge_type: 'T'}]->(c) "
        "WHERE a.id IN [0] RETURN DISTINCT c.id AS target_id "
        "ORDER BY target_id LIMIT 100"
    )
    seen = fast_path_decisions(graph, query, engine="polars")
    assert seen.get("seeded_lazy_two_hop") is True
    actual = graph.gfql(query, engine="polars")._nodes
    assert _normalized_two_hop_rows(actual) == [(2,), (3,)]

    compiled = compile_cypher_query(parse_cypher(query))
    raw_rows = compiled.chain.chain[5]
    raw_rows.params["unsupported_attach_boundary"] = True
    assert try_execute_seeded_lazy_two_hop(
        graph, compiled, SimpleNamespace(route="row_pipeline"), engine="polars",
        policy=None, context=SimpleNamespace(), start_nodes=None,
    ) is None


@pytest.mark.parametrize("case", ["self-loop", "missing-intermediate", "missing-target", "duplicate-seed"])
def test_lazy_seeded_two_hop_edge_cases(tmp_path, case):
    pytest.importorskip("polars")
    import graphistry

    nodes, edges, node_scan, edge_scan = _two_hop_graph(
        tmp_path,
        duplicate_seed=case == "duplicate-seed",
        self_loop=case == "self-loop",
        missing_outgoing=case == "missing-intermediate",
    )
    if case == "missing-target":
        query = (
            "MATCH (a)-[e1 {edge_type: 'T'}]->(b)-[e2 {edge_type: 'T'}]->(c {kind: 'absent'}) "
            "WHERE a.id IN [0, 1] RETURN DISTINCT c.id AS target_id"
        )
    else:
        query = (
            "MATCH (a)-[e1 {edge_type: 'T'}]->(b)-[e2 {edge_type: 'T'}]->(c) "
            "WHERE a.id IN [0, 1] RETURN DISTINCT c.id AS target_id ORDER BY target_id LIMIT 1000"
        )
    lazy_graph = graphistry.nodes(node_scan, "id").edges(edge_scan, "src", "dst")
    expected = graphistry.nodes(nodes, "id").edges(edges, "src", "dst").gfql(
        query, engine="polars"
    )._nodes
    actual = lazy_graph.gfql(query, engine="polars")._nodes
    assert actual.rows() == expected.rows()


@pytest.mark.route_engaged("cypher-fast")
def test_lazy_seeded_two_hop_collects_only_small_frontiers(tmp_path):
    pl = pytest.importorskip("polars")
    import graphistry
    import graphistry.compute.gfql.lazy.engine.polars.chain_specializations.seeded_lazy as seeded_lazy
    from graphistry.tests.compute.gfql.engagement import fast_path_decisions
    from unittest.mock import patch

    nodes, edges, node_scan, edge_scan = _two_hop_graph(tmp_path)
    graph = graphistry.nodes(node_scan, "id").edges(edge_scan, "src", "dst")
    query = (
        "MATCH (a)-[e1 {edge_type: 'T'}]->(b)-[e2 {edge_type: 'T'}]->(c) "
        "WHERE a.id IN [0, 1] RETURN DISTINCT c.id AS target_id"
    )
    calls = []
    helper_active = {"active": False}
    all_heights = []
    original_collect = pl.LazyFrame.collect

    def collect_spy(frame, *args, **kwargs):
        if helper_active["active"]:
            return original_collect(frame, *args, **kwargs)
        result = original_collect(frame, *args, **kwargs)
        all_heights.append(result.height)
        return result

    def helper_collect_spy(frame, *args, **kwargs):
        helper_active["active"] = True
        try:
            result = original_collect(frame, *args, **kwargs)
            calls.append(result.height)
            return result
        finally:
            helper_active["active"] = False

    seen = fast_path_decisions(graph, query, engine="polars")
    assert seen.get("seeded_lazy_two_hop") is True
    with patch.object(pl.LazyFrame, "collect", collect_spy):
        with patch.object(seeded_lazy, "_collect", helper_collect_spy):
            actual = graph.gfql(query, engine="polars")._nodes
    assert len(calls) == 5
    assert max(all_heights, default=0) < min(nodes.height, edges.height)
    assert max(calls) < min(nodes.height, edges.height)
    assert actual.rows() == [(2,), (3,), (4,)]


def test_lazy_seeded_two_hop_uses_semi_join_above_threshold(tmp_path, monkeypatch):
    pytest.importorskip("polars")
    import graphistry
    import graphistry.compute.gfql.lazy.engine.polars.hop_parquet as hop_parquet
    from graphistry.compute.gfql.cypher.lowering import compile_cypher_query
    from graphistry.compute.gfql.cypher.parser import parse_cypher
    from graphistry.compute.gfql.lazy.engine.polars.chain_specializations.seeded_lazy import (
        execute_seeded_lazy_two_hop,
    )

    nodes, edges, node_scan, edge_scan = _two_hop_graph(tmp_path)
    graph = graphistry.nodes(node_scan, "id").edges(edge_scan, "src", "dst")
    monkeypatch.setattr(hop_parquet, "_MAX_PREDICATE_IDS", 1)
    compiled = compile_cypher_query(parse_cypher(
        "MATCH (a)-[e1 {edge_type: 'T'}]->(b)-[e2 {edge_type: 'T'}]->(c) "
        "WHERE a.id IN [0, 1] RETURN DISTINCT c.id AS target_id"
    ))
    base_ops = list(compiled.chain.chain)[:7]
    n0, e1, n1, e2, n2, _, select = base_ops
    result = execute_seeded_lazy_two_hop(
        graph, n0, e1, n1, e2, n2, [("target_id", "dst", "id")],
        "src", "dst", "id",
    )
    assert result is not None
    assert result[0].rows() == [(2,), (3,), (4,)]


def _random_two_hop_multigraph(seed: int, id_dtype: str):
    pl = pytest.importorskip("polars")
    import numpy as np

    rng = np.random.default_rng(seed)
    if id_dtype == "int64":
        ids = list(range(30)) + [None]
        dangling = 999
    else:
        ids = [f"node-{index}" for index in range(30)] + [None]
        dangling = "missing"
    sources = [int(value) for value in rng.integers(0, 30, 76)] + [0, 0, 2, None]
    destinations = [int(value) for value in rng.integers(0, 30, 76)] + [0, 0, 2, 1]
    sources[79] = dangling
    types = ["T" if index % 2 == 0 else "U" for index in range(80)]
    if id_dtype == "int64":
        edge_sources = sources
        edge_destinations = destinations
    else:
        edge_sources = [None if value is None else f"node-{value}" for value in sources]
        edge_destinations = [f"node-{value}" for value in destinations]
    nodes = pl.DataFrame({
        "id": pl.Series(ids, dtype=pl.Int64 if id_dtype == "int64" else pl.String),
        "kind": [f"kind-{index % 3}" for index in range(len(ids))],
    })
    edges = pl.DataFrame({
        "src": pl.Series(edge_sources, dtype=pl.Int64 if id_dtype == "int64" else pl.String),
        "dst": pl.Series(edge_destinations, dtype=pl.Int64 if id_dtype == "int64" else pl.String),
        "edge_type": types,
    })
    return nodes, edges


def _normalized_two_hop_rows(frame):
    pl = pytest.importorskip("polars")
    source = frame.to_dicts() if isinstance(frame, pl.DataFrame) else frame.to_dict("records")
    return sorted(
        tuple(None if value is None or (isinstance(value, float) and value != value) else value for value in row.values())
        for row in source
    )


@pytest.mark.parametrize("layout", ["multi", "single"])
@pytest.mark.parametrize("variant", [0, 1, 2, 3, 4, 5, 6, 7])
@pytest.mark.parametrize("id_dtype", ["int64", "string"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_randomized_lazy_two_hop_parity(tmp_path, seed, id_dtype, variant, layout):
    pl = pytest.importorskip("polars")
    nodes, edges = _random_two_hop_multigraph(seed, id_dtype)
    node_path = tmp_path / f"nodes-{seed}.parquet"
    node_path.mkdir(exist_ok=True)
    edge_dir = tmp_path / f"edges-{seed}"
    edge_dir.mkdir()
    if layout == "multi":
        nodes.write_parquet(node_path / "part.parquet")
        edges.head(40).write_parquet(edge_dir / "part-0.parquet")
        edges.tail(40).write_parquet(edge_dir / "part-1.parquet")
        node_source = pl.scan_parquet(node_path / "*.parquet")
        edge_source = pl.scan_parquet(edge_dir / "*.parquet")
    else:
        nodes.write_parquet(node_path / "single.parquet")
        edges.write_parquet(edge_dir / "single.parquet")
        node_source = pl.scan_parquet(node_path / "single.parquet")
        edge_source = pl.scan_parquet(edge_dir / "single.parquet")
    graph = graphistry.nodes(node_source, "id").edges(edge_source, "src", "dst")
    if id_dtype == "int64":
        membership, scalar = "[0, 1, 2]", 0
    else:
        membership, scalar = "['node-0', 'node-1', 'node-2']", "'node-0'"
    if variant == 0:
        query = (f"MATCH (a)-[e1 {{edge_type: 'T'}}]->(b)-[e2 {{edge_type: 'U'}}]->(c) "
                 f"WHERE a.id IN {membership} RETURN DISTINCT c.kind AS target")
    elif variant == 1:
        query = (f"MATCH (a)-[e1]->(b)-[e2]->(c) WHERE a.id = {scalar} "
                 "AND e1.edge_type = 'T' AND e2.edge_type = 'U' RETURN DISTINCT c.id AS target")
    elif variant == 2:
        query = (f"MATCH (a)-[e1 {{edge_type: 'T'}}]->(b {{kind: 'kind-1'}})-"
                 f"[e2 {{edge_type: 'T'}}]->(c) WHERE a.id IN {membership} "
                 "RETURN DISTINCT c.id AS target ORDER BY target")
    elif variant == 3:
        query = (f"MATCH (a)-[e1]->(b)-[e2]->(c) WHERE a.id IN {membership} "
                 "RETURN DISTINCT c.id AS target ORDER BY target LIMIT 7")
    elif variant == 4:
        query = (f"MATCH (a {{kind: 'kind-0'}})-[e1 {{edge_type: 'T'}}]->(b)-"
                 f"[e2 {{edge_type: 'U'}}]->(c) WHERE a.id IN {membership} "
                 "AND e1.edge_type = 'T' AND e2.edge_type = 'U' "
                 "RETURN DISTINCT c.id AS target ORDER BY target SKIP 1 LIMIT 8")
    elif variant == 5:
        query = (f"MATCH (a)-[e1 {{edge_type: 'T'}}]->(b)-[e2 {{edge_type: 'U'}}]->(c) "
                 f"WHERE a.id IN {membership} AND e1.edge_type = 'U' "
                 "RETURN DISTINCT c.id AS target ORDER BY target")
    elif variant == 6:
        query = (f"MATCH (c)<-[e2 {{edge_type: 'U'}}]-(b)<-[e1 {{edge_type: 'T'}}]-(a) "
                 f"WHERE a.id IN {membership} RETURN DISTINCT c.kind AS target ORDER BY target")
    else:
        query = (f"MATCH (a)-[e1]-(b)-[e2]-(c) WHERE a.id IN {membership} "
                 "AND e1.edge_type = 'T' AND e2.edge_type = 'U' "
                 "RETURN DISTINCT c.kind AS target ORDER BY target")
    pandas_graph = graphistry.nodes(nodes.to_pandas(), "id").edges(edges.to_pandas(), "src", "dst")
    from graphistry.tests.compute.gfql.polars_test_utils import run_status

    oracle_status = run_status(pandas_graph, query, "pandas")
    if oracle_status[0] != "ok":
        pytest.skip(f"pandas oracle fails on randomized multigraph: {oracle_status}")
    expected = pandas_graph.gfql(
        query, engine="pandas", language="cypher"
    )._nodes
    actual = graph.gfql(query, engine="polars", language="cypher")._nodes
    assert _normalized_two_hop_rows(actual) == _normalized_two_hop_rows(expected)
    from graphistry.tests.compute.gfql.routes.switch import routes_off

    with routes_off(["polars-seeded"]):
        fallback = graph.gfql(query, engine="polars", language="cypher")._nodes
    assert _normalized_two_hop_rows(fallback) == _normalized_two_hop_rows(actual)


@pytest.mark.route_engaged("polars-seeded", "cypher-fast")
def test_multi_file_lazy_two_hop_bounded_collects_and_semi_join(tmp_path, monkeypatch):
    pl = pytest.importorskip("polars")
    from unittest.mock import patch

    import graphistry.compute.gfql.lazy.engine.polars.hop_parquet as hop_parquet
    import graphistry.compute.gfql.lazy.engine.polars.chain_specializations.seeded_lazy as seeded_lazy
    from graphistry.tests.compute.gfql.engagement import fast_path_decisions

    nodes, edges, _, _ = _two_hop_graph(tmp_path)
    node_path = tmp_path / "multi-nodes.parquet"
    edge_dir = tmp_path / "multi-edges"
    edge_dir.mkdir()
    nodes.write_parquet(node_path)
    edges.head(4).write_parquet(edge_dir / "part-0.parquet")
    edges.tail(3).write_parquet(edge_dir / "part-1.parquet")
    graph = graphistry.nodes(pl.scan_parquet(node_path), "id").edges(
        pl.scan_parquet(edge_dir / "*.parquet"), "src", "dst"
    )
    query = ("MATCH (a)-[e1 {edge_type: 'T'}]->(b)-[e2 {edge_type: 'T'}]->(c) "
             "WHERE a.id IN [0, 1] RETURN DISTINCT c.id AS target_id")
    seen = fast_path_decisions(graph, query, engine="polars")
    assert seen.get("seeded_lazy_two_hop") is True

    calls = []
    collect_calls = []
    all_heights = []
    original_collect = pl.LazyFrame.collect
    original_helper_collect = seeded_lazy._collect

    def helper_collect_spy(frame):
        result = original_helper_collect(frame)
        collect_calls.append(result.height)
        return result

    def collect_spy(frame, *args, **kwargs):
        result = original_collect(frame, *args, **kwargs)
        all_heights.append(result.height)
        return result

    original_filter_ids = seeded_lazy.filter_lazy_by_ids

    def filter_ids_spy(frame, key, ids, **kwargs):
        result = original_filter_ids(frame, key, ids, **kwargs)
        calls.append(getattr(result, "height", None))
        return result

    monkeypatch.setattr(hop_parquet, "_MAX_PREDICATE_IDS", 1)
    with patch.object(pl.LazyFrame, "collect", collect_spy):
        with patch.object(seeded_lazy, "filter_lazy_by_ids", filter_ids_spy):
            with patch.object(seeded_lazy, "_collect", helper_collect_spy):
                actual = graph.gfql(query, engine="polars")._nodes
    assert len(calls) >= 1
    assert len(collect_calls) <= 5
    assert len(calls) <= 5
    assert max(height for height in all_heights if height is not None) < min(nodes.height, edges.height)
    assert sorted(actual.rows()) == [(2,), (3,), (4,)]


def test_lazy_seeded_two_hop_admission_declines_unsafe_edges():
    pl = pytest.importorskip("polars")
    from graphistry.compute.ast import ASTEdge
    from graphistry.compute.gfql.cypher.lowering import compile_cypher_query
    from graphistry.compute.gfql.cypher.parser import parse_cypher
    from graphistry.compute.gfql.lazy.engine.polars.chain_specializations.seeded_lazy import (
        _two_hop_edge_matches, _two_hop_pattern_ops, execute_seeded_lazy_two_hop,
    )

    compiled = compile_cypher_query(parse_cypher(
        "MATCH (a)-[e1 {edge_type: 'T'}]->(b)-[e2 {edge_type: 'T'}]->(c) "
        "WHERE a.id IN [0] RETURN DISTINCT c.id AS target_id"
    ))
    base_ops = list(compiled.chain.chain)[:7]
    n0, e1, n1, e2, n2, rows, _select = base_ops
    graph = graphistry.nodes(pl.DataFrame({"id": [0, 1]}), "id").edges(
        pl.DataFrame({"src": [0], "dst": [1], "edge_type": ["T"]}), "src", "dst"
    )
    assert _two_hop_edge_matches(rows, None, "e1", "e1") is None
    assert _two_hop_edge_matches(
        rows, "e1.kind = 'T' OR e2.kind = 'T'", "e1", "e2"
    ) is None
    assert execute_seeded_lazy_two_hop(
        graph, n0, e1, n1, e2, n2, [("target_id", "dst", "id")],
        "src", "dst", "id", e1_match={"edge_type": "F"}, e2_match={},
    ) is None
    reverse = ASTEdge(direction="reverse", edge_match={"edge_type": "T"}, name="e2")
    assert execute_seeded_lazy_two_hop(
        graph, n0, e1, n1, reverse, n2, [("target_id", "dst", "id")],
        "src", "dst", "id",
    ) is None
    assert _two_hop_pattern_ops(rows) is not None


def test_lazy_seeded_two_hop_execution_declines_schema_and_frontiers(tmp_path):
    from graphistry.compute.gfql.cypher.lowering import compile_cypher_query
    from graphistry.compute.gfql.cypher.parser import parse_cypher
    from graphistry.compute.gfql.lazy.engine.polars.chain_specializations.seeded_lazy import (
        execute_seeded_lazy_two_hop,
    )

    nodes, edges, node_scan, edge_scan = _two_hop_graph(tmp_path)
    graph = graphistry.nodes(node_scan, "id").edges(edge_scan, "src", "dst")
    compiled = compile_cypher_query(parse_cypher(
        "MATCH (a {id: 0})-[e1 {edge_type: 'T'}]->(b)-[e2 {edge_type: 'T'}]->(c) "
        "RETURN DISTINCT c.id AS target_id"
    ))
    n0, e1, n1, e2, n2 = list(compiled.chain.chain)[:5]
    select_items = [("target_id", "dst", "id")]
    eager_graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    assert execute_seeded_lazy_two_hop(
        eager_graph, n0, e1, n1, e2, n2, select_items, "src", "dst", "id",
    ) is None
    assert execute_seeded_lazy_two_hop(
        graph, n0, e1, n1, e2, n2, select_items, "src", "dst", "id",
    ) is not None
    n0.query = "id > 0"
    e1.source_node_match = {"kind": "A"}
    e2.destination_node_match = {"kind": "B"}
    e2.direction = "reverse"
    assert execute_seeded_lazy_two_hop(
        graph, n0, e1, n1, e2, n2, select_items, "src", "dst", "id",
    ) is None
    n0.query, e1.source_node_match = None, None
    e2.direction, e2.destination_node_match = "forward", None
    assert execute_seeded_lazy_two_hop(
        graph, n0, e1, n1, e2, n2, select_items, "src", "dst", "id",
        e1_match={"edge_type": "T"}, e2_match={"edge_type": "F"},
    ) is None
    n0._name = "src"
    e1._name = "src"
    assert execute_seeded_lazy_two_hop(
        graph, n0, e1, n1, e2, n2, select_items, "src", "dst", "id",
    ) is None
    assert execute_seeded_lazy_two_hop(
        graph, n0, e1, n1, e2, n2, [("value", "seed", "id")], "src", "dst", "id",
    ) is None


def test_try_execute_two_hop_admission_boundaries(tmp_path):
    from types import SimpleNamespace
    pl = pytest.importorskip("polars")
    from graphistry.compute.gfql.cypher.lowering import compile_cypher_query
    from graphistry.compute.gfql.cypher.parser import parse_cypher
    from graphistry.compute.gfql.lazy.engine.polars.chain_specializations.seeded_lazy import (
        try_execute_seeded_lazy_two_hop,
    )

    nodes, edges, node_scan, edge_scan = _two_hop_graph(tmp_path)
    graph = graphistry.nodes(node_scan, "id").edges(edge_scan, "src", "dst")
    compiled = compile_cypher_query(parse_cypher(
        "MATCH (a {id: 0})-[e1 {edge_type: 'T'}]->(b)-[e2 {edge_type: 'T'}]->(c) "
        "RETURN DISTINCT c.id AS target_id"
    ))
    eager_graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    plan = SimpleNamespace(route="row_pipeline")
    context = SimpleNamespace()
    eager_served = try_execute_seeded_lazy_two_hop(
        eager_graph, compiled, plan, engine="polars", policy=None,
        context=context, start_nodes=None,
    )
    lazy_served = try_execute_seeded_lazy_two_hop(
        graph, compiled, plan, engine="polars", policy=None,
        context=context, start_nodes=None,
    )
    assert eager_served is not None and lazy_served is not None
    assert isinstance(eager_served._nodes, pl.DataFrame)
    assert sorted(eager_served._nodes["target_id"].to_list()) == sorted(lazy_served._nodes["target_id"].to_list())
    assert try_execute_seeded_lazy_two_hop(
        eager_graph.gfql_index_all(engine="polars"), compiled, plan, engine="polars", policy=None,
        context=context, start_nodes=None,
    ) is None
    rows = compiled.chain.chain[5]
    for mutation_case in ("source", "prefilters", "non-dict", "suffix", "items", "unseeded", "edge-column"):
        compiled = compile_cypher_query(parse_cypher(
            "MATCH (a {id: 0})-[e1 {edge_type: 'T'}]->(b)-[e2 {edge_type: 'T'}]->(c) "
            "RETURN DISTINCT c.id AS target_id"
        ))
        rows = compiled.chain.chain[5]
        if mutation_case == "source":
            rows.params["source"] = "bad"
        elif mutation_case == "prefilters":
            rows.params["alias_prefilters"] = "bad"
        elif mutation_case == "non-dict":
            rows.params["binding_ops"][1] = "edge"
        elif mutation_case == "suffix":
            compiled.chain.chain[7].function = "skip"
        elif mutation_case == "items":
            compiled.chain.chain[6].params["items"] = []
        elif mutation_case == "unseeded":
            rows.params["binding_ops"][0]["filter_dict"] = {}
        else:
            rows.params["binding_ops"][1] = {
                "type": "Edge", "hops": 1, "to_fixed_point": False,
                "direction": "forward", "edge_match": {"missing": "T"}, "name": "e1",
            }
        assert try_execute_seeded_lazy_two_hop(
            graph, compiled, plan, engine="polars", policy=None,
            context=context, start_nodes=None,
        ) is None


@pytest.mark.parametrize("case", [
    "source-match", "destination-match", "direction", "node-alias", "same-node-alias",
    "dtype", "e1-match-column", "e2-match-column", "bad-side",
])
def test_two_hop_execution_schema_matrix(tmp_path, case):
    pl = pytest.importorskip("polars")
    from graphistry.compute.gfql.cypher.lowering import compile_cypher_query
    from graphistry.compute.gfql.cypher.parser import parse_cypher
    from graphistry.compute.gfql.lazy.engine.polars.chain_specializations.seeded_lazy import (
        execute_seeded_lazy_two_hop,
    )

    nodes, edges, node_scan, edge_scan = _two_hop_graph(tmp_path)
    graph = graphistry.nodes(node_scan, "id").edges(edge_scan, "src", "dst")
    compiled = compile_cypher_query(parse_cypher(
        "MATCH (a {id: 0})-[e1 {edge_type: 'T'}]->(b)-[e2 {edge_type: 'T'}]->(c) "
        "RETURN DISTINCT c.id AS target_id"
    ))
    n0, e1, n1, e2, n2 = list(compiled.chain.chain)[:5]
    items = [("target_id", "dst", "id")]
    e1_match = None
    e2_match = None
    if case == "source-match":
        e1.source_node_match = {"kind": "A"}
    elif case == "destination-match":
        e2.destination_node_match = {"kind": "B"}
    elif case == "direction":
        e2.direction = "reverse"
    elif case == "node-alias":
        n0._name = "kind"
    elif case == "same-node-alias":
        n0._name = "c"
    elif case == "dtype":
        int_nodes = pl.DataFrame({"id": pl.Series([0, 1], dtype=pl.Int32)})
        int_edges = pl.DataFrame({"src": pl.Series([0], dtype=pl.Int64), "dst": pl.Series([1], dtype=pl.Int64)})
        graph = graphistry.nodes(int_nodes.lazy(), "id").edges(int_edges.lazy(), "src", "dst")
    elif case == "e1-match-column":
        e1_match = {"missing": "T"}
    elif case == "e2-match-column":
        e2_match = {"missing": "T"}
    else:
        items = [("target_id", "seed", "id")]
    assert execute_seeded_lazy_two_hop(
        graph, n0, e1, n1, e2, n2, items, "src", "dst", "id", e1_match=e1_match, e2_match=e2_match,
    ) is None


def test_two_hop_direct_execution_declines():
    pl = pytest.importorskip("polars")
    from graphistry.compute.ast import ASTEdge, ASTNode
    from graphistry.compute.gfql.lazy.engine.polars.chain_specializations.seeded_lazy import (
        execute_seeded_lazy_two_hop,
    )

    nodes = pl.DataFrame({"id": [0, 1, 2], "kind": ["A", "B", "C"]})
    edges = pl.DataFrame({"src": [0, 1], "dst": [1, 2], "edge_type": ["T", "T"]})
    graph = graphistry.nodes(nodes.lazy(), "id").edges(edges.lazy(), "src", "dst")
    n0 = ASTNode(filter_dict={"id": 0}, name="a")
    n1 = ASTNode(name="b")
    n2 = ASTNode(name="c")
    e1 = ASTEdge(direction="forward", edge_match={"edge_type": "T"}, name="e1")
    e2 = ASTEdge(direction="forward", edge_match={"edge_type": "T"}, name="e2")
    items = [("target_id", "dst", "id")]
    e1.source_node_match = {"kind": "A"}
    assert execute_seeded_lazy_two_hop(
        graph, n0, e1, n1, e2, n2, items, "src", "dst", "id",
    ) is None
    e1.source_node_match = None
    e2.destination_node_match = {"kind": "C"}
    assert execute_seeded_lazy_two_hop(
        graph, n0, e1, n1, e2, n2, items, "src", "dst", "id",
    ) is None
    e2.destination_node_match = None
    e2.direction = "reverse"
    assert execute_seeded_lazy_two_hop(
        graph, n0, e1, n1, e2, n2, items, "src", "dst", "id",
    ) is None
    e2.direction = "forward"
    n0._name = "src"
    n0._name = "c"
    assert execute_seeded_lazy_two_hop(
        graph, n0, e1, n1, e2, n2, items, "src", "dst", "id",
    ) is None


def test_two_hop_direct_execution_empty_and_scratch_boundaries(tmp_path):
    pl = pytest.importorskip("polars")
    from graphistry.compute.ast import ASTEdge, ASTNode
    from graphistry.compute.gfql.lazy.engine.polars.chain_specializations.seeded_lazy import (
        execute_seeded_lazy_two_hop,
    )

    nodes, edges, node_scan, edge_scan = _two_hop_graph(tmp_path)
    graph = graphistry.nodes(node_scan, "id").edges(edge_scan, "src", "dst")
    n0, e1, n1, e2, n2 = (
        ASTNode(filter_dict={"id": 5}, name="a"), ASTEdge(edge_match={"edge_type": "T"}, name="e1"),
        ASTNode(name="b"), ASTEdge(edge_match={"edge_type": "T"}, name="e2"), ASTNode(name="c"),
    )
    result = execute_seeded_lazy_two_hop(
        graph, n0, e1, n1, e2, n2, [("target_id", "dst", "id")], "src", "dst", "id",
    )
    assert result is not None and result[0].height == 0

    absent_middle = ASTNode(filter_dict={"kind": "absent"}, name="b")
    result = execute_seeded_lazy_two_hop(
        graph, ASTNode(filter_dict={"id": 0}, name="a"), e1, absent_middle, e2, n2,
        [("target_id", "dst", "id")], "src", "dst", "id",
    )
    assert result is not None and result[0].height == 0

    absent_target = ASTNode(filter_dict={"kind": "absent"}, name="c")
    result = execute_seeded_lazy_two_hop(
        graph, ASTNode(filter_dict={"id": 0}, name="a"), e1, n1, e2, absent_target,
        [("target_id", "dst", "id")], "src", "dst", "id",
    )
    assert result is not None and result[0].height == 0

    scratch_nodes = pl.DataFrame({
        "id": [0, 1, 2], "__gfql_seeded_lazy_two_hop_from__": [9, 9, 9],
        "__gfql_seeded_lazy_two_hop_to__": [9, 9, 9],
    })
    scratch_edges = pl.DataFrame({
        "src": [0, 1], "dst": [1, 2], "edge_type": ["T", "T"],
        "__gfql_seeded_lazy_two_hop_from__": [9, 9], "__gfql_seeded_lazy_two_hop_to__": [9, 9],
    })
    scratch_graph = graphistry.nodes(scratch_nodes.lazy(), "id").edges(scratch_edges.lazy(), "src", "dst")
    result = execute_seeded_lazy_two_hop(
        scratch_graph, ASTNode(filter_dict={"id": 0}, name="a"), e1, n1, e2, n2,
        [("target_id", "dst", "id")], "src", "dst", "id",
    )
    assert result is not None and result[0]["target_id"].to_list() == [2]


def test_try_execute_two_hop_decline_matrix(tmp_path):
    from dataclasses import replace
    from types import SimpleNamespace
    from graphistry.compute.gfql.cypher.lowering import compile_cypher_query
    from graphistry.compute.gfql.cypher.parser import parse_cypher
    from graphistry.compute.gfql.lazy.engine.polars.chain_specializations.seeded_lazy import (
        try_execute_seeded_lazy_two_hop,
    )

    nodes, edges, node_scan, edge_scan = _two_hop_graph(tmp_path)
    graph = graphistry.nodes(node_scan, "id").edges(edge_scan, "src", "dst")
    plan = SimpleNamespace(route="row_pipeline")
    context = SimpleNamespace()

    def compile_query(query):
        return compile_cypher_query(parse_cypher(query))

    query = (
        "MATCH (a {id: 0})-[e1 {edge_type: 'T'}]->(b)-[e2 {edge_type: 'T'}]->(c) "
        "RETURN c.id AS target_id"
    )
    assert try_execute_seeded_lazy_two_hop(
        graph, compile_query(query), plan, engine="polars", policy=None,
        context=context, start_nodes=None,
    ) is None

    compiled = compile_query(
        "MATCH (a {id: 0})-[e1 {edge_type: 'T'}]->(b)-[e2 {edge_type: 'T'}]->(c) "
        "RETURN DISTINCT c.id AS target_id"
    )
    extras = replace(
        compiled,
        execution_extras=SimpleNamespace(
            connected_match_join=SimpleNamespace(), connected_optional_match=None,
        ),
    )
    assert try_execute_seeded_lazy_two_hop(
        graph, extras, plan, engine="polars", policy=None,
        context=context, start_nodes=None,
    ) is None

    named = try_execute_seeded_lazy_two_hop(
        graph, compiled, plan, engine="polars", policy=None,
        context=context, start_nodes=None,
    )
    assert named is not None
    rows = compiled.chain.chain[5]
    rows.params["binding_ops"][1] = {**rows.params["binding_ops"][1], "name": None}
    unnamed = try_execute_seeded_lazy_two_hop(
        graph, compiled, plan, engine="polars", policy=None,
        context=context, start_nodes=None,
    )
    assert unnamed is not None  # an unnamed relationship is served like a named one
    assert sorted(unnamed._nodes["target_id"].to_list()) == sorted(named._nodes["target_id"].to_list())
    rows.params["binding_ops"][1] = {**rows.params["binding_ops"][1], "name": "e1", "hops": 2}
    assert try_execute_seeded_lazy_two_hop(
        graph, compiled, plan, engine="polars", policy=None,
        context=context, start_nodes=None,
    ) is None
    rows.params["binding_ops"][1] = {**rows.params["binding_ops"][1], "hops": 1}
    rows.params["binding_ops"][0] = {**rows.params["binding_ops"][0], "filter_dict": {}}
    assert try_execute_seeded_lazy_two_hop(
        graph, compiled, plan, engine="polars", policy=None,
        context=context, start_nodes=None,
    ) is None
    rows.params["binding_ops"][0] = {**rows.params["binding_ops"][0], "filter_dict": {"id": 0}}
    rows.params["alias_prefilters"] = "invalid"
    assert try_execute_seeded_lazy_two_hop(
        graph, compiled, plan, engine="polars", policy=None,
        context=context, start_nodes=None,
    ) is None
    rows.params.pop("alias_prefilters")

    compiled.chain.chain[6].params["items"] = []
    assert try_execute_seeded_lazy_two_hop(
        graph, compiled, plan, engine="polars", policy=None,
        context=context, start_nodes=None,
    ) is None
    compiled.chain.chain[6].params["items"] = [("target_id", "a.id")]
    assert try_execute_seeded_lazy_two_hop(
        graph, compiled, plan, engine="polars", policy=None,
        context=context, start_nodes=None,
    ) is None
    compiled.chain.chain[6].params["items"] = [("target_id", "c.missing")]
    assert try_execute_seeded_lazy_two_hop(
        graph, compiled, plan, engine="polars", policy=None,
        context=context, start_nodes=None,
    ) is None


def test_lazy_seeded_two_hop_schema_admission_declines():
    from graphistry.compute.gfql.cypher.lowering import compile_cypher_query
    from graphistry.compute.gfql.cypher.parser import parse_cypher
    from graphistry.compute.gfql.lazy.engine.polars.chain_specializations.seeded_lazy import (
        execute_seeded_lazy_two_hop,
    )

    nodes, edges, node_scan, edge_scan = _two_hop_graph(Path("/tmp"))
    graph = graphistry.nodes(node_scan, "id").edges(edge_scan, "src", "dst")
    compiled = compile_cypher_query(parse_cypher(
        "MATCH (a)-[e1 {edge_type: 'T'}]->(b)-[e2 {edge_type: 'T'}]->(c) "
        "WHERE a.id IN [0, 1] RETURN DISTINCT c.id AS target_id"
    ))
    n0, e1, n1, e2, n2, _rows, _select = list(compiled.chain.chain)[:7]
    select_items = [("target_id", "dst", "id")]
    n0.filter_dict = {"missing": 0}
    assert execute_seeded_lazy_two_hop(
        graph, n0, e1, n1, e2, n2, select_items, "src", "dst", "id",
    ) is None
    n0.filter_dict = {"id": {"type": "IsIn", "options": [0, 1]}}
    e1.edge_match = {"missing": "T"}
    assert execute_seeded_lazy_two_hop(
        graph, n0, e1, n1, e2, n2, select_items, "src", "dst", "id",
    ) is None
    e1.edge_match = {"edge_type": "T"}
    e1._name = "src"
    assert execute_seeded_lazy_two_hop(
        graph, n0, e1, n1, e2, n2, select_items, "src", "dst", "id",
    ) is None
    n0._name = "src"
    assert execute_seeded_lazy_two_hop(
        graph, n0, e1, n1, e2, n2, select_items, "src", "dst", "id",
    ) is None
    assert execute_seeded_lazy_two_hop(
        graph, n0, e1, n1, e2, n2, [("target_id", "seed", "id")], "src", "dst", "id",
    ) is None


def _two_hop_rows():
    from graphistry.compute.gfql.cypher.lowering import compile_cypher_query
    from graphistry.compute.gfql.cypher.parser import parse_cypher

    return list(compile_cypher_query(parse_cypher(
        "MATCH (a {id: 0})-[e1 {edge_type: 'T'}]->(b)-[e2 {edge_type: 'T'}]->(c) "
        "RETURN DISTINCT c.id AS target_id"
    )).chain.chain)[5]


@pytest.mark.parametrize("case", ["non-dict", "invalid-kind", "invalid-hops", "fixed-point", "mixed-direction"])
def test_two_hop_pattern_operator_admission_declines_invalid_shapes(case):
    from graphistry.compute.gfql.lazy.engine.polars.chain_specializations.seeded_lazy import (
        _two_hop_pattern_ops,
    )

    rows = _two_hop_rows()
    bindings = rows.params["binding_ops"]
    if case == "non-dict":
        bindings[1] = "edge"
    elif case == "invalid-kind":
        bindings[1] = {**bindings[1], "type": "Let"}
    elif case == "invalid-hops":
        bindings[1] = {**bindings[1], "hops": 2}
    elif case == "fixed-point":
        bindings[1] = {**bindings[1], "to_fixed_point": True}
    else:
        bindings[3] = {**bindings[3], "direction": "reverse"}
    assert _two_hop_pattern_ops(rows) is None


@pytest.mark.parametrize("case", ["query", "source-match", "destination-match", "edge-query"])
def test_two_hop_pattern_operator_admission_declines_edge_filters(case):
    from graphistry.compute.gfql.lazy.engine.polars.chain_specializations.seeded_lazy import (
        _two_hop_pattern_ops,
    )

    rows = _two_hop_rows()
    bindings = rows.params["binding_ops"]
    if case == "query":
        bindings[2] = {**bindings[2], "query": "id > 0"}
    elif case == "source-match":
        bindings[1] = {**bindings[1], "source_node_match": {"id": 0}}
    elif case == "destination-match":
        bindings[3] = {**bindings[3], "destination_node_match": {"id": 2}}
    else:
        bindings[1] = {**bindings[1], "edge_query": "edge_type = 'T'"}
    assert _two_hop_pattern_ops(rows) is None


@pytest.mark.parametrize("case", ["shape", "prefilter-type", "prefilter-spec", "non-equality", "where-mismatch"])
def test_two_hop_edge_match_admission_declines_unsafe_shapes(case):
    from graphistry.compute.gfql.lazy.engine.polars.chain_specializations.seeded_lazy import (
        _two_hop_edge_matches,
    )

    rows = _two_hop_rows()
    if case == "shape":
        rows.params["binding_ops"] = rows.params["binding_ops"][:4]
        assert _two_hop_edge_matches(rows, None, "e1", "e2") is None
        return
    if case == "prefilter-type":
        rows.params["alias_prefilters"] = "invalid"
    elif case == "prefilter-spec":
        rows.params["alias_prefilters"] = {
            "e1": [{"kind": "sql", "text": "e1.edge_type = 'T'"}],
            "e2": [{"kind": "expr", "text": "e2.edge_type = 'T'"}],
        }
    elif case == "non-equality":
        rows.params["alias_prefilters"] = {
            "e1": [{"kind": "expr", "text": "e1.edge_type != 'T'"}],
            "e2": [{"kind": "expr", "text": "e2.edge_type = 'T'"}],
        }
    else:
        rows.params["alias_prefilters"] = {
            "e1": [{"kind": "expr", "text": "e1.edge_type = 'T'"}],
            "e2": [{"kind": "expr", "text": "e2.edge_type = 'T'"}],
        }
        assert _two_hop_edge_matches(
            rows, "e1.edge_type = 'U' AND e2.edge_type = 'T'", "e1", "e2"
        ) is None
        return
    assert _two_hop_edge_matches(rows, None, "e1", "e2") is None


@pytest.mark.parametrize("tail, expected", [
    ("ORDER BY target_id", [2, 3, 5, 6, 7]),
    ("ORDER BY target_id DESC LIMIT 2", [7, 6]),
    ("ORDER BY target_id SKIP 1 LIMIT 3", [3, 5, 6]),
])
def test_eager_seeded_two_hop_distinct_end_to_end(tail, expected):
    pl = pytest.importorskip("polars")
    from graphistry.compute.gfql.index import index_trace

    nodes = pl.DataFrame({"id": list(range(12))})
    edges = pl.DataFrame({
        "src": [0, 0, 1, 4, 4, 8, 9, 9, 10, 0],
        "dst": [4, 8, 9, 5, 6, 7, 2, 3, 11, 4],
        "edge_type": ["T"] * 10,
    })
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    query = (
        "MATCH (a)-[e1 {edge_type: 'T'}]->(b)-[e2 {edge_type: 'T'}]->(c) WHERE a.id IN [0, 1] "
        "RETURN DISTINCT c.id AS target_id " + tail
    )
    with index_trace() as trace:
        out = g.gfql(query, engine="polars")._nodes
    assert isinstance(out, pl.DataFrame)
    assert out["target_id"].to_list() == expected
    if "cypher-fast" not in os.environ.get("GFQL_ROUTES_OFF", ""):
        assert any(dict(step).get("seam") == "seeded_lazy_two_hop" and dict(step).get("served") for step in trace)
    assert g._nodes is nodes and g._edges is edges  # the caller's graph keeps its eager frames

@pytest.mark.parametrize("frames", ["eager", "lazy"])
def test_unnamed_seeded_two_hop_distinct_matches_the_general_path(frames):
    pl = pytest.importorskip("polars")
    from graphistry.compute.gfql.index import index_trace

    nodes = pl.DataFrame({"id": [0, 1, 2, 3, 4, 5]})
    for edge_rows, expected, served in (
        ([(0, 1), (0, 2), (1, 3), (2, 3), (2, 5), (4, 0)], [3, 5], True),
        ([(0, 0), (0, 2), (2, 3), (2, 5)], [2, 3, 5], False),  # a first-hop self loop goes to the general path
    ):
        edges = pl.DataFrame({"src": [s for s, _ in edge_rows], "dst": [d for _, d in edge_rows]})
        g = graphistry.nodes(nodes.lazy() if frames == "lazy" else nodes, "id").edges(
            edges.lazy() if frames == "lazy" else edges, "src", "dst"
        )
        with index_trace() as trace:
            out = g.gfql("MATCH (a {id: 0})-[]->()-[]->(d) RETURN DISTINCT d.id AS key ORDER BY key", engine="polars")._nodes
        if isinstance(out, pl.LazyFrame):
            out = out.collect()
        assert out["key"].to_list() == expected
        hit = any(dict(step).get("seam") == "seeded_lazy_two_hop" and dict(step).get("served") for step in trace)
        if "cypher-fast" not in os.environ.get("GFQL_ROUTES_OFF", ""):
            assert hit is served
