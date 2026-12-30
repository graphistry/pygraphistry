"""Polars CALL materialization stays native: no Polars -> pandas -> Polars round-trip."""

import importlib
from importlib import metadata

import pandas as pd
import pytest

pl = pytest.importorskip("polars")

import graphistry
from graphistry.Engine import Engine, EngineAbstract
from graphistry.compute.gfql.cypher.call_procedures import (
    _execute_backend_call,
)
from graphistry.compute.gfql.cypher.lowering import compile_cypher_query
from graphistry.compute.gfql.cypher.parser import parse_cypher
from graphistry.compute.gfql.cypher.procedures.common import materialized_graph
from graphistry.compute.gfql.lazy import set_call_mode


@pytest.fixture(autouse=True)
def _reset_call_mode():
    set_call_mode(None)
    yield
    set_call_mode(None)


def _require_dist(dist_name: str) -> None:
    try:
        metadata.version(dist_name)
    except metadata.PackageNotFoundError:
        pytest.skip(f"CALL test requires optional distribution {dist_name}")


def _require_graphblas():
    _require_dist("python-graphblas")


def _forbid_pandas_roundtrip(monkeypatch):
    engine_mod = importlib.import_module("graphistry.Engine")
    from graphistry.compute.gfql.call import executor as call_executor

    def _fail_polars_to_pandas(*args, **kwargs):
        raise AssertionError("Polars -> pandas conversion was taken inside a native Polars CALL")

    def _fail_pandas_to_polars(*args, **kwargs):
        raise AssertionError("pandas -> Polars conversion was taken inside a native Polars CALL")

    def _fail_bridge(*args, **kwargs):
        raise AssertionError("off-engine call bridge was taken for a native Polars CALL")

    monkeypatch.setattr(engine_mod, "_polars_to_pandas_exact", _fail_polars_to_pandas)
    monkeypatch.setattr(engine_mod, "_pl_from_pandas", _fail_pandas_to_polars)
    monkeypatch.setattr(call_executor, "_bridge_graph_for_offengine_call", _fail_bridge)


STAGE1_IGRAPH = (
    "GRAPH g1 = GRAPH { MATCH (n)-[e]-(m) } "
    "GRAPH { USE g1 CALL graphistry.igraph.pagerank.write({directed: false}) }"
)
STAGE1_DISPATCH_PAGERANK = (
    "GRAPH g1 = GRAPH { MATCH (n)-[e]-(m) } "
    "GRAPH { USE g1 CALL graphistry.pagerank.write({directed: false}) }"
)
STAGE1_PLAIN = (
    "GRAPH g1 = GRAPH { MATCH (n)-[e]-(m) } "
    "GRAPH { USE g1 CALL graphistry.graphblas.pagerank.write({directed: false, params: {damping: 0.85}}) }"
)
STAGE1_DEGREE = (
    "GRAPH g1 = GRAPH { MATCH (n)-[e]-(m) WHERE n.degree >= $degree_cutoff } "
    "GRAPH { USE g1 CALL graphistry.graphblas.pagerank.write({directed: false, params: {damping: 0.85}}) }"
)


def _frames(variant):
    if variant == "multi_chunk":
        nodes = pl.concat(
            [
                pl.DataFrame({"id": ["a", "b"], "degree": [2, 2]}),
                pl.DataFrame({"id": ["c", "d"], "degree": [2, 2]}),
            ],
            rechunk=False,
        )
        edges = pl.concat(
            [
                pl.DataFrame({"s": ["a", "b"], "d": ["b", "c"]}),
                pl.DataFrame({"s": ["c", "d"], "d": ["d", "a"]}),
            ],
            rechunk=False,
        )
    else:
        nodes = pl.DataFrame({"id": ["a", "b", "c", "d"], "degree": [2, 2, 2, 2]})
        edges = pl.DataFrame({"s": ["a", "b", "c", "d"], "d": ["b", "c", "d", "a"]})
    return nodes, edges


def _polars_graph(variant):
    nodes, edges = _frames(variant)
    if variant == "edges_only":
        return graphistry.edges(edges, "s", "d")
    if variant == "lazy":
        return graphistry.nodes(nodes.lazy(), "id").edges(edges.lazy(), "s", "d")
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _pandas_graph(variant):
    nodes = pd.DataFrame({"id": ["a", "b", "c", "d"], "degree": [2, 2, 2, 2]})
    edges = pd.DataFrame({"s": ["a", "b", "c", "d"], "d": ["b", "c", "d", "a"]})
    if variant == "edges_only":
        return graphistry.edges(edges, "s", "d")
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _assert_pagerank_parity(out, oracle):
    assert isinstance(out._nodes, pl.DataFrame)
    assert isinstance(out._edges, pl.DataFrame)
    assert "pagerank" in out._nodes.columns
    got = sorted((row["id"], row["pagerank"]) for row in out._nodes.select(["id", "pagerank"]).to_dicts())
    want = sorted(
        (row["id"], row["pagerank"])
        for row in oracle._nodes[["id", "pagerank"]].to_dict("records")
    )
    assert [key for key, _ in got] == [key for key, _ in want]
    for (_, a), (_, b) in zip(got, want):
        assert a == pytest.approx(b, abs=1e-12)


@pytest.mark.parametrize("variant", ["pre_materialized", "edges_only", "lazy", "multi_chunk"])
@pytest.mark.parametrize("query", [STAGE1_IGRAPH, STAGE1_DISPATCH_PAGERANK])
def test_two_stage_igraph_and_dispatch_pagerank_stay_native(monkeypatch, variant, query):
    pytest.importorskip("igraph")
    set_call_mode("strict")
    oracle = _pandas_graph(variant).gfql(query, engine="pandas")
    _forbid_pandas_roundtrip(monkeypatch)
    out = _polars_graph(variant).gfql(query, engine="polars")
    _assert_pagerank_parity(out, oracle)


@pytest.mark.parametrize("variant", ["pre_materialized", "edges_only", "lazy", "multi_chunk"])
def test_two_stage_graphblas_pagerank_stays_native(monkeypatch, variant):
    _require_graphblas()
    set_call_mode("strict")
    oracle = _pandas_graph(variant).gfql(STAGE1_PLAIN, engine="pandas")
    _forbid_pandas_roundtrip(monkeypatch)
    out = _polars_graph(variant).gfql(STAGE1_PLAIN, engine="polars")
    _assert_pagerank_parity(out, oracle)


def test_published_degree_filtered_graphblas_query_stays_native(monkeypatch):
    _require_graphblas()
    set_call_mode("strict")
    params = {"degree_cutoff": 2}
    oracle = _pandas_graph("pre_materialized").gfql(STAGE1_DEGREE, params=params, engine="pandas")
    _forbid_pandas_roundtrip(monkeypatch)
    out = _polars_graph("pre_materialized").gfql(STAGE1_DEGREE, params=params, engine="polars")
    _assert_pagerank_parity(out, oracle)


@pytest.mark.parametrize(
    ("backend", "query"),
    [
        ("scipy", "GRAPH { CALL graphistry.scipy.pagerank.write({directed: false}) }"),
        ("igraph", "GRAPH { CALL graphistry.igraph.pagerank.write({directed: false}) }"),
        ("networkit", "GRAPH { CALL graphistry.networkit.pagerank.write({directed: false}) }"),
    ],
)
def test_native_backend_calls_stay_native(monkeypatch, backend, query):
    if backend == "igraph":
        pytest.importorskip("igraph")
    else:
        _require_dist(backend)
    set_call_mode("strict")
    oracle = _pandas_graph("pre_materialized").gfql(query, engine="pandas")
    _forbid_pandas_roundtrip(monkeypatch)
    out = _polars_graph("pre_materialized").gfql(query, engine="polars")
    _assert_pagerank_parity(out, oracle)


@pytest.mark.parametrize(
    ("edges_factory", "expected_dtype", "expected_values"),
    [
        (
            lambda: pl.DataFrame({"s": pl.Series([1, 2], dtype=pl.Int32), "d": pl.Series([2, 3], dtype=pl.Int64)}),
            pl.Int64,
            [1, 2, 3],
        ),
        (
            lambda: pl.DataFrame({"s": pl.Series([1, 2], dtype=pl.UInt32), "d": pl.Series([2, 3], dtype=pl.Int32)}),
            pl.Int64,
            [1, 2, 3],
        ),
        (
            lambda: pl.DataFrame({"s": pl.Series([1, 2], dtype=pl.Int64), "d": pl.Series([2.0, 3.0], dtype=pl.Float64)}),
            pl.Float64,
            [1.0, 2.0, 3.0],
        ),
        (
            lambda: pl.DataFrame(
                {"s": pl.Series(["a", "b"], dtype=pl.Categorical), "d": pl.Series(["b", "c"], dtype=pl.String)}
            ),
            pl.String,
            ["a", "b", "c"],
        ),
        (
            lambda: pl.DataFrame(
                {
                    "s": pl.Series(["a", "b"], dtype=pl.Enum(["a", "b"])),
                    "d": pl.Series(["b", "c"], dtype=pl.Enum(["b", "c"])),
                }
            ),
            pl.String,
            ["a", "b", "c"],
        ),
        (
            lambda: pl.DataFrame(
                {
                    "s": pl.Series([None, None], dtype=pl.Null),
                    "d": pl.Series(["a", "b"], dtype=pl.Enum(["a", "b"])),
                }
            ),
            pl.Enum(["a", "b"]),
            [None, "a", "b"],
        ),
        (
            lambda: pl.DataFrame(
                {
                    "s": pl.Series([1_000, 2_000], dtype=pl.Datetime("ms")),
                    "d": pl.Series([1_000_001, 2_000_001], dtype=pl.Datetime("us")),
                }
            ),
            pl.Datetime("us"),
            pl.Series([1_000_000, 2_000_000, 1_000_001, 2_000_001], dtype=pl.Datetime("us")).to_list(),
        ),
        (
            lambda: pl.DataFrame(
                {
                    "s": pl.Series([1_000, 2_000], dtype=pl.Datetime("ms", "UTC")),
                    "d": pl.Series([1_000_000_001, 2_000_000_001], dtype=pl.Datetime("ns", "UTC")),
                }
            ),
            pl.Datetime("ns", "UTC"),
            pl.Series(
                [1_000_000_000, 2_000_000_000, 1_000_000_001, 2_000_000_001],
                dtype=pl.Datetime("ns", "UTC"),
            ).to_list(),
        ),
        (
            lambda: pl.DataFrame(
                {
                    "s": pl.Series([1_000, 2_000], dtype=pl.Duration("ms")),
                    "d": pl.Series([1_000_001, 2_000_001], dtype=pl.Duration("us")),
                }
            ),
            pl.Duration("us"),
            pl.Series([1_000_000, 2_000_000, 1_000_001, 2_000_001], dtype=pl.Duration("us")).to_list(),
        ),
        (
            lambda: pl.DataFrame(
                {
                    "s": pl.Series([__import__("decimal").Decimal("99999999.5")], dtype=pl.Decimal(10, 1)),
                    "d": pl.Series([__import__("decimal").Decimal("0.00001")], dtype=pl.Decimal(10, 5)),
                }
            ),
            pl.Decimal(14, 5),
            [__import__("decimal").Decimal("99999999.50000"), __import__("decimal").Decimal("0.00001")],
        ),
    ],
    ids=[
        "int32_int64",
        "uint32_int32",
        "int64_float64",
        "cat_str",
        "distinct_enum",
        "null_enum",
        "datetime_ms_us_subms",
        "datetime_ms_ns_utc",
        "duration_ms_us_subms",
        "decimal_widened",
    ],
)
def test_materialize_nodes_polars_mixed_endpoint_supertypes(edges_factory, expected_dtype, expected_values):
    edges = edges_factory()
    out = graphistry.edges(edges, "s", "d").materialize_nodes(engine="polars")
    assert isinstance(out._nodes, pl.DataFrame)
    assert out._nodes["id"].dtype == expected_dtype
    assert out._nodes["id"].to_list() == expected_values


@pytest.mark.parametrize(
    ("src_dt", "dst_dt", "expected_dt"),
    [
        (pl.Null, pl.Int64, pl.Int64),
        (pl.Int32, pl.Int64, pl.Int64),
        (pl.Datetime("ms"), pl.Datetime("us"), pl.Datetime("us")),
    ],
    ids=["empty_null_int64", "empty_int32_int64", "empty_datetime_ms_us"],
)
def test_materialize_nodes_polars_empty_mixed_endpoint_dtype(src_dt, dst_dt, expected_dt):
    edges = pl.DataFrame({"s": pl.Series([], dtype=src_dt), "d": pl.Series([], dtype=dst_dt)})
    out = graphistry.edges(edges, "s", "d").materialize_nodes(engine="polars")
    assert isinstance(out._nodes, pl.DataFrame)
    assert out._nodes.height == 0
    assert out._nodes["id"].dtype == expected_dt


@pytest.mark.parametrize(
    "edges_factory",
    [
        lambda: pl.DataFrame(
            {"s": pl.Series([1_000], dtype=pl.Datetime("ms")), "d": pl.Series([1_000], dtype=pl.Int64)}
        ),
        lambda: pl.DataFrame(
            {"s": pl.Series([__import__("datetime").date(2020, 1, 1)], dtype=pl.Date), "d": pl.Series([1], dtype=pl.Int64)}
        ),
        lambda: pl.DataFrame(
            {"s": pl.Series([__import__("datetime").time(1, 0)], dtype=pl.Time), "d": pl.Series([1], dtype=pl.Int64)}
        ),
        lambda: pl.DataFrame(
            {"s": pl.Series([1_000], dtype=pl.Duration("ms")), "d": pl.Series([1_000], dtype=pl.Int64)}
        ),
        lambda: pl.DataFrame({"s": pl.Series([True], dtype=pl.Boolean), "d": pl.Series([1], dtype=pl.Int64)}),
        lambda: pl.DataFrame({"s": pl.Series([{"a": 1}]), "d": pl.Series([1], dtype=pl.Int64)}),
        lambda: pl.DataFrame({"s": pl.Series(["a"], dtype=pl.String), "d": pl.Series([1], dtype=pl.Int64)}),
        lambda: pl.DataFrame(
            {
                "s": pl.Series([1_000], dtype=pl.Datetime("ms")),
                "d": pl.Series([1_000], dtype=pl.Datetime("ms", "UTC")),
            }
        ),
        lambda: pl.DataFrame(
            {
                "s": pl.Series([__import__("datetime").date(2020, 1, 1)], dtype=pl.Date),
                "d": pl.Series([1_000], dtype=pl.Datetime("us", "UTC")),
            }
        ),
        lambda: pl.DataFrame(
            {
                "s": pl.Series([1_000], dtype=pl.Duration("ms")),
                "d": pl.Series([__import__("datetime").date(2020, 1, 1)], dtype=pl.Date),
            }
        ),
        lambda: pl.DataFrame(
            {
                "s": pl.Series([__import__("decimal").Decimal("1.5")], dtype=pl.Decimal(38, 1)),
                "d": pl.Series([__import__("decimal").Decimal("0.00001")], dtype=pl.Decimal(38, 5)),
            }
        ),
    ],
    ids=[
        "datetime_int64",
        "date_int64",
        "time_int64",
        "duration_int64",
        "bool_int64",
        "struct_int64",
        "str_int64",
        "datetime_tz_mismatch",
        "date_datetime_utc",
        "duration_date",
        "decimal_overflow_38",
    ],
)
def test_materialize_nodes_polars_rejects_incompatible_endpoint_families(edges_factory):
    edges = edges_factory()
    with pytest.raises(pl.exceptions.SchemaError):
        graphistry.edges(edges, "s", "d").materialize_nodes(engine="polars")


@pytest.mark.parametrize(
    ("edges_factory", "expected_nodes"),
    [
        (
            lambda: pl.DataFrame({"s": pl.Series([1, 2], dtype=pl.Int32), "d": pl.Series([2, 3], dtype=pl.Int64)}),
            3,
        ),
        (
            lambda: pl.DataFrame({"s": pl.Series([1, 2], dtype=pl.UInt32), "d": pl.Series([2, 3], dtype=pl.Int32)}),
            3,
        ),
        (
            lambda: pl.DataFrame({"s": pl.Series([1, 2], dtype=pl.Int64), "d": pl.Series([2.0, 3.0], dtype=pl.Float64)}),
            3,
        ),
        (
            lambda: pl.DataFrame(
                {"s": pl.Series(["a", "b"], dtype=pl.Categorical), "d": pl.Series(["b", "c"], dtype=pl.String)}
            ),
            3,
        ),
        (
            lambda: pl.DataFrame(
                {
                    "s": pl.Series(["a", "b"], dtype=pl.Enum(["a", "b"])),
                    "d": pl.Series(["b", "c"], dtype=pl.Enum(["b", "c"])),
                }
            ),
            3,
        ),
        (
            lambda: pl.DataFrame(
                {
                    "s": pl.Series([1_000, 2_000], dtype=pl.Datetime("ms")),
                    "d": pl.Series([1_000_001, 2_000_001], dtype=pl.Datetime("us")),
                }
            ),
            4,
        ),
    ],
    ids=["int32_int64", "uint32_int32", "int64_float64", "cat_str", "distinct_enum", "datetime_ms_us_subms"],
)
def test_edges_only_mixed_endpoint_dtypes_stay_native(monkeypatch, edges_factory, expected_nodes):
    pytest.importorskip("igraph")
    set_call_mode("strict")
    query = "GRAPH { CALL graphistry.igraph.pagerank.write({directed: false}) }"
    edges = edges_factory()
    oracle = graphistry.edges(edges.to_pandas(), "s", "d").gfql(query, engine="pandas")
    _forbid_pandas_roundtrip(monkeypatch)
    out = graphistry.edges(edges, "s", "d").gfql(query, engine="polars")
    assert isinstance(out._nodes, pl.DataFrame)
    assert out._nodes.height == expected_nodes
    _assert_pagerank_parity(out, oracle)


def test_pandas_edges_only_mixed_int_dtypes_with_engine_polars():
    pytest.importorskip("igraph")
    query = "GRAPH { CALL graphistry.igraph.pagerank.write({directed: false}) }"
    edges = pd.DataFrame({"s": pd.Series([1, 2], dtype="int32"), "d": pd.Series([2, 3], dtype="int64")})
    out = graphistry.edges(edges, "s", "d").gfql(query, engine="polars")
    assert isinstance(out._nodes, pl.DataFrame)
    assert out._nodes.height == 3
    assert "pagerank" in out._nodes.columns


def test_degree_call_matches_pandas():
    set_call_mode("strict")
    query = "GRAPH { CALL graphistry.degree.write() }"
    oracle = _pandas_graph("pre_materialized").gfql(query, engine="pandas")
    out = _polars_graph("pre_materialized").gfql(query, engine="polars")
    assert isinstance(out._nodes, pl.DataFrame)
    got = sorted((r["id"], r["degree"], r["degree_in"], r["degree_out"]) for r in out._nodes.to_dicts())
    want = sorted(
        (r["id"], r["degree"], r["degree_in"], r["degree_out"])
        for r in oracle._nodes.to_dict("records")
    )
    assert got == want


class _StubGraph:
    def __init__(self, *, nodes=None, edges=None, node=None, source=None, destination=None):
        self._nodes = nodes
        self._edges = edges
        self._node = node
        self._source = source
        self._destination = destination
        self.materialize_engines = []
        self.computed_with = None

    def materialize_nodes(self, reuse=True, engine=None):
        self.materialize_engines.append(getattr(engine, "value", engine))
        return _StubGraph(nodes=object(), edges=self._edges, node="id", source="s", destination="d")

    def compute_igraph(self, **kwargs):
        self.computed_with = kwargs
        return self

    def compute_scipy(self, **kwargs):
        self.computed_with = kwargs
        return self

    def compute_graphblas(self, **kwargs):
        self.computed_with = kwargs
        return self

    def compute_networkit(self, **kwargs):
        self.computed_with = kwargs
        return self

    def compute_pagerank(self, **kwargs):
        self.computed_with = kwargs
        return self

    def get_degrees(self):
        return self


def _compiled_call(query):
    return compile_cypher_query(parse_cypher(query)).procedure_call


@pytest.mark.parametrize(
    "query",
    [
        "GRAPH { CALL graphistry.igraph.pagerank.write({directed: false}) }",
        "GRAPH { CALL graphistry.scipy.pagerank.write({directed: false}) }",
        "GRAPH { CALL graphistry.graphblas.pagerank.write({directed: false}) }",
        "GRAPH { CALL graphistry.networkit.pagerank.write({directed: false}) }",
    ],
    ids=["igraph", "scipy", "graphblas", "networkit"],
)
@pytest.mark.parametrize(
    ("engine", "expected_materialize_engine"),
    [
        (Engine.POLARS, "polars"),
        (Engine.PANDAS, "auto"),
        (Engine.CUDF, "auto"),
    ],
)
def test_backend_calls_thread_resolved_engine(monkeypatch, query, engine, expected_materialize_engine):
    from graphistry.compute.gfql.cypher import call_procedures as cp

    monkeypatch.setattr(cp, "_align_computed_result_columns", lambda computed, _call: computed)
    stub = _StubGraph(nodes=object(), edges=object(), node="id", source="s", destination="d")
    compiled = _compiled_call(query)
    out = _execute_backend_call(stub, compiled, engine)
    assert out is not None
    assert stub.materialize_engines == [expected_materialize_engine]


@pytest.mark.parametrize(
    ("engine", "expected_materialize_engine"),
    [
        (Engine.POLARS, "polars"),
        (Engine.PANDAS, "auto"),
        (Engine.CUDF, "auto"),
    ],
)
def test_compute_pagerank_materializes_in_requested_engine(monkeypatch, engine, expected_materialize_engine):
    from graphistry.compute.gfql.cypher import call_procedures as cp

    monkeypatch.setattr(cp, "_align_computed_result_columns", lambda computed, _call: computed)
    stub = _StubGraph()
    compiled = _compiled_call("GRAPH { CALL graphistry.pagerank.write({directed: false}) }")
    _execute_backend_call(stub, compiled, engine)
    assert stub.materialize_engines == [expected_materialize_engine]


def test_polars_gpu_guard_is_unchanged():
    stub = _StubGraph(nodes=object(), edges=object(), node="id", source="s", destination="d")
    compiled = _compiled_call("GRAPH { CALL graphistry.graphblas.pagerank.write({directed: false}) }")
    with pytest.raises(NotImplementedError):
        _execute_backend_call(stub, compiled, Engine.POLARS_GPU)
    assert stub.materialize_engines == []


def test_degree_branch_keeps_legacy_auto_materialization():
    stub = _StubGraph(nodes=object(), edges=object(), node="id", source="s", destination="d")
    compiled = _compiled_call("GRAPH { CALL graphistry.degree.write() }")
    _execute_backend_call(stub, compiled, Engine.POLARS)
    assert stub.materialize_engines == ["auto"]


def test_materialized_graph_default_keeps_legacy_auto_engine():
    stub = _StubGraph()
    materialized_graph(stub)
    materialized_graph(stub, engine="polars")
    materialized_graph(stub, engine=EngineAbstract.PANDAS)
    assert stub.materialize_engines == ["auto", "polars", "pandas"]
