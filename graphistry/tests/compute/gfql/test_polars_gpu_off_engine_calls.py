"""Pandas-parity tests for off-engine GFQL graph calls on polars-gpu (#2691)."""

import sys
import types

import pandas as pd
import pyarrow as pa
import pytest

import graphistry
from graphistry.Engine import Engine, df_to_engine
from graphistry.compute.ast import ASTCall, e_forward, n


def _sample_frames():
    """Parallel edges, a self-edge, and real user properties named ``index``."""
    nodes = pd.DataFrame(
        {"id": [1, 2, 3, 4], "cohort": ["A", "A", "B", None], "index": [101, 102, 103, 104]}
    )
    edges = pd.DataFrame(
        {
            "s": [1, 1, 1, 2, 3, 3],
            "d": [2, 2, 3, 3, 3, 4],
            "edge_type": ["FOLLOWS", "FOLLOWS", "LIKES", "FOLLOWS", "FOLLOWS", "FOLLOWS"],
            "w": [1.0, 2.0, None, 3.0, 5.0, 4.0],
            "index": [70, 60, 50, 40, 30, 20],
        }
    )
    return nodes, edges


def _rows(df):
    """Order-insensitive row values, with every missing value as None."""
    pdf = df.to_pandas() if hasattr(df, "to_pandas") else df
    columns = sorted(pdf.columns)
    records = pdf[columns].astype(object).where(pdf[columns].notna(), None)
    return columns, sorted(records.itertuples(index=False, name=None), key=repr)


def test_df_to_engine_cudf_to_polars_drops_index_cpu(monkeypatch, strict_requests):
    """A cuDF frame's row index is dropped; its rows and ``index`` property are not."""
    pl = pytest.importorskip("polars")

    class FakeCuDFDataFrame:
        def __init__(self, pdf):
            self.pdf = pdf

        def to_arrow(self, preserve_index=None):
            return pa.Table.from_pandas(self.pdf, preserve_index=preserve_index)

    FakeCuDFDataFrame.__module__ = "cudf.core.dataframe"
    fake_cudf = types.ModuleType("cudf")
    fake_cudf.DataFrame = FakeCuDFDataFrame
    monkeypatch.setitem(sys.modules, "cudf", fake_cudf)

    _, edges = _sample_frames()
    survivors = edges.iloc[[0, 1, 3, 5]]  # non-default row index, parallel 1->2 edges

    with strict_requests():
        out = df_to_engine(FakeCuDFDataFrame(survivors), Engine.POLARS_GPU)

    assert isinstance(out, pl.DataFrame)
    assert out.columns == list(edges.columns)
    assert out.to_dicts() == survivors.to_dict("records")


@pytest.mark.parametrize(
    ("call_name", "call_params"),
    [
        ("prune_self_edges", {}),
        ("filter_edges_by_dict", {"filter_dict": {"edge_type": "FOLLOWS"}}),
        ("drop_nodes", {"nodes": [4]}),
        ("hop", {"hops": 1}),
    ],
)
@pytest.mark.parametrize("lazy", [False, True])
def test_polars_gpu_off_engine_calls_match_pandas_columns(call_name, call_params, lazy):
    """Off-engine calls on polars-gpu must not materialize an extra index column."""
    pl = pytest.importorskip("polars")
    pytest.importorskip("cudf", reason="polars-gpu requires the RAPIDS CUDA stack")
    pytest.importorskip("cudf_polars", reason="polars-gpu requires cudf_polars")

    nodes_pd, edges_pd = _sample_frames()
    ops = [n(name="a"), e_forward(name="r"), n(name="b"), ASTCall(call_name, call_params)]

    expected = (
        graphistry.nodes(nodes_pd, "id")
        .edges(edges_pd, "s", "d")
        .gfql(ops, engine="pandas")
    )

    nodes_pl = pl.from_pandas(nodes_pd)
    edges_pl = pl.from_pandas(edges_pd)
    if lazy:
        nodes_pl = nodes_pl.lazy()
        edges_pl = edges_pl.lazy()

    actual = (
        graphistry.nodes(nodes_pl, "id")
        .edges(edges_pl, "s", "d")
        .gfql(ops, engine="polars-gpu")
    )

    assert isinstance(actual._nodes, pl.DataFrame)
    assert isinstance(actual._edges, pl.DataFrame)
    assert _rows(actual._nodes) == _rows(expected._nodes)
    assert _rows(actual._edges) == _rows(expected._edges)


@pytest.fixture
def strict_requests(monkeypatch):
    """Check GPU dispatch on CPU CI. This double cannot certify device execution."""
    import importlib.util
    import re
    from contextlib import contextmanager
    from graphistry.compute.gfql import lazy

    pl = pytest.importorskip("polars")
    original = pl.LazyFrame.collect
    find = importlib.util.find_spec

    @contextmanager
    def capture(fail=False):
        plans = []
        previous = lazy.active_target()

        def collect(lf, *args, **kwargs):
            engine = kwargs.get("engine")
            if not (lazy.active_target() == lazy.ExecutionTarget.GPU
                    and isinstance(engine, pl.GPUEngine)
                    and engine.config.get("raise_on_fail") is True
                    and engine.config.get("executor") == "in-memory"):
                pytest.fail("CPU or permissive collect in strict GPU path")
            if fail:
                plans.append("injected")
                raise NotImplementedError("injected GPU rejection")
            plan = lf.explain(optimized=True)
            assert not re.search(r"\.(?:fma|fms|fsm)\(", plan), plan
            plans.append(plan)
            return original(lf)

        with monkeypatch.context() as m:
            m.setattr(importlib.util, "find_spec", lambda name, *a, **kw:
                      object() if name == "cudf_polars" else find(name, *a, **kw))
            m.setenv("GFQL_POLARS_GPU_EXECUTOR", "in-memory")
            m.setattr(pl.LazyFrame, "collect", collect)
            m.setattr(pl, "collect_all", lambda *a, **kw: pytest.fail("unguarded collect_all"))
            yield plans
        assert plans
        assert lazy.active_target() == previous

    return capture


def test_gpu_conversion_restores_target_after_rejection(strict_requests):
    pl = pytest.importorskip("polars")
    frame = pl.DataFrame({"x": [float("nan"), None, 2.]})
    with strict_requests(fail=True) as attempts:
        with pytest.raises(NotImplementedError, match="injected GPU rejection"):
            df_to_engine(frame, Engine.POLARS_GPU)
    assert attempts == ["injected"]
    with strict_requests():
        result = df_to_engine(frame, Engine.POLARS_GPU)
    assert result["x"].to_list() == [None, None, 2.]


@pytest.mark.parametrize("deferred", [False, True])
def test_gpu_reverse_hop_nulls_and_order(strict_requests, deferred):
    pl = pytest.importorskip("polars")
    nodes = pl.DataFrame({"id": [3, 1, 3, 2, 4], "tag": ["a", "b", "c", "d", "e"]})
    edges = pl.DataFrame({"src": [3, 1, 3, None, 4], "dst": [2, 2, 2, 2, None]})
    seed = nodes.slice(3, 1)
    if deferred:
        nodes, edges, seed = nodes.lazy(), edges.lazy(), seed.lazy()
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    with strict_requests():
        out = graph.hop(nodes=seed, target_wave_front=nodes, direction="reverse",
                        hops=1, engine="polars-gpu")
    assert out._nodes.rows() == [(3, "a"), (1, "b"), (2, "d")]
    assert sorted(out._edges.select("src", "dst").rows()) == [(1, 2), (3, 2), (3, 2)]


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("q, winners", [
    (0., {0, 1}), (0.3125, {2}), (0.375, {3, 4}), (0.4375, {5}), (1., {6, 7}),
])
def test_gpu_graph_percentile_collisions_and_ties(strict_requests, deferred, q, winners):
    pl = pytest.importorskip("polars")
    key = "__gfql_threshold_key__"
    prop = "__gfql_pct_from_low"
    # Five observations. At positions 1.25, 1.5 and 1.75 the cutoffs are 3, 4 and 5.
    nodes = pl.DataFrame({
        "id": list(range(9)), "price": [2., 2., 6., 10., 10., None, None, None, float("nan")],
        "rating": [2., 2., 3., 4., 4., 5., 10., 10., None],
        key: list(range(9)), prop: list(range(10, 19)),
    })
    edges = pl.DataFrame({"src": list(range(8)), "dst": [8] * 8})
    if deferred:
        nodes, edges = nodes.lazy(), edges.lazy()
    graph = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    query = ("GRAPH { MATCH (s) WITH percentileCont(s.price, $q) AS cutoff "
             "MATCH (n)-[e]-(m) WHERE n.rating = cutoff }")
    with strict_requests() as plans:
        out = graph.gfql(query, engine="polars-gpu", params={"q": q})
    ids = out._nodes["id"].to_list()
    assert sorted(ids) == sorted(winners | {8})
    assert out._nodes["n"].to_list() == [i in winners for i in ids]
    assert out._nodes[key].to_list() == ids
    assert out._nodes[prop].to_list() == [i + 10 for i in ids]
    assert out._nodes["price"].to_list()[ids.index(8)] is None
    assert sorted(out._edges.select("src", "dst").rows()) == sorted((i, 8) for i in winners)
    assert sum("__gfql_threshold_value__" in plan for plan in plans) == 1
