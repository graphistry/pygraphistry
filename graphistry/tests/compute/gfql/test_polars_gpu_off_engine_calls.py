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
    nodes = pd.DataFrame({"id": [1, 2, 3, 4], "cohort": ["A", "A", "B", None]})
    edges = pd.DataFrame(
        {
            "s": [1, 1, 2, 3],
            "d": [2, 3, 3, 4],
            "edge_type": ["FOLLOWS"] * 4,
            "w": [1.0, None, 3.0, 4.0],
        }
    )
    return nodes, edges


def test_df_to_engine_cudf_to_polars_drops_index_cpu(monkeypatch):
    """df_to_engine passes preserve_index=False when converting cuDF to Polars."""
    pl = pytest.importorskip("polars")

    calls = []

    class FakeCuDFDataFrame:
        def to_arrow(self, preserve_index=None):
            calls.append(preserve_index)
            if preserve_index is False:
                return pa.table({"id": [2, 4]})
            return pa.table({"index": [1, 3], "id": [2, 4]})

    FakeCuDFDataFrame.__module__ = "cudf.core.dataframe"
    fake_cudf = types.ModuleType("cudf")
    fake_cudf.DataFrame = FakeCuDFDataFrame
    monkeypatch.setitem(sys.modules, "cudf", fake_cudf)

    out = df_to_engine(FakeCuDFDataFrame(), Engine.POLARS_GPU)
    assert isinstance(out, pl.DataFrame)
    assert calls == [False]
    assert out.columns == ["id"]
    assert out["id"].to_list() == [2, 4]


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

    assert sorted(actual._nodes.columns) == sorted(expected._nodes.columns)
    assert sorted(actual._edges.columns) == sorted(expected._edges.columns)
    assert "index" not in actual._nodes.columns
    assert "index" not in actual._edges.columns
    assert len(actual._nodes) == len(expected._nodes)
    assert len(actual._edges) == len(expected._edges)
