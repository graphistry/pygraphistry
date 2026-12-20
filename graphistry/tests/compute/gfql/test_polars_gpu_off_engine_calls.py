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


def test_df_to_engine_cudf_to_polars_drops_index_cpu(monkeypatch):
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
