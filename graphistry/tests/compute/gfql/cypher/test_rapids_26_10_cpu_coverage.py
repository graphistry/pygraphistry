"""CPU-focused plan and boundary coverage for RAPIDS 26.10 fixes."""

import sys
import types

import pandas as pd
import pytest

import graphistry


def test_empty_cudf_numeric_aggregate_plan_preserves_identity_without_cudf(monkeypatch):
    from graphistry.compute.gfql.row.pipeline import RowPipelineMixin

    class CudfLikeFrame(pd.DataFrame):
        __module__ = "cudf"

        @property
        def _constructor(self):
            return CudfLikeFrame

    class Oracle(RowPipelineMixin):
        def __init__(self, frame):
            self.frame = frame

        def _gfql_get_active_table(self):
            return self.frame

        def _gfql_row_table(self, frame):
            return frame

    fake_cudf = types.ModuleType("cudf")
    created_dtypes = []

    def make_series(values, dtype):
        created_dtypes.append(dtype)
        return pd.Series(values, dtype=dtype)

    fake_cudf.Series = make_series
    monkeypatch.setitem(sys.modules, "cudf", fake_cudf)

    for func, dtype, expected in [
        ("sum", "int64", 0),
        ("sum", "float64", 0.0),
        ("mean", "int64", None),
    ]:
        frame = CudfLikeFrame({"id": pd.Series([], dtype="int64"), "value": pd.Series([], dtype=dtype)})
        out = Oracle(frame).group_by([], [("answer", func, "value")])
        assert out["answer"].tolist() == [expected]
        expected_dtype = dtype if func == "sum" else "float64"
        assert created_dtypes[-1] == expected_dtype


def test_reentry_dtype_restore_handles_nullable_join_result(monkeypatch):
    from graphistry.compute.gfql.cypher.reentry import execution
    from graphistry.compute.gfql.cypher.reentry.naming import _reentry_hidden_column_name
    from graphistry.compute.gfql.cypher.reentry_plan import ReentryPlan

    hidden = _reentry_hidden_column_name("score")
    base = graphistry.nodes(pd.DataFrame({"id": [1, 2], "name": ["a", "b"]}), "id")
    prefix = graphistry.nodes(pd.DataFrame({"n": [1], "score": [8]}))
    monkeypatch.setattr(execution, "_serving_engine_base_graph", lambda graph, _engine: graph)
    monkeypatch.setattr(execution, "entity_projection_meta_entry", lambda *_args, **_kwargs: {
        "table": "nodes", "alias": "n", "id_column": "id", "ids": pd.Series([1]),
    })
    monkeypatch.setattr(execution, "aligned_reentry_rows", lambda **_kwargs: (pd.Series([1]), prefix._nodes))
    monkeypatch.setattr(execution, "is_cudf_obj", lambda frame: (
        isinstance(frame, pd.DataFrame) and hidden in frame.columns
    ))
    monkeypatch.setattr(execution, "ordered_left_join", lambda *_args, **_kwargs: pd.DataFrame({
        "id": [1, 2], hidden: pd.Series([8.0, float("nan")], dtype="float64"),
    }))
    monkeypatch.setattr(execution, "_bind_reentry_graph", lambda graph, _rows: graph)
    monkeypatch.setattr(execution, "ordered_reentry_start_nodes", lambda **kwargs: kwargs["node_rows"])

    _, start_nodes = execution.compiled_query_reentry_state(
        base,
        ReentryPlan(reentry_alias_name="n", scalar_columns=("score",)),
        prefix,
        engine="pandas",
    )
    assert str(start_nodes[hidden].dtype) == "Int64"
    values = start_nodes[hidden].tolist()
    assert values[0] == 8
    assert pd.isna(values[1])


def test_graph_only_procedure_normalizes_endpoint_order_on_cpu():
    from graphistry.compute.gfql.cypher.call_procedures import (
        CompiledCypherProcedureCall,
        _align_computed_result_columns,
    )

    graph = graphistry.edges(pd.DataFrame({"dst": [2], "weight": [4], "src": [1]}), "src", "dst")
    call = CompiledCypherProcedureCall(
        procedure="graphistry.cugraph.k_core",
        backend="cugraph",
        result_kind="graph",
        row_kind="graph_only",
    )
    out = _align_computed_result_columns(graph, call)
    assert out._edges.columns.tolist() == ["src", "dst", "weight"]


def test_polars_list_scalar_lowering_covers_gpu_null_context(monkeypatch):
    pl = pytest.importorskip("polars")

    from graphistry.compute.gfql.lazy import ExecutionTarget, target_mode
    from graphistry.compute.gfql.lazy.engine.polars import row_pipeline as rp

    frame = pl.DataFrame({"xs": [[1, 2], [3]], "x": [4, 5]})
    schema_token = rp._SCHEMA.set(dict(frame.schema))
    for expr_text, expected in [
        ("xs + x", [[1, 2, 4], [3, 5]]),
        ("x + xs", [[4, 1, 2], [5, 3]]),
    ]:
        expr = rp.lower_expr_str(expr_text, list(frame.columns))
        assert expr is not None
        assert frame.select(expr.alias("out"))["out"].to_list() == expected
    rp._SCHEMA.reset(schema_token)

    null_frame = pl.DataFrame({"xs": [[1, 2]], "x": pl.Series([None], dtype=pl.String)})
    for expr_text, expected in [
        ("xs + x", [[1, 2, None]]),
        ("x + xs", [[None, 1, 2]]),
    ]:
        token = rp._ALL_NULL_COLUMNS.set(frozenset({"x"}))
        schema_token = rp._SCHEMA.set(dict(null_frame.schema))
        try:
            expr = rp.lower_expr_str(expr_text, list(null_frame.columns))
        finally:
            rp._ALL_NULL_COLUMNS.reset(token)
            rp._SCHEMA.reset(schema_token)
        assert expr is not None
        assert null_frame.select(expr.alias("out"))["out"].to_list() == expected

    with target_mode(ExecutionTarget.GPU):
        graph = graphistry.nodes(null_frame)
        monkeypatch.setattr(rp, "_active_table", lambda _graph: null_frame)
        projected = rp._project_polars(graph, [("joined", "xs + x")], extend=False)
    assert projected is not None
    assert projected._nodes["joined"].to_list() == [[1, 2, None]]


def test_polars_gpu_count_distinct_keeps_pre_26_10_plan(monkeypatch):
    pl = pytest.importorskip("polars")

    from graphistry.compute.gfql.lazy import ExecutionTarget, target_mode
    from graphistry.compute.gfql.lazy.engine.polars.row_pipeline import _agg_expr

    monkeypatch.setattr("graphistry.compute.gfql.cudf_compat.cudf_polars_version", lambda: (25, 10))
    with target_mode(ExecutionTarget.GPU):
        expr = _agg_expr("count_distinct", "value", ["value"], "n", {"value": pl.Int64})
    assert expr is not None
    assert pl.DataFrame({"value": [1, 1, None]}).select(expr.alias("n")).item() == 1
