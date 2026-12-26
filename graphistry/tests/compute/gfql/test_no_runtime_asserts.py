import ast
from pathlib import Path

import pandas as pd
import pytest

import graphistry
from graphistry.compute.gfql.row.ordering import build_temporal_sort_columns
from graphistry.compute.gfql.row.pipeline import _RowPipelineAdapter

ROOT = Path(__file__).resolve().parents[4]
NO_ASSERT_FILES = [
    "graphistry/compute/chain.py",
    "graphistry/compute/hop.py",
    "graphistry/compute/gfql/row/pipeline.py",
    "graphistry/compute/gfql/row/ordering.py",
    "graphistry/compute/gfql/lazy/engine/polars/chain.py",
    "graphistry/compute/gfql/lazy/engine/polars/degrees.py",
    "graphistry/compute/gfql/lazy/engine/polars/hop_eager.py",
    "graphistry/compute/gfql/lazy/engine/polars/hop_parquet.py",
    "graphistry/compute/gfql/lazy/engine/polars/predicates.py",
    "graphistry/compute/gfql/lazy/engine/polars/row_pipeline.py",
    "graphistry/compute/gfql/lazy/engine/polars/chain_specializations/admission.py",
    "graphistry/compute/gfql/lazy/engine/polars/chain_specializations/hotpaths.py",
    "graphistry/compute/gfql/lazy/engine/polars/chain_specializations/point_rows.py",
    "graphistry/compute/gfql/index/api.py",
    "graphistry/compute/gfql/index/array_bindings.py",
    "graphistry/compute/gfql/index/bindings.py",
    "graphistry/compute/gfql/index/degrees.py",
    "graphistry/compute/gfql/index/property_keys.py",
    "graphistry/compute/gfql/index/traverse.py",
    "graphistry/compute/gfql/cypher/call_procedures.py",
    "graphistry/compute/gfql/cypher/lowering.py",
    "graphistry/compute/gfql/cypher/lowering_aggregates.py",
    "graphistry/compute/gfql/cypher/lowering_alias_guards.py",
    "graphistry/compute/gfql/cypher/lowering_call_graph.py",
    "graphistry/compute/gfql/cypher/lowering_common.py",
    "graphistry/compute/gfql/cypher/lowering_connected_join.py",
    "graphistry/compute/gfql/cypher/lowering_expr_validation.py",
    "graphistry/compute/gfql/cypher/lowering_expressions.py",
    "graphistry/compute/gfql/cypher/lowering_logical_plan.py",
    "graphistry/compute/gfql/cypher/lowering_match_stages.py",
    "graphistry/compute/gfql/cypher/lowering_optional_match.py",
    "graphistry/compute/gfql/cypher/lowering_ordering.py",
    "graphistry/compute/gfql/cypher/lowering_patterns.py",
    "graphistry/compute/gfql/cypher/lowering_row_stages.py",
    "graphistry/compute/gfql/cypher/lowering_types.py",
    "graphistry/compute/gfql/cypher/lowering_where.py",
    "graphistry/compute/gfql/cypher/parser.py",
    "graphistry/compute/gfql/cypher/procedures/common.py",
    "graphistry/compute/gfql/cypher/procedures/networkx.py",
    "graphistry/compute/gfql/cypher/reentry/compiletime.py",
    "graphistry/compute/gfql/cypher/reentry/rewrite.py",
    "graphistry/compute/gfql/frontends/cypher/binder.py",
]


@pytest.mark.parametrize("relative", NO_ASSERT_FILES)
def test_runtime_checks_do_not_use_assert(relative):
    """`python -O` strips assert statements, so runtime checks here must raise explicitly."""
    tree = ast.parse((ROOT / relative).read_text(encoding="utf-8"))
    lines = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert lines == [], f"{relative}: replace assert with an explicit raise at lines {lines}"


def test_temporal_sort_unknown_mode_raises():
    frame = pd.DataFrame({"t": ['time("12:00")']})
    with pytest.raises(RuntimeError, match="'not_a_mode' must parse date fields"):
        build_temporal_sort_columns(
            frame, "t", "k", "not_a_mode",
            null_mask_fn=lambda df, value: value.isna(),
            fresh_col_name_fn=lambda columns, prefix: prefix,
        )


def test_row_pipeline_adapter_bind_without_graph_raises():
    adapter = _RowPipelineAdapter(graphistry.nodes(pd.DataFrame({"id": [1]}), "id"))
    adapter._g = None
    with pytest.raises(RuntimeError, match="no graph bound"):
        adapter.bind()
