"""A float64 indexed query must not alter a later round() result's zero sign."""
from graphistry.tests.gpu_lanes import CUDF_LANE

import os
from pathlib import Path
import subprocess
import sys

import pytest


_ORDER_REPRO = r"""
import math
import sys

import pandas as pd
import graphistry
from graphistry.Engine import Engine, df_to_engine
from graphistry.compute.gfql.index import index_trace, with_index_policy

engine, order = sys.argv[1:3]
nodes = pd.DataFrame({"id": [0, 1], "value": pd.Series([-0.0, 1.0], dtype="float64")})
nodes = df_to_engine(nodes, Engine(engine))
indexed_graph = graphistry.nodes(nodes, "id").create_index(
    "node_prop", column="value", engine=engine
)

def index_query():
    with index_trace() as steps:
        result = with_index_policy(indexed_graph, "force").filter_nodes_by_dict(
            {"value": -0.0}, engine=engine
        )
    assert len(result._nodes) == 1
    assert any(step.get("op") == "property_lookup" and step.get("path") == "index" for step in steps)

def round_query(input_value, precision):
    graph = graphistry.nodes(pd.DataFrame({"id": [0], "value": [input_value]}), "id")
    result = graph.gfql(
        f"MATCH (n) RETURN round(n.value, {precision}) AS x", engine=engine
    )._nodes
    value = float(result["x"][0] if engine in {"polars", "polars-gpu"} else result["x"].iloc[0])
    assert math.copysign(1.0, value) == 1.0, (engine, input_value, precision, value)

def round_queries():
    round_query(-0.04, 1)
    round_query(-0.0, 400)

if order == "index-first":
    index_query()
    round_queries()
else:
    round_queries()
    index_query()
"""


@pytest.mark.parametrize("engine", ["cudf", "pandas", "polars", "polars-gpu"])
def test_float64_index_and_round_preserve_positive_zero_in_both_orders(engine):
    if engine == "cudf":
        if not CUDF_LANE:
            pytest.skip("cuDF process-state case runs in the GPU lane")
        pytest.importorskip("cudf")
    elif engine in {"polars", "polars-gpu"}:
        pytest.importorskip("polars")
        if engine == "polars-gpu":
            pytest.importorskip("cudf")
            pytest.importorskip("cudf_polars")
            from graphistry.compute.gfql.lazy import polars_gpu_available

            if not polars_gpu_available():
                pytest.skip("polars-gpu execution is unavailable")

    root = Path(__file__).resolve().parents[5]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        item for item in (str(root), env.get("PYTHONPATH", "")) if item
    )
    for order in ("index-first", "round-first"):
        result = subprocess.run(
            [sys.executable, "-c", _ORDER_REPRO, engine, order],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert result.returncode == 0, (
            f"{engine} {order} failed\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
