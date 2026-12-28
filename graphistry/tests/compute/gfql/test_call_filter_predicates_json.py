"""Predicates inside a call's filters survive JSON, as they do in n() and e_forward()."""

from __future__ import annotations

import json
from typing import Any, List, Tuple

import pandas as pd
import pytest

import graphistry
from graphistry import contains, gt, is_in, n
from graphistry.compute.ast import ASTCall, call, rows, where_rows
from graphistry.compute.chain import Chain
from graphistry.compute.predicates.ASTPredicate import ASTPredicate

ENGINES = ["pandas", "polars", "cudf", "polars-gpu"]
NODES = pd.DataFrame({"id": [0, 1, 2], "i": [0, 1, 2], "s": ["a", "b", "ab"]})
EDGES = pd.DataFrame({"s": [0, 1], "d": [1, 2], "w": [1, 5]})


def _frame(df: pd.DataFrame, engine: str) -> Any:
    if engine in ("polars", "polars-gpu"):
        return pytest.importorskip("polars").from_pandas(df)
    return pytest.importorskip("cudf").from_pandas(df) if engine == "cudf" else df


def _run(query: Any, engine: str) -> Tuple[List[int], List[int]]:
    if engine == "polars-gpu":
        pytest.importorskip("cudf_polars")
    graph = graphistry.nodes(_frame(NODES, engine), "id").edges(_frame(EDGES, engine), "s", "d")
    out = graph.gfql(query, engine=engine)
    return sorted(out._nodes["id"].to_list()), sorted(out._edges["w"].to_list()) if len(out._edges) else []


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("function,params,node_ids,weights", [
    ("filter_nodes_by_dict", {"filter_dict": {"i": gt(0)}}, [1, 2], [1, 5]),
    ("filter_edges_by_dict", {"filter_dict": {"w": gt(1)}}, [0, 1, 2], [5]),
    ("hop", {"hops": 1, "edge_match": {"w": gt(1)}}, [1, 2], [5]),
    ("hop", {"hops": 1, "source_node_match": {"i": gt(0)}}, [1, 2], [5]),
    ("hop", {"hops": 1, "destination_node_match": {"i": is_in([2])}}, [1, 2], [5]),
], ids=["filter_nodes", "filter_edges", "hop_edge", "hop_source", "hop_destination"])
def test_same_result_after_json(function: str, params: Any, node_ids: List[int], weights: List[int], engine: str) -> None:
    query = Chain([call(function, params)])
    assert _run(query, engine) == (node_ids, weights)
    text = json.dumps(query.to_json())
    again = Chain.from_json(json.loads(text))
    assert _run(again, engine) == (node_ids, weights)
    assert json.dumps(again.to_json()) == text


@pytest.mark.parametrize("engine", ["pandas", "cudf"])
def test_where_rows_after_json(engine: str) -> None:
    query = Chain([n(), rows(), where_rows({"i": gt(0), "s": contains("a")})])
    again = Chain.from_json(json.loads(json.dumps(query.to_json())))
    assert _run(query, engine) == _run(again, engine) == ([2], [])


@pytest.mark.parametrize("engine", ["pandas", "cudf"])
def test_where_rows_json_of_the_wire_protocol_docs(engine: str) -> None:
    wire = {"type": "Call", "function": "where_rows", "params": {"filter_dict": {"i": {"type": "GE", "val": 1}}}}
    assert _run([n(), rows(), ASTCall.from_json(wire)], engine)[0] == [1, 2]
    assert ASTCall.from_json(wire).to_json() == wire


def test_to_json_leaves_the_call_alone() -> None:
    op = call("filter_nodes_by_dict", {"filter_dict": {"i": gt(0), "s": "a"}})
    assert op.to_json()["params"]["filter_dict"]["s"] == "a"
    assert isinstance(op.params["filter_dict"]["i"], ASTPredicate)


def test_other_dict_params_are_not_read_as_predicates() -> None:
    params = {"alg": "pagerank", "params": {"type": "GT", "val": 1}}
    assert ASTCall.from_json({"type": "Call", "function": "compute_igraph", "params": params}).params == params
