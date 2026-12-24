"""The ``directed`` option of ``CALL graphistry.nx.*``: omitted, true, false or an error."""

from typing import Any, Dict, List
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import graphistry
from graphistry.Engine import is_polars_df
from graphistry.compute.exceptions import ErrorCode, GFQLValidationError
from graphistry.compute.gfql.cypher.call_procedures import CompiledCypherProcedureCall
from graphistry.compute.gfql.cypher.procedures.networkx import (
    NETWORKX_PROCEDURES,
    execute_networkx_graph_call,
    networkx_edge_rows,
    networkx_node_rows,
)
from graphistry.tests.gpu_lanes import skip_unless_cudf

pytest.importorskip("networkx")

FRAME_ENGINES = ["pandas", "polars", "cudf"]


def _frame(pdf: pd.DataFrame, engine: str):
    if engine == "polars":
        return pytest.importorskip("polars").from_pandas(pdf)
    if engine == "cudf":
        skip_unless_cudf()
        import cudf

        return cudf.from_pandas(pdf)
    return pdf


def _records(frame: Any) -> List[Dict[str, Any]]:
    if is_polars_df(frame):
        return frame.to_dicts()
    if not isinstance(frame, pd.DataFrame):
        frame = frame.to_pandas()
    return frame.to_dict(orient="records")


NODES = ["a", "b", "c", "isolate"]
PATH = [("a", "b"), ("b", "c")]
REVERSED_PATH = [("b", "a"), ("c", "b")]


def _graph(engine: str = "pandas", edges=PATH):
    return graphistry.nodes(_frame(pd.DataFrame({"id": NODES}), engine), "id").edges(
        _frame(pd.DataFrame(edges, columns=["s", "d"]), engine), "s", "d"
    )


def _expected_pagerank(edges, directed: bool) -> Dict[str, float]:
    size = len(NODES)
    links = np.zeros((size, size))
    for source, destination in edges:
        links[NODES.index(destination), NODES.index(source)] = 1
        if not directed:
            links[NODES.index(source), NODES.index(destination)] = 1
    degrees = links.sum(axis=0)
    transitions = np.where(degrees > 0, links / np.where(degrees > 0, degrees, 1), 1 / size)
    scores = np.linalg.solve(np.eye(size) - 0.85 * transitions, np.full(size, 0.15 / size))
    return dict(zip(NODES, scores))


@pytest.mark.parametrize("engine", FRAME_ENGINES)
@pytest.mark.parametrize("edges", [PATH, REVERSED_PATH], ids=["path", "reversed"])
@pytest.mark.parametrize(
    ("options", "params", "directed"),
    [
        ("", None, True),
        ("{directed: true}", None, True),
        ("{directed: false}", None, False),
        ("{directed: $directed}", {"directed": True}, True),
        ("{directed: $directed}", {"directed": False}, False),
    ],
)
def test_pagerank_honors_directed(engine, edges, options, params, directed) -> None:
    result = _graph(engine, edges).gfql(
        f"CALL graphistry.nx.pagerank({options}) YIELD nodeId, pagerank RETURN nodeId, pagerank",
        params=params,
        engine=engine,
    )
    assert is_polars_df(result._nodes) == (engine == "polars")
    scores = {row["nodeId"]: row["pagerank"] for row in _records(result._nodes)}
    assert scores == pytest.approx(_expected_pagerank(edges, directed), abs=1e-4)


INVALID = [None, 0, 1, 0.5, "false", "", [True]]
LITERALS = ["null", "0", "1", "0.5", "'false'", "''", "[true]"]


def _assert_rejected_before_any_work(query: str, value: object, engine: str, **kwargs) -> None:
    module = "graphistry.compute.gfql.cypher.procedures.networkx"
    with patch(f"{module}._networkx_graph") as convert, patch(f"{module}._networkx_algorithm_result") as run:
        with pytest.raises(GFQLValidationError) as exc_info:
            _graph(engine).gfql(query, engine=engine, **kwargs)
    convert.assert_not_called()
    run.assert_not_called()
    assert exc_info.value.code == ErrorCode.E108
    assert exc_info.value.context["field"] == "call.args.directed"
    assert exc_info.value.context.get("value") == value


@pytest.mark.parametrize("engine", FRAME_ENGINES)
@pytest.mark.parametrize(("literal", "value"), list(zip(LITERALS, INVALID)))
def test_non_boolean_directed_is_rejected(engine, literal, value) -> None:
    _assert_rejected_before_any_work(f"CALL graphistry.nx.pagerank({{directed: {literal}}})", value, engine)
    _assert_rejected_before_any_work(
        "CALL graphistry.nx.pagerank({directed: $directed})", value, engine, params={"directed": value}
    )


@pytest.mark.parametrize("procedure", sorted(NETWORKX_PROCEDURES))
def test_every_networkx_procedure_rejects_null_directed(procedure) -> None:
    _assert_rejected_before_any_work(
        f"CALL graphistry.nx.{procedure}.write({{directed: null}})", None, "pandas"
    )


def _built_call(row_kind: str, **call_params: object) -> CompiledCypherProcedureCall:
    algorithm = {"node": "pagerank", "edge": "edge_betweenness_centrality", "graph_only": "k_core"}[row_kind]
    return CompiledCypherProcedureCall(
        procedure=f"graphistry.nx.{algorithm}",
        backend="networkx",
        algorithm=algorithm,
        call_params=dict(call_params),
        result_kind="graph" if row_kind == "graph_only" else "rows",
        row_kind=row_kind,
    )


_ROW_ROUTES = [(networkx_node_rows, "node"), (networkx_edge_rows, "edge"), (execute_networkx_graph_call, "graph_only")]


@pytest.mark.parametrize(("run", "row_kind"), _ROW_ROUTES, ids=["node-rows", "edge-rows", "graph-call"])
@pytest.mark.parametrize("value", [None, 0, 1, np.True_, "true"], ids=["none", "zero", "one", "numpy-bool", "text"])
def test_directly_built_call_rejects_non_boolean_directed(run, row_kind, value) -> None:
    module = "graphistry.compute.gfql.cypher.procedures.networkx"
    with patch(f"{module}._networkx_graph") as convert:
        with pytest.raises(GFQLValidationError) as exc_info:
            run(_graph("pandas"), _built_call(row_kind, directed=value))
    convert.assert_not_called()
    assert exc_info.value.code == ErrorCode.E108
    assert exc_info.value.context["field"] == "call.args.directed"


@pytest.mark.parametrize(("run", "row_kind"), _ROW_ROUTES, ids=["node-rows", "edge-rows", "graph-call"])
@pytest.mark.parametrize("value", [None, [("alpha", 0.5)], "alpha"], ids=["none", "pairs", "text"])
def test_directly_built_call_rejects_params_that_are_not_a_map(run, row_kind, value) -> None:
    module = "graphistry.compute.gfql.cypher.procedures.networkx"
    with patch(f"{module}._networkx_graph") as convert:
        with pytest.raises(GFQLValidationError) as exc_info:
            run(_graph("pandas"), _built_call(row_kind, params=value))
    convert.assert_not_called()
    assert exc_info.value.context["field"] == "call.args.params"
    assert exc_info.value.code == ErrorCode.E108
