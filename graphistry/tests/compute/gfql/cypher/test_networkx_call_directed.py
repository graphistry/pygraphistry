"""The ``directed`` option of ``CALL graphistry.nx.*``: omitted, true, false or an error."""

from typing import Any, Dict, List
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import graphistry
from graphistry.Engine import is_polars_df
from graphistry.compute.exceptions import ErrorCode, GFQLValidationError
from graphistry.compute.gfql.cypher.procedures.networkx import NETWORKX_PROCEDURES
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
