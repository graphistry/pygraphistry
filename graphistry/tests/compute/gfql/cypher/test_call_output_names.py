"""``out_col`` cannot take the name of an identifier column in a CALL result."""

from typing import Any, Dict, List
from unittest.mock import patch

import pandas as pd
import pytest

import graphistry
from graphistry.Engine import is_polars_df
from graphistry.compute.exceptions import ErrorCode, GFQLValidationError
from graphistry.compute.gfql.cypher.api import compile_cypher
from graphistry.tests.gpu_lanes import skip_unless_cudf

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


EDGES = [("a", "b"), ("a", "b"), ("b", "c")]


def _graph(engine: str = "pandas"):
    return graphistry.nodes(_frame(pd.DataFrame({"id": ["a", "b", "c"]}), engine), "id").edges(
        _frame(pd.DataFrame(EDGES, columns=["s", "d"]), engine), "s", "d"
    )


COLLISIONS = [
    ("connected_components", "nodeId"),
    ("pagerank", "nodeId"),
    ("edge_betweenness_centrality", "source"),
    ("edge_betweenness_centrality", "destination"),
]


@pytest.mark.parametrize("engine", FRAME_ENGINES)
@pytest.mark.parametrize(("procedure", "out_col"), COLLISIONS)
@pytest.mark.parametrize("form", ["default", "aliased", "parameter", "write"])
def test_networkx_out_col_cannot_replace_an_identifier(engine, procedure, out_col, form) -> None:
    pytest.importorskip("networkx")
    query = {
        "default": f"CALL graphistry.nx.{procedure}({{out_col: '{out_col}'}})",
        "aliased": f"CALL graphistry.nx.{procedure}({{out_col: '{out_col}'}}) YIELD {out_col} AS x RETURN x",
        "parameter": f"CALL graphistry.nx.{procedure}({{out_col: $name}})",
        "write": f"CALL graphistry.nx.{procedure}.write({{out_col: '{out_col}'}})",
    }[form]
    module = "graphistry.compute.gfql.cypher.procedures.networkx"
    with patch(f"{module}._networkx_graph") as convert, patch(f"{module}._networkx_algorithm_result") as run:
        with pytest.raises(GFQLValidationError) as exc_info:
            _graph(engine).gfql(query, params={"name": out_col}, engine=engine)
    convert.assert_not_called()
    run.assert_not_called()
    assert exc_info.value.code == ErrorCode.E108
    assert exc_info.value.context["field"] == "call.args.out_col"
    assert exc_info.value.context["value"] == out_col


@pytest.mark.parametrize(
    "call",
    [
        "graphistry.igraph.pagerank({out_col: 'nodeId'})",
        "graphistry.scipy.pagerank({out_col: 'nodeId'})",
        "graphistry.cugraph.pagerank({out_col: 'nodeId'})",
        "graphistry.cugraph.edge_betweenness_centrality({out_col: 'source'})",
        "graphistry.pagerank({out_col: 'nodeId'})",
    ],
)
def test_row_calls_of_other_backends_reject_the_same_collision(call) -> None:
    with pytest.raises(GFQLValidationError) as exc_info:
        compile_cypher(f"CALL {call}")
    assert exc_info.value.context["field"] == "call.args.out_col"


@pytest.mark.parametrize(
    "call",
    [
        "graphistry.igraph.pagerank.write({out_col: 'nodeId'})",
        "graphistry.nx.pagerank({out_col: 'source'})",
        "graphistry.nx.pagerank({out_col: null})",
        "graphistry.nx.edge_betweenness_centrality({out_col: 'nodeId'})",
        "graphistry.nx.k_core.write()",
        "graphistry.nx.hits()",
    ],
)
def test_names_that_do_not_collide_still_compile(call) -> None:
    compile_cypher(f"CALL {call}")


@pytest.mark.parametrize("engine", FRAME_ENGINES)
def test_identifiers_survive_custom_names_and_aliases(engine) -> None:
    pytest.importorskip("networkx")
    nodes = _graph(engine).gfql(
        "CALL graphistry.nx.connected_components({directed: false, out_col: 'comp'}) "
        "YIELD nodeId AS comp, comp AS nodeId RETURN comp, nodeId",
        engine=engine,
    )._nodes
    assert is_polars_df(nodes) == (engine == "polars")
    assert _records(nodes) == [{"comp": name, "nodeId": 0} for name in "abc"]

    edges = _graph(engine).gfql(
        "CALL graphistry.nx.edge_betweenness_centrality({out_col: 'score'}) "
        "YIELD source AS s, destination AS d, score AS source RETURN s, d, source",
        engine=engine,
    )._nodes
    rows = _records(edges)
    assert [(row["s"], row["d"]) for row in rows] == EDGES
    assert [row["source"] for row in rows] == pytest.approx([1 / 3] * 3)


@pytest.mark.parametrize(
    "call, params",
    [
        ("graphistry.nx.pagerank({out_col: 123})", None),
        ("graphistry.nx.pagerank.write({out_col: false})", None),
        ("graphistry.nx.edge_betweenness_centrality({out_col: $col})", {"col": 123}),
    ],
)
def test_networkx_out_col_that_is_not_text_is_rejected(call, params) -> None:
    with pytest.raises(GFQLValidationError) as exc_info:
        compile_cypher(f"CALL {call}", params=params)
    assert exc_info.value.code == ErrorCode.E108
    assert exc_info.value.context["field"] == "call.args.out_col"
