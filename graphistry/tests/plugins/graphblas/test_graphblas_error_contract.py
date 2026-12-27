"""GraphBLAS algorithms fail with ValueError: direction constraints up front, anything unforeseen caught and logged."""
import importlib
import logging
from typing import Any, Callable

import pandas as pd
import pytest

import graphistry

pytest.importorskip("graphblas.semiring")
pytest.importorskip("graphblas_algorithms")

module = importlib.import_module("graphistry.plugins.graphblas")
algorithms = importlib.import_module("graphistry.plugins.graphblas._algorithms")

# a triangle: 2-regular
TRIANGLE = pd.DataFrame({"s": [0, 1, 2], "d": [1, 2, 0]})


def graph(nodes: int = 3, edges: pd.DataFrame = TRIANGLE) -> Any:
    return graphistry.nodes(pd.DataFrame({"id": pd.Series(range(nodes), dtype="int64")}), "id").edges(edges, "s", "d")


@pytest.mark.parametrize("k,regular", [(2, True), (1, False)])
def test_is_k_regular_runs_at_its_default(k: int, regular: bool) -> None:
    out = graph().compute_graphblas("is_k_regular", params={"k": k})

    assert out._nodes["is_k_regular"].tolist() == [regular]


@pytest.mark.parametrize("alg,params", [("clustering", None), ("average_clustering", None), ("is_k_regular", {"k": 2})])
def test_undirected_only_algorithms_say_so(alg: str, params: Any) -> None:
    with pytest.raises(ValueError, match="requires directed=False"):
        graph().compute_graphblas(alg, directed=True, params=params)


@pytest.mark.parametrize("error", [TypeError("bad type"), KeyError("degrees+"), IndexError("out of range"),
                                   ZeroDivisionError("division by zero")], ids=lambda e: type(e).__name__)
@pytest.mark.parametrize("positional", [True, False], ids=["positional", "keyword"])
def test_an_unforeseen_library_error_becomes_a_logged_value_error(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, error: Exception, positional: bool
) -> None:
    def fail(*args: Any, **kwargs: Any) -> None:
        raise error

    monkeypatch.setattr(algorithms, "_run_algorithm", fail)

    with caplog.at_level(logging.WARNING, logger=module.__name__), pytest.raises(ValueError, match="GraphBLAS clustering cannot run") as raised:
        graph().compute_graphblas("clustering") if positional else graph().compute_graphblas(alg="clustering")

    assert raised.value.__cause__ is error
    assert any("clustering" in record.getMessage() and record.exc_info for record in caplog.records)


@pytest.mark.parametrize("alg,kwargs,nodes,edges", [
    ("is_regular", {}, 0, TRIANGLE.iloc[:0]),
    ("is_connected", {}, 0, TRIANGLE.iloc[:0]),
    ("overall_reciprocity", {}, 3, TRIANGLE.iloc[:0]),
    ("efficiency", {"params": {"u": 0, "v": 0}}, 3, TRIANGLE),
], ids=["IndexError", "null-graph", "empty-graph", "ZeroDivisionError"])
def test_inputs_the_library_cannot_handle_are_value_errors(alg: str, kwargs: dict, nodes: int, edges: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match=f"GraphBLAS {alg}"):
        graph(nodes, edges).compute_graphblas(alg, **kwargs)


@pytest.mark.parametrize("error", [MemoryError("out of memory"), NotImplementedError("no"), ImportError("missing"),
                                   RuntimeError("boom")], ids=lambda e: type(e).__name__)
def test_other_errors_pass_through(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    def fail(*args: Any, **kwargs: Any) -> None:
        raise error

    monkeypatch.setattr(algorithms, "_run_algorithm", fail)

    with pytest.raises(type(error)) as raised:
        graph().compute_graphblas("clustering")

    assert raised.value is error


def test_an_ordinary_value_error_keeps_its_message_and_is_not_logged(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger=module.__name__), pytest.raises(ValueError, match="requires params.k"):
        graph().compute_graphblas("is_k_regular")

    assert caplog.records == []


@pytest.mark.parametrize("alg", ["clustering", "pagerank", "triangles", "adjacency_matrix"])
@pytest.mark.parametrize("kwargs,message", [
    ({"params": "x"}, "params must be a mapping"),
    ({"params": [1]}, "params must be a mapping"),
    ({"weights": -1}, "weights must be a column name or one value per edge"),
], ids=["text-params", "list-params", "scalar-weights"])
def test_wrongly_shaped_arguments_are_named_up_front(
    alg: str, kwargs: dict, message: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger=module.__name__), pytest.raises(ValueError, match=message):
        graph().compute_graphblas(alg, **kwargs)

    assert caplog.records == []


@pytest.mark.parametrize("call", [
    lambda g: g.compute_graphblas("pagerank", dampin=0.5),
    lambda g: g.compute_graphblas(),
], ids=["misspelled-keyword", "missing-alg"])
def test_a_call_that_does_not_fit_the_signature_stays_a_type_error(call: Callable[[Any], Any]) -> None:
    pytest.importorskip("graphblas_algorithms")
    graph = graphistry.edges(pd.DataFrame({"s": ["a"], "d": ["b"]}), "s", "d").materialize_nodes()

    with pytest.raises(TypeError):
        call(graph)


@pytest.mark.parametrize("alg", ["laplacian_matrix", "normalized_laplacian_matrix"])
def test_directed_laplacians_need_weights_and_work_with_them(alg: str) -> None:
    pytest.importorskip("graphblas_algorithms")
    edges = pd.DataFrame({"s": [0, 0, 1], "d": [1, 2, 2], "w": [1.0, 3.0, 4.0]})
    graph = graphistry.edges(edges, "s", "d").materialize_nodes()

    with pytest.raises(ValueError, match="needs weights"):
        graph.compute_graphblas(alg, directed=True)

    out = graph.compute_graphblas(alg, directed=True, weights="w")._edges
    diagonal = out[out["s"] == out["d"]].set_index("s")[alg]
    assert diagonal.loc[0] == (4.0 if alg == "laplacian_matrix" else 1.0)
