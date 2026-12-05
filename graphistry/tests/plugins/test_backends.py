from types import SimpleNamespace

import pandas as pd
import pytest

import graphistry
import graphistry.plugins.backends as backend_module
import graphistry.plugins.dispatch as dispatch
from graphistry.compute.exceptions import GFQLValidationError
from graphistry.compute.gfql.cypher import compile_cypher


def test_available_backends_is_ordered_and_hides_details_by_default(monkeypatch):
    def fake_import(name):
        if name == "scipy":
            raise ImportError("/private/runtime/path")
        return SimpleNamespace(__version__="test-version")

    monkeypatch.setattr(backend_module, "import_module", fake_import)
    monkeypatch.setattr(backend_module, "version", lambda _distribution: "test-version")

    records = graphistry.backends()
    assert [record["backend"] for record in records] == [
        "cugraph", "graphblas", "scipy", "networkit", "igraph"
    ]
    assert records[2] == {"backend": "scipy", "status": "unavailable"}
    assert all(set(record) == {"backend", "status"} for record in records)

    detailed = graphistry.backends(include_details=True)
    assert detailed[0]["version"] == "test-version"
    assert detailed[2]["reason"] == "ImportError: /private/runtime/path"


def test_plotter_backend_helper_matches_module_helper(monkeypatch):
    monkeypatch.setattr(
        backend_module,
        "import_module",
        lambda name: SimpleNamespace(__version__="test-version"),
    )
    graph = graphistry.bind(nodes=pd.DataFrame({"id": [1]}), node="id")
    assert graph.available_backends() == graphistry.backends()


def test_cypher_backends_procedure_returns_only_public_capabilities(monkeypatch):
    records = [
        {"backend": "cugraph", "status": "unavailable"},
        {"backend": "graphblas", "status": "available"},
        {"backend": "scipy", "status": "available"},
        {"backend": "networkit", "status": "unavailable"},
        {"backend": "igraph", "status": "available"},
    ]
    monkeypatch.setattr(backend_module, "available_backends", lambda: records)
    graph = graphistry.bind(nodes=pd.DataFrame({"id": [1]}), node="id")

    result = graph.gfql("CALL graphistry.backends()", language="cypher")

    assert list(result._nodes.columns) == ["backend", "status"]
    assert result._nodes.to_dict("records") == records
    assert "version" not in result._nodes.columns
    assert "reason" not in result._nodes.columns


def test_remote_backends_call_rejects_details_argument():
    with pytest.raises(GFQLValidationError):
        compile_cypher("CALL graphistry.backends({include_details: true})")


def test_missing_explicit_pagerank_backend_raises_sanitized_gfql_error(monkeypatch):
    graph = graphistry.bind(
        edges=pd.DataFrame({"src": [1], "dst": [2]}),
        source="src",
        destination="dst",
    )
    monkeypatch.setattr(dispatch, "_available_backends", lambda: ("scipy",))

    def missing_dependency(**kwargs):
        raise ImportError("/private/runtime/path")

    monkeypatch.setattr(graph, "compute_scipy", missing_dependency)
    with pytest.raises(GFQLValidationError) as error:
        dispatch.compute_pagerank(graph, backend="scipy", engine="pandas")

    assert "scipy" in str(error.value)
    assert "/private/runtime/path" not in str(error.value)
    assert error.value.__cause__ is not None
