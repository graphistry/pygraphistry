"""With tracing on, every keyword of a traced function reaches its span-attribute callback."""
import ast
import importlib
import inspect
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Tuple

import pandas as pd
import pytest

import graphistry
from graphistry.compute.ast import n
from graphistry.feature_utils import FeatureMixin, _featurize_otel_attrs
from graphistry.PlotterBase import PlotterBase, _plot_otel_attrs, _upload_otel_attrs

chain_mod = importlib.import_module("graphistry.compute.chain")
gfql_mod = importlib.import_module("graphistry.compute.gfql_unified")
hop_mod = importlib.import_module("graphistry.compute.hop")
otel = importlib.import_module("graphistry.otel")

Spans = List[Tuple[str, Dict[str, Any]]]

TRACED: Dict[str, Tuple[Callable[..., Any], Callable[..., Any]]] = {
    "chain": (chain_mod.chain, chain_mod._chain_otel_attrs),
    "gfql": (gfql_mod.gfql, gfql_mod._gfql_otel_attrs),
    "hop": (hop_mod.hop, hop_mod._hop_otel_attrs),
    "upload": (PlotterBase.upload, _upload_otel_attrs),
    "plot": (PlotterBase.plot, _plot_otel_attrs),
    "featurize": (FeatureMixin.featurize, _featurize_otel_attrs),
}
#: Decorated in source but not wrapped at run time: the decorator sits on an ``@overload`` (#3170 moves it).
DECORATED_ON_AN_OVERLOAD = {"umap"}


@pytest.fixture
def spans(monkeypatch: pytest.MonkeyPatch) -> Spans:
    """Spans opened while tracing is on, recorded in process."""
    recorded: Spans = []

    class Tracer:
        @contextmanager
        def start_as_current_span(self, name: str) -> Iterator[Any]:
            attrs: Dict[str, Any] = {}
            recorded.append((name, attrs))
            yield type("Span", (), {"set_attribute": staticmethod(attrs.__setitem__)})()

    monkeypatch.setattr(otel, "_get_tracer", lambda: Tracer())
    monkeypatch.setattr(otel, "_otel_enabled_override", True)
    monkeypatch.setattr(otel, "_otel_detail_override", True)
    return recorded


@pytest.mark.parametrize("name", list(TRACED))
def test_the_attribute_callback_accepts_every_parameter_of_its_traced_function(name: str) -> None:
    traced, callback = TRACED[name]
    assert inspect.unwrap(traced) is not traced
    accepted = inspect.signature(callback).parameters
    takes_any = any(param.kind is param.VAR_KEYWORD for param in accepted.values())
    missing = [param for param in inspect.signature(traced).parameters if param not in accepted and not takes_any]
    assert missing == []


def test_every_traced_function_is_listed() -> None:
    root = Path(graphistry.__file__).resolve().parent
    found = set()
    for path in root.rglob("*.py"):
        if "tests" in path.relative_to(root).parts or path.name == "otel.py":
            continue
        for node in ast.walk(ast.parse(path.read_bytes(), str(path))):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for decorator in node.decorator_list:
                target = decorator.func if isinstance(decorator, ast.Call) else decorator
                if (isinstance(target, ast.Name) and target.id == "otel_traced") or (
                        isinstance(target, ast.Attribute) and target.attr == "otel_traced"):
                    found.add(node.name)
    assert found == set(TRACED) | DECORATED_ON_AN_OVERLOAD


@pytest.mark.parametrize("name", list(TRACED))
def test_the_attribute_callback_binds_positional_arguments_to_the_same_names(name: str) -> None:
    traced, callback = TRACED[name]
    accepted = inspect.signature(callback).parameters.values()
    wanted = inspect.signature(traced).parameters
    positional = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    if not any(param.kind is param.VAR_POSITIONAL for param in accepted):
        passed = [key for key, param in wanted.items() if param.kind in positional]
        assert [param.name for param in accepted if param.kind in positional][:len(passed)] == passed
    required = [param.name for param in accepted if param.kind in positional and param.default is param.empty]
    assert all(key in wanted and wanted[key].default is inspect.Parameter.empty for key in required)


@pytest.mark.parametrize("method, span, kwargs", [
    ("gfql", "gfql.run", {"validate": True}),
    ("gfql", "gfql.run", {"shortest_path_backend": "auto"}),
    ("gfql", "gfql.run", {"strict": "strict"}),
    ("chain", "gfql.chain", {"strict": "strict"}),
], ids=["gfql validate", "gfql shortest_path_backend", "gfql strict", "chain strict"])
def test_a_traced_call_given_the_keyword_returns_the_same_rows_and_spans(spans: Spans, method: str, span: str, kwargs: Dict[str, Any]) -> None:
    graph = graphistry.nodes(pd.DataFrame({"id": [0, 1]}), "id").edges(pd.DataFrame({"src": [0], "dst": [1]}), "src", "dst")
    query: Any = "MATCH (a) RETURN a.id AS x ORDER BY x" if method == "gfql" else [n()]
    call: Callable[..., Any] = graph.gfql if method == "gfql" else graph.chain
    expected = call(query, engine="pandas")._nodes
    reference = list(spans)
    assert any(name == span and attrs for name, attrs in reference)
    spans.clear()
    actual = call(query, engine="pandas", **kwargs)._nodes
    pd.testing.assert_frame_equal(actual, expected)
    assert spans == reference


def test_a_traced_gfql_call_on_polars_frames_runs_without_any_keyword(spans: Spans) -> None:
    pl = pytest.importorskip("polars")
    graph = graphistry.nodes(pl.DataFrame({"id": [0, 1]}), "id").edges(pl.DataFrame({"src": [0], "dst": [1]}), "src", "dst")
    assert graph.gfql("MATCH (a) RETURN a.id AS x ORDER BY x")._nodes.rows() == [(0,), (1,)]
    assert "gfql.run" in [name for name, _ in spans]
    spans.clear()
    assert graph.gfql([n()])._nodes.height == 2
    assert "gfql.run" in [name for name, _ in spans]
