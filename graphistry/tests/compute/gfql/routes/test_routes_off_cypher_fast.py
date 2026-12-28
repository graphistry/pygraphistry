"""``routes_off(["cypher-fast"])`` turns off every Cypher fast path the dispatcher tries, without ``GFQL_ROUTES_OFF``."""
import ast
import importlib
import inspect

import pytest

import graphistry
import graphistry.compute.gfql_unified as unified
from graphistry.tests.compute.gfql.engagement import fast_path_decisions
from graphistry.tests.compute.gfql.routes import switch
from graphistry.tests.compute.gfql.routes.switch import routes_off

pl = pytest.importorskip("polars")

TWO_HOP = "MATCH (a {id: 0})-[r {rel: 'F'}]->(b)-[q {rel: 'F'}]->(c) RETURN DISTINCT c.id AS i"
CONVERGING = (
    "MATCH (a)-[e1 {rel: 'F'}]->(x)<-[e2 {rel: 'F'}]-(b) "
    "WHERE a.id IN [0] AND b.id IN [0, 2] "
    "RETURN DISTINCT x.id AS i ORDER BY i LIMIT 1000"
)
SHAPES = [(TWO_HOP, "seeded_lazy_two_hop", [2]), (CONVERGING, "seeded_lazy_converging", [1, 3])]
IDS = ["two_hop", "converging"]


def _graph():
    nodes = pl.DataFrame({"id": [0, 1, 2, 3]}).lazy()
    edges = pl.DataFrame({"src": [0, 1, 2, 0, 2], "dst": [1, 2, 1, 3, 3], "rel": ["F"] * 5}).lazy()
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


def _ids(g, query):
    return sorted(g.gfql(query, engine="polars")._nodes.lazy().collect()["i"].to_list())


@pytest.fixture
def no_env_routes_off(monkeypatch):
    monkeypatch.delenv("GFQL_ROUTES_OFF", raising=False)


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("query, seam, want", SHAPES, ids=IDS)
def test_route_serves_by_default(no_env_routes_off, query, seam, want):
    g = _graph()
    assert fast_path_decisions(g, query, engine="polars").get(seam) is True
    assert _ids(g, query) == want


@pytest.mark.parametrize("query, seam, want", SHAPES, ids=IDS)
def test_routes_off_turns_the_route_off(no_env_routes_off, query, seam, want):
    g = _graph()
    with routes_off(["cypher-fast"]):
        assert fast_path_decisions(g, query, engine="polars").get(seam) is not True
        assert _ids(g, query) == want


def _fast_path_callees():
    """Names each ``_try_fast(..., lambda: name(...))`` in the dispatcher calls, with the module
    the dispatcher resolves them from: the module of a call-time import, else ``gfql_unified``."""
    tree = ast.parse(inspect.getsource(unified))
    local_imports, callees = {}, set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for inner in ast.walk(node):
                if isinstance(inner, ast.ImportFrom) and inner.module:
                    for alias in inner.names:
                        local_imports[alias.asname or alias.name] = inner.module
        if (
            isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_try_fast"
            and len(node.args) == 2 and isinstance(node.args[1], ast.Lambda)
            and isinstance(node.args[1].body, ast.Call) and isinstance(node.args[1].body.func, ast.Name)
        ):
            callees.add(node.args[1].body.func.id)
    return {name: local_imports.get(name, unified.__name__) for name in sorted(callees)}


def test_routes_off_covers_every_dispatcher_fast_path():
    callees = _fast_path_callees()
    assert {"try_execute_seeded_lazy_two_hop", "try_execute_seeded_converging_two_hop"} <= set(callees)
    with routes_off(["cypher-fast"]):
        missed = [
            f"{module}.{name}" for name, module in callees.items()
            if getattr(importlib.import_module(module), name) is not switch._none
        ]
    assert missed == []
