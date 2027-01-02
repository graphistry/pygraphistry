"""A node alias named after a node column adds no extra columns to an op-list match."""
import pandas as pd
import pytest

import graphistry
from graphistry import e_forward, n
from graphistry.compute.ast import rows, select

from .polars_test_utils import to_pandas_any
from .test_endpoint_closure_matrix import ALL_ENGINES, _frame, _require_engine

pytest.importorskip("polars")


@pytest.fixture(params=ALL_ENGINES)
def engine(request):
    _require_engine(request.param)
    return request.param


def _graph(engine, nodes=None):
    if nodes is None:
        nodes = pd.DataFrame({"id": [1, 2], "flag": ["a", "b"]})
    edges = pd.DataFrame({"src": [1], "dst": [2]})
    return graphistry.nodes(_frame(nodes, engine), "id").edges(_frame(edges, engine), "src", "dst")


def _run(engine, query, nodes=None, **kwargs):
    return to_pandas_any(_graph(engine, nodes).gfql(query, engine=engine, **kwargs)._nodes)


@pytest.mark.parametrize("query,ids", [
    ([n(name="flag")], [1, 2]),
    ([n({"id": 2}, name="flag")], [2]),
    ([n({"flag": "a"}, name="flag")], [1]),
    ([n(name="flag"), e_forward(), n()], [1, 2]),
])
def test_alias_named_after_a_column_adds_no_columns(engine, query, ids):
    out = _run(engine, query)
    assert sorted(out.columns) == ["flag", "id"]
    assert sorted(out["id"].tolist()) == ids


def test_seeded_match_adds_no_columns(engine):
    g = _graph(engine)
    seeds = _frame(pd.DataFrame({"id": [2]}), engine)
    out = to_pandas_any(g.chain([n(name="flag")], engine=engine, start_nodes=seeds)._nodes)
    assert sorted(out.columns) == ["flag", "id"]
    assert out["id"].tolist() == [2]


@pytest.mark.parametrize("column", ["flag.id", "flag.flag"])
def test_user_column_with_a_dotted_name_keeps_its_values(engine, column):
    nodes = pd.DataFrame({"id": [1, 2], "flag": ["a", "b"], column: [7, 8]})
    out = _run(engine, [n(name="flag")], nodes)
    assert sorted(out.columns) == sorted(["flag", "id", column])
    assert sorted(out[column].tolist()) == [7, 8]


@pytest.mark.parametrize("query", [
    [n(name="flag"), rows(), select([("x", "flag.flag")])],
    [n(name="flag"), rows(source="flag"), select([("x", "flag.flag")])],
    "MATCH (flag) RETURN flag.flag AS x",
])
def test_shadowed_property_is_still_readable(engine, query):
    assert sorted(_run(engine, query)["x"].tolist()) == ["a", "b"]
