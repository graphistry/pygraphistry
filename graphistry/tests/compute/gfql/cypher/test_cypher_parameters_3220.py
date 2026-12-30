"""Regression tests for numeric and backticked Cypher parameters (#3220)."""
from __future__ import annotations

from typing import Dict, List, Mapping, Optional

import pandas as pd
import pytest

import graphistry
from graphistry.Plottable import Plottable
from graphistry.compute.exceptions import GFQLSyntaxError, GFQLValidationError
from graphistry.compute.gfql.cypher import lowering
from graphistry.compute.gfql.cypher.parser import parse_cypher
from graphistry.compute.gfql.frontends.cypher.binder import FrontendBinder
from graphistry.compute.gfql.ir.compilation import PlanContext


@pytest.fixture(params=["pandas", "polars"])
def engine(request: pytest.FixtureRequest) -> str:
    param = str(request.param)
    if param == "polars":
        pytest.importorskip("polars")
    return param


_NODES = pd.DataFrame({"id": ["a", "b", "c"], "v": [1, 2, 3]})
_EDGES = pd.DataFrame({"s": ["a", "b"], "d": ["b", "c"]})


def _graph(engine: str) -> Plottable:
    if engine == "polars":
        import polars as pl

        return graphistry.edges(pl.from_pandas(_EDGES), "s", "d").nodes(
            pl.from_pandas(_NODES), "id"
        )
    return graphistry.edges(_EDGES, "s", "d").nodes(_NODES, "id")


def _rows(
    engine: str, query: str, params: Optional[Mapping[str, object]] = None
) -> List[Dict[str, object]]:
    res = _graph(engine).gfql(query, params=params, engine=engine)
    df = res._nodes
    if hasattr(df, "to_pandas"):
        df = df.to_pandas()
    return df.to_dict(orient="records")


@pytest.mark.parametrize(
    ("query", "params", "expected"),
    [
        ("MATCH (n) WHERE n.v = $0 RETURN n.id", {"0": 2}, [{"n.id": "b"}]),
        ("RETURN $0 AS p", {"0": 42}, [{"p": 42}]),
        ("MATCH (n) WHERE n.v = 1 RETURN $0 AS p", {"0": 99}, [{"p": 99}]),
        ("MATCH (n {v: $0}) RETURN n.id", {"0": 3}, [{"n.id": "c"}]),
        (
            "MATCH (n) RETURN n.id ORDER BY n.id SKIP $0 LIMIT $1",
            {"0": 1, "1": 1},
            [{"n.id": "b"}],
        ),
        (
            "MATCH (n) WHERE n.v IN $0 RETURN n.id ORDER BY n.id",
            {"0": [1, 3]},
            [{"n.id": "a"}, {"n.id": "c"}],
        ),
        ("MATCH (n) WITH n, $0 AS p WHERE n.v = p RETURN n.id", {"0": 1}, [{"n.id": "a"}]),
        (
            "MATCH (n) WITH n, $0 AS p WHERE n.v = p RETURN n.id, p",
            {"0": 2},
            [{"n.id": "b", "p": 2}],
        ),
        (
            "MATCH (n) WITH n, $0 AS p WHERE n.v IN p RETURN n.id ORDER BY n.id",
            {"0": [1, 2]},
            [{"n.id": "a"}, {"n.id": "b"}],
        ),
        (
            "MATCH (n) WITH n, $0 AS p WHERE n.id = p RETURN n.id, p",
            {"0": "a"},
            [{"n.id": "a", "p": "a"}],
        ),
        (
            "MATCH (n) WITH n, $0 AS p WHERE p IS NULL RETURN n.id, p ORDER BY n.id LIMIT 1",
            {"0": None},
            [{"n.id": "a", "p": None}],
        ),
        ("MATCH (n) WHERE n.v = 1 WITH n, $0 AS p RETURN p", {"0": 5}, [{"p": 5}]),
        (
            "MATCH (n)-[r]->(m) WITH n, $0 AS p WHERE n.v = p RETURN n.id, p",
            {"0": 1},
            [{"n.id": "a", "p": 1}],
        ),
    ],
)
def test_numeric_parameters_positive(
    engine: str,
    query: str,
    params: Mapping[str, object],
    expected: List[Dict[str, object]],
) -> None:
    assert _rows(engine, query, params=params) == expected


@pytest.mark.parametrize(
    ("query", "params", "expected"),
    [
        ("RETURN $`my param` AS p", {"my param": 42}, [{"p": 42}]),
        ("MATCH (n) WHERE n.v = 1 RETURN $`my param` AS p", {"my param": 42}, [{"p": 42}]),
        ("MATCH (n) WHERE n.v = 1 RETURN $`my param`", {"my param": 42}, [{"$`my param`": 42}]),
        ("MATCH (n) WHERE n.v = 1 RETURN $`my param` + 1 AS p", {"my param": 41}, [{"p": 42}]),
        ("MATCH (n) WHERE n.v = 1 RETURN $`a``b` AS p", {"a`b": 7}, [{"p": 7}]),
        ("MATCH (n) WHERE n.v = $`my param` RETURN n.id", {"my param": 2}, [{"n.id": "b"}]),
        (
            "MATCH (n) WHERE n.v = $`my param` OR n.v = 3 RETURN n.id ORDER BY n.id",
            {"my param": 1},
            [{"n.id": "a"}, {"n.id": "c"}],
        ),
        ("MATCH (n {v: $`my param`}) RETURN n.id", {"my param": 1}, [{"n.id": "a"}]),
        (
            "MATCH (n) RETURN n.id ORDER BY n.id SKIP $`skip n` LIMIT $`limit n`",
            {"skip n": 1, "limit n": 2},
            [{"n.id": "b"}, {"n.id": "c"}],
        ),
        (
            "MATCH (n) WHERE n.v IN $`my list` RETURN n.id ORDER BY n.id",
            {"my list": [2, 3]},
            [{"n.id": "b"}, {"n.id": "c"}],
        ),
        (
            "MATCH (n) WITH n, $`my param` AS p WHERE n.v = p RETURN n.id, p",
            {"my param": 2},
            [{"n.id": "b", "p": 2}],
        ),
        (
            "MATCH (n) WHERE n.v = $`n` RETURN n.id, $`n` AS val",
            {"n": 1},
            [{"n.id": "a", "val": 1}],
        ),
    ],
)
def test_backticked_parameters_positive(
    engine: str,
    query: str,
    params: Mapping[str, object],
    expected: List[Dict[str, object]],
) -> None:
    assert _rows(engine, query, params=params) == expected


def test_binder_recognizes_numeric_and_backticked_parameters() -> None:
    ast = parse_cypher(
        "MATCH (n) WITH n, $0 AS p, $`my param` AS q WHERE n.v = p RETURN $`a``b` AS r, q"
    )
    bound = FrontendBinder().bind(ast, PlanContext())
    assert bound.params["_binder_parameter_names"] == ("0", "a`b", "my param")


@pytest.mark.parametrize(
    "query",
    [
        "MATCH (n) RETURN $`` AS p",
        "MATCH (n) WHERE n.v = $`` RETURN n.id",
        "MATCH (n) WITH n, $`` AS p RETURN n.id",
        "MATCH (n) RETURN n.id SKIP $``",
        "MATCH (n) RETURN n.id LIMIT $``",
        "MATCH (n {v: $``}) RETURN n.id",
        "MATCH (n) RETURN $`unclosed AS p",
    ],
)
def test_empty_and_malformed_backtick_parameters_rejected(engine: str, query: str) -> None:
    with pytest.raises(GFQLSyntaxError):
        _graph(engine).gfql(query, params={"": 1, "unclosed": 1}, engine=engine)


@pytest.mark.parametrize(
    "query",
    [
        "MATCH (n) WHERE n.v = $0 RETURN n.id",
        "MATCH (n) RETURN $`my param` AS p",
        "MATCH (n) WITH n, $`my param` AS p WHERE n.v = p RETURN n.id",
    ],
)
def test_missing_numeric_or_backticked_parameter_rejected(engine: str, query: str) -> None:
    with pytest.raises(GFQLValidationError):
        _graph(engine).gfql(query, params={}, engine=engine)


def test_empty_backtick_parameter_regex_rejects_empty_name() -> None:
    assert lowering._CYPHER_PARAM_RE.match("$``") is None
    assert lowering._CYPHER_PARAM_TOKEN_RE.search("$``") is None
    assert lowering._whole_param_name("$``") is None
