"""Parameters named after Cypher keywords parse as parameters (#3213).

openCypher parameter names are symbolic names and keywords are not reserved after ``$``,
so ``$limit`` / ``$skip`` / ``$end`` must parse and bind like ``$n`` / ``$s``. Each result
is compared against the same query spelled with a non-keyword parameter name, and must be
non-empty so the comparison cannot pass vacuously.
"""
from typing import Any, List

import pandas as pd
import pytest

import graphistry

KEYWORD_NAMES = ["limit", "skip", "end", "match", "where", "order", "by", "in", "and", "null"]


def _rows(result: Any) -> List[dict]:
    nodes = result._nodes
    if hasattr(nodes, "to_dicts"):  # polars
        return nodes.to_dicts()
    return nodes.to_dict(orient="records")


def _graph(engine: str) -> Any:
    if engine == "polars":
        pl = pytest.importorskip("polars")
        nodes: Any = pl.DataFrame({"id": [0, 1, 2, 3]})
        edges: Any = pl.DataFrame({"s": [0, 1, 2], "d": [1, 2, 3]})
    else:
        nodes = pd.DataFrame({"id": [0, 1, 2, 3]})
        edges = pd.DataFrame({"s": [0, 1, 2], "d": [1, 2, 3]})
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("name", KEYWORD_NAMES)
@pytest.mark.parametrize(
    "template",
    [
        "MATCH (a) RETURN a.id AS k ORDER BY k SKIP ${p} LIMIT 2",
        "MATCH (a) RETURN a.id AS k ORDER BY k LIMIT ${p}",
        "MATCH (a) WHERE a.id >= ${p} RETURN a.id AS k ORDER BY k",
    ],
)
def test_keyword_named_parameter_matches_plain_name(engine: str, name: str, template: str) -> None:
    g = _graph(engine)
    value = 1
    expected = _rows(g.gfql(template.format(p="s"), params={"s": value}, engine=engine))
    actual = _rows(g.gfql(template.format(p=name), params={name: value}, engine=engine))
    assert expected, "plain-name query returned no rows; comparison would be vacuous"
    assert actual == expected
