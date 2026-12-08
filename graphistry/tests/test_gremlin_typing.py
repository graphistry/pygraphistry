import importlib.util
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, Hashable, List, Set

import pandas as pd
import pytest

from graphistry.gremlin import (
    FlatRow,
    GremlinValue,
    edges_to_queries,
    element_id,
    flatten_edge_dict,
    flatten_edge_dict_adder,
    flatten_vertex_dict,
    flatten_vertex_dict_adder,
)
from graphistry.tests.common import NoAuthTestCase
from graphistry.plotter import PlotterBase

REPO_ROOT = Path(__file__).resolve().parents[2]
GREMLIN_PY = REPO_ROOT / "graphistry" / "gremlin.py"


def test_element_id_prefers_neptune_t_id() -> None:
    item: Dict[Hashable, GremlinValue] = {"T.id": "a", "id": "b"}
    assert element_id(item) == "a"
    assert element_id({"id": 7}) == 7
    assert element_id({"label": "x"}) is None


def test_element_id_rejects_unhashable_ids_like_a_set_lookup() -> None:
    with pytest.raises(TypeError, match="unhashable type: 'list'"):
        _ = [1] in set()
    with pytest.raises(TypeError, match="unhashable type: 'list'"):
        element_id({"id": [1]})
    with pytest.raises(TypeError, match="unhashable type: 'dict'"):
        flatten_vertex_dict_adder([], set(), {"T.id": {"a": 1}})


def test_flatten_vertex_dict_reads_single_valued_properties() -> None:
    vertex: Dict[Hashable, GremlinValue] = {
        "id": 1, "label": "person", "type": "vertex",
        "properties": {"name": [{"id": 9, "value": "marko"}], "tags": ["a", "b"]},
    }
    assert flatten_vertex_dict(vertex) == {"name": "marko", "tags": "['a', 'b']", "id": 1, "label": "person"}


def test_flatten_edge_dict_reads_element_map_endpoints() -> None:
    edge: Dict[Hashable, GremlinValue] = {
        "id": "e1", "label": "knows", "IN": {"id": "v2"}, "OUT": {"id": "v1"}, "weight": [0.5],
    }
    assert flatten_edge_dict(edge) == {"id": "e1", "label": "knows", "src": "v2", "dst": "v1", "weight": 0.5}


def test_adders_dedupe_by_id_across_id_types() -> None:
    nodes: List[FlatRow] = []
    edges: List[FlatRow] = []
    hits: Set[Hashable] = set()
    assert flatten_vertex_dict_adder(nodes, hits, {"id": 1, "label": "a"}) is not None
    assert flatten_vertex_dict_adder(nodes, hits, {"id": 1, "label": "a"}) is None
    assert flatten_vertex_dict_adder(nodes, hits, {"id": "1", "label": "a"}) is not None
    assert flatten_edge_dict_adder(edges, set(), {"T.id": "e", "inV": 1, "outV": 2}) is not None
    assert [n["id"] for n in nodes] == [1, "1"]
    assert hits == {1, "1"}


class TestEdgesToQueriesBindings(NoAuthTestCase):
    def test_missing_source_binding_is_a_value_error(self) -> None:
        g = PlotterBase().edges(pd.DataFrame({"s": ["a"], "d": ["b"]}))
        with pytest.raises(ValueError, match="source/destination"):
            edges_to_queries(g, untyped=True)


@pytest.mark.skipif(importlib.util.find_spec("mypy") is None, reason="mypy is not installed")
def test_gremlin_result_helpers_are_strict_clean(tmp_path: Path) -> None:
    """The module-level result helpers (everything above GremlinMixin) pass `mypy --strict`."""
    source = GREMLIN_PY.read_text(encoding="utf-8").splitlines()
    mixin_line = next(i for i, line in enumerate(source, 1) if line.startswith("class GremlinMixin"))
    proc = subprocess.run(
        [
            sys.executable, "-m", "mypy", "--strict", "--follow-imports=skip",
            "--ignore-missing-imports", "--no-incremental", "--cache-dir", str(tmp_path),
            "--no-error-summary", "--hide-error-context", str(GREMLIN_PY),
        ],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        check=False,
    )
    assert proc.returncode in (0, 1), proc.stdout + proc.stderr
    errors = [
        line for line in proc.stdout.splitlines()
        if (m := re.match(r".*gremlin\.py:(\d+): error:", line)) and int(m.group(1)) < mixin_line
    ]
    assert errors == []
