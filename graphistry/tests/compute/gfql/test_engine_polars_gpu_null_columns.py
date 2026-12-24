"""polars-gpu on graphs with an all-null ``Null``-dtype column (#2866).

Hosted CI has no GPU, so ``gpu_refuses_null_scans`` stands in for cudf-polars: it walks the plan tree that
cudf-polars translates and refuses a frame scan carrying a ``Null`` column. The same cases run on a real GPU in the
polars-gpu lane.
"""
import importlib.util
from typing import Any, List

import pytest

pl = pytest.importorskip("polars")

import graphistry  # noqa: E402
from graphistry.compute.exceptions import GFQLSchemaError  # noqa: E402
from graphistry.compute.gfql import lazy  # noqa: E402
from graphistry.tests.gpu_lanes import POLARS_GPU_LANE  # noqa: E402

QUERIES = (
    "MATCH (n) RETURN n.id AS id",
    "MATCH (n {id: 1}) RETURN n.id AS id",
    "MATCH (n {name: 'b'}) RETURN n.id AS id",
    "MATCH (n) WHERE n.id > 1 RETURN n.id AS id",
    "OPTIONAL MATCH (n:Missing) RETURN labels(n) AS labels",
    "MATCH (n {id: 1}) RETURN n",
    "MATCH (a)-[r]->(b) RETURN a.id AS a, b.id AS b",
    "MATCH (a {id: 1})-[r]->(b) RETURN b.name AS b",
    "MATCH (a)-[r]->(b) WHERE r.w > 5 RETURN count(*) AS c",
    "MATCH (a)-[r1]->(b)-[r2]->(c) RETURN count(*) AS c",
    "MATCH (a), (b) RETURN a.id AS a, b.id AS b",
    "MATCH (a), (b) WHERE a.id = 1 AND b.id = 2 RETURN labels(a) AS x, labels(b) AS y",
    "MATCH (n) RETURN n.id AS id, labels(n) AS labels",
)


def _graph(null_in: str, lazy_input: bool = False) -> Any:
    nodes = pl.DataFrame({"id": [1, 2, 3], "name": ["a", "b", "c"], "label__Foo": [True, False, True]})
    edges = pl.DataFrame({"s": [1, 2], "d": [2, 3], "w": [5, 6]})
    if null_in == "nodes":
        nodes = nodes.with_columns(pl.Series(name, [None] * 3, dtype=pl.Null) for name in ("empty", "label__Foo"))
    elif null_in == "edges":
        edges = edges.with_columns(pl.Series("blank", [None] * 2, dtype=pl.Null))
    if lazy_input:
        return graphistry.nodes(nodes.lazy(), "id").edges(edges.lazy(), "s", "d")
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _null_scans(plan: Any) -> List[str]:
    tree = plan._ldf.visit()
    found: List[str] = []

    def walk(node: int) -> None:
        tree.set_node(node)
        inputs = tree.get_inputs()
        if not inputs:  # the frame scans; viewing a node is not possible for every join on every Polars version
            found.extend(name for name, dtype in tree.get_schema().items() if dtype == pl.Null)
        for child in inputs:
            walk(child)

    walk(tree.get_node())
    return found


@pytest.fixture
def gpu_refuses_null_scans(monkeypatch: Any) -> None:
    device = object()
    collect = pl.LazyFrame.collect
    find_spec = importlib.util.find_spec

    def refusing(self: Any, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("engine") is device:
            if _null_scans(self):
                raise RuntimeError("No GPU support for DataFrameScan with Null column dtype.")
            kwargs.pop("engine")
        return collect(self, *args, **kwargs)

    monkeypatch.setattr(pl.LazyFrame, "collect", refusing)
    monkeypatch.setattr(lazy, "_engine_for", lambda target: device if target == lazy.ExecutionTarget.GPU else None)
    monkeypatch.setattr(lazy, "polars_gpu_available", lambda: True)
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a, **k: object() if name == "cudf_polars" else find_spec(name, *a, **k))


def _assert_matches_cpu(graph: Any, query: str) -> None:
    expected = graph.gfql(query, engine="polars")._nodes
    actual = graph.gfql(query, engine="polars-gpu")._nodes
    assert actual.schema == expected.schema, query
    assert actual.rows() == expected.rows(), query


@pytest.mark.parametrize("lazy_input", [False, True], ids=["eager", "lazy"])
@pytest.mark.parametrize("null_in", ["nodes", "edges"])
@pytest.mark.parametrize("query", QUERIES)
def test_null_column_graph_answers_like_cpu(gpu_refuses_null_scans: None, null_in: str, query: str,
                                            lazy_input: bool) -> None:
    _assert_matches_cpu(_graph(null_in, lazy_input), query)


def test_frame_of_only_null_columns_keeps_its_rows(gpu_refuses_null_scans: None) -> None:
    from graphistry.compute.gfql.lazy.engine.polars.null_columns import type_null_columns

    empty = pl.DataFrame({"a": pl.Series([None] * 3, dtype=pl.Null), "b": pl.Series([None] * 3, dtype=pl.Null)})
    typed = type_null_columns(graphistry.nodes(empty.lazy()))
    assert typed is not None
    assert typed.graph._nodes.collect().height == 3


@pytest.mark.parametrize("query", ["MATCH (n) RETURN n.empty AS e", "MATCH (n {id: 1}) RETURN n.empty AS e",
                                   "MATCH (n) RETURN coalesce(n.empty, n.name) AS v", "MATCH (n) RETURN count(n.empty) AS c",
                                   "MATCH (n) WHERE n.empty IS NULL RETURN n.id AS id", "MATCH (n) RETURN n"])
def test_reading_the_null_column_answers_like_cpu(gpu_refuses_null_scans: None, query: str) -> None:
    _assert_matches_cpu(_graph("nodes"), query)


def test_real_all_null_column_named_like_a_null_one_keeps_its_dtype(gpu_refuses_null_scans: None) -> None:
    graph = _graph("nodes")
    result = graph.gfql("MATCH (n {id: 9}) RETURN n.name AS empty", engine="polars-gpu")._nodes
    assert result.schema == {"empty": pl.String}


def test_stand_in_dtype_avoids_dtypes_the_graph_uses(gpu_refuses_null_scans: None) -> None:
    nodes = _graph("nodes")._nodes.with_columns(pl.Series("small", [None] * 3, dtype=pl.Int8))
    result = graphistry.nodes(nodes, "id").gfql("MATCH (n {id: 1}) RETURN n.small AS s, n.empty AS e",
                                                engine="polars-gpu")._nodes
    assert result.schema == {"s": pl.Int8, "e": pl.Null}


def test_predicate_over_a_null_column_raises_rather_than_answering_wrongly(gpu_refuses_null_scans: None) -> None:
    with pytest.raises((GFQLSchemaError, NotImplementedError)):
        _graph("nodes").gfql("MATCH (n {empty: 'x'}) RETURN n.id AS id", engine="polars-gpu")


def test_graph_without_null_columns_is_left_alone() -> None:
    from graphistry.compute.gfql.lazy.engine.polars.null_columns import type_null_columns

    assert type_null_columns(_graph("none")) is None


@pytest.mark.skipif(not POLARS_GPU_LANE, reason="polars-gpu lane off: set TEST_POLARS_GPU=1")
@pytest.mark.parametrize("lazy_input", [False, True], ids=["eager", "lazy"])
@pytest.mark.parametrize("null_in", ["nodes", "edges"])
@pytest.mark.parametrize("query", QUERIES)
def test_null_column_graph_on_a_real_gpu(null_in: str, query: str, lazy_input: bool) -> None:
    _assert_matches_cpu(_graph(null_in, lazy_input), query)
