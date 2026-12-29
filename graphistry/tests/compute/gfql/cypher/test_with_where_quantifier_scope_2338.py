from graphistry.tests.gpu_lanes import POLARS_GPU_LANE
from graphistry.tests.gpu_lanes import CUDF_LANE
import os

import pandas as pd
import pytest

import graphistry
from graphistry.compute.exceptions import GFQLUnsupportedError


def _nodes(engine):
    nodes = pd.DataFrame({
        "id": ["a", "b"],
        "tags": ["left", "right"],
    })
    if engine == "cudf":
        import cudf

        return cudf.from_pandas(nodes)
    if engine == "polars":
        import polars as pl

        return pl.from_pandas(nodes)
    return nodes


def _rows(frame):
    if hasattr(frame, "to_pandas"):
        frame = frame.to_pandas()
    return frame.to_dict("records")


@pytest.fixture(params=["pandas", "cudf", "polars", "polars-gpu"])
def engine(request):
    if request.param == "cudf":
        pytest.importorskip("cudf")
        if not CUDF_LANE:
            pytest.skip("cudf tests need TEST_CUDF=1")
    elif request.param == "polars-gpu":
        pytest.importorskip("cudf_polars")
        if not POLARS_GPU_LANE:
            pytest.skip("requires actual polars-gpu")
    elif request.param == "polars":
        pytest.importorskip("polars")
    return request.param


def test_with_where_quantifier_variable_shadows_match_alias(engine):
    graph = graphistry.nodes(_nodes(engine), "id")
    query = (
        "MATCH (n) WITH n.tags AS t "
        "WHERE any(n IN [{tags: 'z'}] WHERE n.tags = 'z') "
        "RETURN t"
    )
    if engine in {"polars", "polars-gpu"}:
        with pytest.raises((NotImplementedError, GFQLUnsupportedError)):
            graph.gfql(query, engine=engine)
        return

    rows = _rows(graph.gfql(query, engine=engine)._nodes)
    assert [(row["t"]) for row in rows] == ["left", "right"]


def test_with_where_list_comprehension_variable_shadows_match_alias(engine):
    graph = graphistry.nodes(_nodes(engine), "id")
    query = (
        "MATCH (n) WITH n.tags AS t "
        "WHERE size([n IN [{tags: 'z'}] WHERE n.tags = 'z']) = 1 "
        "RETURN t"
    )
    if engine in {"polars", "polars-gpu"}:
        with pytest.raises((NotImplementedError, GFQLUnsupportedError)):
            graph.gfql(query, engine=engine)
        return

    rows = _rows(graph.gfql(query, engine=engine)._nodes)
    assert [(row["t"]) for row in rows] == ["left", "right"]


def _scored_graph(engine):
    nodes = pd.DataFrame({"id": ["a", "b", "c"], "score": [1, 5, 9]})
    if engine == "cudf":
        import cudf

        nodes = cudf.from_pandas(nodes)
    elif engine in {"polars", "polars-gpu"}:
        import polars as pl

        nodes = pl.from_pandas(nodes)
    return graphistry.nodes(nodes, "id")


@pytest.mark.parametrize(
    "query,expected",
    [
        # Loop variable named like the property must not replace n.score (#3288).
        ("MATCH (n) WHERE any(score IN [5] WHERE score = n.score) RETURN n.id AS id", ["b"]),
        ("MATCH (n) WHERE all(score IN [5] WHERE score = n.score) RETURN n.id AS id", ["b"]),
        ("MATCH (n) WHERE none(score IN [5] WHERE score = n.score) RETURN n.id AS id", ["a", "c"]),
        ("MATCH (n) WHERE any(score IN [{score: 5}] WHERE score.score = n.score) RETURN n.id AS id", ["b"]),
        # Inner loop rebinds the same name; n.score still reads the node.
        (
            "MATCH (n) WHERE any(score IN [5] WHERE any(score IN [1] WHERE score = n.score)) RETURN n.id AS id",
            ["a"],
        ),
        # Inner variable spelled like the generated binding name must not
        # capture the renamed outer references.
        (
            "MATCH (n) WHERE any(score IN [5] WHERE any(__gfql_loop_var__ IN [1] "
            "WHERE score = 5 AND __gfql_loop_var__ = 1)) RETURN n.id AS id",
            ["a", "b", "c"],
        ),
        # Same when the first fallback spelling is taken too.
        (
            "MATCH (n) WHERE any(score IN [5] WHERE any(__gfql_loop_var__ IN [1] "
            "WHERE any(__gfql_loop_var___x IN [2] WHERE score = 5 "
            "AND __gfql_loop_var__ = 1 AND __gfql_loop_var___x = 2))) RETURN n.id AS id",
            ["a", "b", "c"],
        ),
        # Every expression shape around the colliding variable still reads
        # n.score as the property, not the loop value (#3315 coverage).
        ("MATCH (n) WHERE any(score IN [5] WHERE NOT score = 1 AND score = n.score) RETURN n.id AS id", ["b"]),
        ("MATCH (n) WHERE any(score IN [5] WHERE score IS NOT NULL AND score = n.score) RETURN n.id AS id", ["b"]),
        ("MATCH (n) WHERE any(score IN [-5] WHERE abs(score) = n.score) RETURN n.id AS id", ["b"]),
        (
            "MATCH (n) WHERE any(score IN [5] WHERE CASE WHEN score = 5 THEN n.score ELSE 0 END = 5) "
            "RETURN n.id AS id",
            ["b"],
        ),
        ("MATCH (n) WHERE any(score IN [5] WHERE score IN [n.score, 99]) RETURN n.id AS id", ["b"]),
        ("MATCH (n) WHERE any(score IN [5] WHERE {v: score}.v = n.score) RETURN n.id AS id", ["b"]),
        ("MATCH (n) WHERE any(score IN [[5, 6]] WHERE score[0] = n.score) RETURN n.id AS id", ["b"]),
        ("MATCH (n) WHERE any(score IN [5] WHERE [score, n.score][1] = 5) RETURN n.id AS id", ["b"]),
        (
            "MATCH (n) WHERE any(score IN [[5, 6, 7]] WHERE score[0..2] = [5, 6] AND n.score = 5) "
            "RETURN n.id AS id",
            ["b"],
        ),
        (
            "MATCH (n) WHERE any(score IN [[5, 6, 7]] WHERE score[..1] = [5] AND n.score = 5) "
            "RETURN n.id AS id",
            ["b"],
        ),
        (
            "MATCH (n) WHERE any(score IN [[5, 6, 7]] WHERE score[1..] = [6, 7] AND n.score = 5) "
            "RETURN n.id AS id",
            ["b"],
        ),
        # Nested comprehension rebinding the same name: its source reads the
        # outer loop value, its predicate keeps n.score as the property.
        (
            "MATCH (n) WHERE any(score IN [5] WHERE size([score IN [score] WHERE score = n.score]) = 1) "
            "RETURN n.id AS id",
            ["b"],
        ),
        (
            "MATCH (n) WHERE any(score IN [5] WHERE size([score IN [score] WHERE score = n.score | score]) = 1) "
            "RETURN n.id AS id",
            ["b"],
        ),
        # Generated-name inner variable beside a real property read.
        (
            "MATCH (n) WHERE any(score IN [5] WHERE score = n.score "
            "AND any(__gfql_loop_var__ IN [n.score] WHERE __gfql_loop_var__ = 5)) RETURN n.id AS id",
            ["b"],
        ),
    ],
)
def test_loop_variable_named_like_property_keeps_property(engine, query, expected):
    graph = _scored_graph(engine)
    if engine in {"polars", "polars-gpu"}:
        with pytest.raises((NotImplementedError, GFQLUnsupportedError)):
            graph.gfql(query, engine=engine)
        return
    rows = _rows(graph.gfql(query, engine=engine)._nodes)
    assert [row["id"] for row in rows] == expected


def test_list_comprehension_variable_named_like_property_keeps_property(engine):
    graph = _scored_graph(engine)
    query = "MATCH (n) RETURN [score IN [5] WHERE score = n.score | score] AS v, n.id AS id"
    if engine in {"polars", "polars-gpu"}:
        with pytest.raises((NotImplementedError, GFQLUnsupportedError)):
            graph.gfql(query, engine=engine)
        return
    rows = _rows(graph.gfql(query, engine=engine)._nodes)
    assert [(row["id"], list(row["v"])) for row in rows] == [("a", []), ("b", [5]), ("c", [])]


@pytest.mark.parametrize(
    "query,expected",
    [
        # No predicate and no projection: the bound value itself is returned,
        # and the source still reads the property.
        ("MATCH (n) RETURN [score IN [n.score]] AS v, n.id AS id", [("a", [1]), ("b", [5]), ("c", [9])]),
        # Projection without a predicate.
        (
            "MATCH (n) RETURN [score IN [5] | score + n.score] AS v, n.id AS id",
            [("a", [6]), ("b", [10]), ("c", [14])],
        ),
        # Predicate without a projection.
        (
            "MATCH (n) RETURN [score IN [5] WHERE score = n.score] AS v, n.id AS id",
            [("a", []), ("b", [5]), ("c", [])],
        ),
    ],
)
def test_list_comprehension_variable_named_like_property_shapes(engine, query, expected):
    graph = _scored_graph(engine)
    if engine in {"polars", "polars-gpu"}:
        with pytest.raises((NotImplementedError, GFQLUnsupportedError)):
            graph.gfql(query, engine=engine)
        return
    rows = _rows(graph.gfql(query, engine=engine)._nodes)
    assert [(row["id"], list(row["v"])) for row in rows] == expected


def test_list_comprehension_generated_name_inner_variable_does_not_capture(engine):
    graph = _scored_graph(engine)
    query = (
        "MATCH (n) RETURN [score IN [5] WHERE any(__gfql_loop_var__ IN [1] "
        "WHERE score = 5 AND __gfql_loop_var__ = 1) | score] AS v, n.id AS id"
    )
    if engine in {"polars", "polars-gpu"}:
        with pytest.raises((NotImplementedError, GFQLUnsupportedError)):
            graph.gfql(query, engine=engine)
        return
    rows = _rows(graph.gfql(query, engine=engine)._nodes)
    assert [(row["id"], list(row["v"])) for row in rows] == [("a", [5]), ("b", [5]), ("c", [5])]


def test_with_where_unshadowed_outer_output_stays_visible(engine):
    graph = graphistry.nodes(_nodes(engine), "id")
    query = (
        "MATCH (n) WITH n.tags AS t "
        "WHERE any(x IN [{tags: 'left'}] WHERE t = x.tags) "
        "RETURN DISTINCT t"
    )
    if engine in {"polars", "polars-gpu"}:
        with pytest.raises((NotImplementedError, GFQLUnsupportedError)):
            graph.gfql(query, engine=engine)
        return

    rows = _rows(graph.gfql(query, engine=engine)._nodes)
    assert [(row["t"]) for row in rows] == ["left"]
