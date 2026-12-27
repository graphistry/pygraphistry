"""A relationship property expression is evaluated once per matched path."""

import pytest


@pytest.mark.parametrize("engine", ["pandas", "polars", "polars-lazy"])
@pytest.mark.parametrize("suffix", ["", "*1..2"])
def test_first_edge_expression_follows_path_multiplicity(engine: str, suffix: str) -> None:
    import graphistry
    from graphistry.compute.ComputeMixin import ComputeMixin

    backend = engine.split("-")[0]
    frames = pytest.importorskip(backend)
    nodes = frames.DataFrame({"id": [0, 1, 2, 3, 4]})
    edges = frames.DataFrame({"s": [0, 0, 1, 1], "d": [1, 4, 2, 3], "w": [7, 9, 1, 2]})
    if engine == "polars-lazy":
        nodes, edges = nodes.lazy(), edges.lazy()
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    assert isinstance(graph, ComputeMixin)
    # The edge to 1 participates twice. The edge to 4 has no continuation.
    pattern = "MATCH (a {id:0})-[r]->()-[" + suffix + "]->(d) RETURN "
    for expr, want in [("r.w", [7, 7]), ("r.w + 1", [8, 8])]:
        result = graph.gfql(pattern + expr + " AS x ORDER BY x", engine=backend)._nodes
        if backend == "polars" and isinstance(result, frames.LazyFrame):
            result = result.collect()
        assert result["x"].to_list() == want


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_converging_prefix_preserves_second_edge_values(engine: str) -> None:
    import graphistry
    from graphistry.compute.ComputeMixin import ComputeMixin

    frames = pytest.importorskip(engine)
    nodes = frames.DataFrame({"id": [0, 1, 2, 3]})
    edges = frames.DataFrame({"s": [0, 1, 2], "d": [2, 2, 3], "w": [2, 3, 4]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    assert isinstance(graph, ComputeMixin)
    result = graph.gfql(
        "MATCH (a)-[]->()-[r]->(d) RETURN r.w * 2 AS x",
        engine=engine,
    )._nodes
    assert result["x"].to_list() == [8, 8]


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("suffix", ["<-[*]-", "-[rels*1..2 {w: 1}]->", "-[*]->"])
def test_expression_preserves_existing_range_answers(engine: str, suffix: str) -> None:
    import graphistry
    from graphistry.compute.ComputeMixin import ComputeMixin

    frames = pytest.importorskip(engine)
    nodes = frames.DataFrame({"id": [0, 1, 2]})
    # The reverse walk cannot reuse r. The directed walk has one legal loop.
    second = (2, 1) if suffix.startswith("<") else (1, 1)
    edges = frames.DataFrame({"s": [0, second[0]], "d": [1, second[1]], "w": [7, 1]})
    graph = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
    assert isinstance(graph, ComputeMixin)
    query = "MATCH (a {id:0})-[r]->()" + suffix + "(d) RETURN r.w + 1 AS x"
    assert graph.gfql(query, engine=engine)._nodes["x"].to_list() == [8]
