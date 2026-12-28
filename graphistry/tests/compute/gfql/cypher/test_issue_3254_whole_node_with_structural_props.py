"""#3254: ``id``, ``type`` and ``labels`` stay readable after ``WITH n, <aggregate>``.

Entity text leaves these node columns out, so the lookup must go back to the source node table.
"""
import typing

import pandas as pd
import pytest

import graphistry

ENGINES = ["pandas", "cudf"]  # the other engines decline whole-node WITH grouping (#3031)
BIG = 2**53 + 1
READ = "RETURN n.node_id AS k, n.id AS v, n.type AS t, n.labels AS l, n.name AS who ORDER BY k"
GROUP = "WITH n, count(*) AS c "


def _nodes(**overrides: typing.Any) -> pd.DataFrame:
    return pd.DataFrame({
        "node_id": ["x", "y"], "id": ["a", "b"], "type": ["t1", "t2"], "labels": ["l1", "l2"], "name": ["A", "B"],
        **overrides,
    })


def _frame(pdf: pd.DataFrame, engine: str) -> typing.Any:
    if engine == "pandas":
        return pdf
    cudf = pytest.importorskip("cudf", reason="cudf engine lane requires a GPU box (--gpus all)")
    return cudf.from_pandas(pdf)


def _graph(nodes: pd.DataFrame, engine: str, node: str = "node_id", index: bool = False) -> typing.Any:
    edges = pd.DataFrame({"s": nodes[node].tolist()[:1], "d": nodes[node].tolist()[1:2]})
    g = graphistry.nodes(_frame(nodes, engine), node).edges(_frame(edges, engine), "s", "d")
    return g.gfql_index_all(engine=engine) if index else g


def _rows(g: typing.Any, query: str, engine: str) -> typing.List[typing.Tuple[typing.Any, ...]]:
    out = g.gfql(query, engine=engine)._nodes
    if engine == "cudf":
        out = out.to_pandas()
    return [tuple(None if pd.api.types.is_scalar(v) and pd.isna(v) else v for v in row) for row in out.itertuples(index=False)]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("index", [False, True])
@pytest.mark.parametrize("ids", [["a", "b"], ["007", "8"], [10, 11], [BIG, BIG + 1]])
def test_values_survive_whole_node_grouping(engine: str, index: bool, ids: typing.List[typing.Any]) -> None:
    # integer keys: gfql_index_all cannot index string ids on cuDF
    g = _graph(_nodes(node_id=[1, 2], id=ids), engine, index=index)
    expected = [(1, ids[0], "t1", "l1", "A"), (2, ids[1], "t2", "l2", "B")]
    assert _rows(g, "MATCH (n) " + READ, engine) == expected
    assert _rows(g, "MATCH (n) " + GROUP + READ, engine) == expected


@pytest.mark.parametrize("engine", ENGINES)
def test_nulls_stay_null(engine: str) -> None:
    g = _graph(_nodes(id=[None, "b"], type=["t1", None], labels=[None, "l2"]), engine)
    assert _rows(g, "MATCH (n) " + GROUP + READ, engine) == [("x", None, "t1", None, "A"), ("y", "b", None, "l2", "B")]


@pytest.mark.parametrize("engine", ENGINES)
def test_id_is_the_bound_key(engine: str) -> None:
    g = _graph(_nodes(id=["a", "b"]).drop(columns="node_id"), engine, node="id")
    query = "MATCH (n) " + GROUP + "RETURN n.id AS v, n.type AS t, n.labels AS l ORDER BY v"
    assert _rows(g, query, engine) == [("a", "t1", "l1"), ("b", "t2", "l2")]


@pytest.mark.parametrize("engine", ENGINES)
def test_absent_columns_stay_null(engine: str) -> None:
    g = _graph(_nodes()[["node_id", "name"]], engine)
    assert _rows(g, "MATCH (n) " + GROUP + READ, engine) == [("x", None, None, None, "A"), ("y", None, None, None, "B")]


@pytest.mark.parametrize("engine", ENGINES)
def test_renamed_node_filter_and_order(engine: str) -> None:
    g = _graph(_nodes(), engine)
    query = "MATCH (n) WITH n AS m, count(*) AS c WITH m, c WHERE m.type <> 't1' RETURN m.id AS v, m.labels AS l, c"
    assert _rows(g, query, engine) == [("b", "l2", 1)]
    query = "MATCH (n) " + GROUP + "RETURN n.name AS who ORDER BY n.id DESC"
    assert _rows(g, query, engine) == [("B",), ("A",)]


@pytest.mark.parametrize("engine", ENGINES)
def test_subscripts_match_property_access(engine: str) -> None:
    query = "RETURN n['node_id'] AS k, n['id'] AS v, n['type'] AS t, n['labels'] AS l, n['name'] AS who ORDER BY k"
    assert _rows(_graph(_nodes(), engine), "MATCH (n) " + GROUP + query, engine) == [
        ("x", "a", "t1", "l1", "A"), ("y", "b", "t2", "l2", "B"),
    ]


@pytest.mark.parametrize("engine", ENGINES)
def test_second_grouping_by_type(engine: str) -> None:
    """Reading null for every type used to fold all nodes into one group."""
    g = _graph(_nodes(), engine)
    assert _rows(g, "MATCH (n) " + GROUP + "RETURN n.type AS t, count(*) AS k ORDER BY t", engine) == [("t1", 1), ("t2", 1)]


@pytest.mark.parametrize("engine", ENGINES)
def test_list_labels(engine: str) -> None:
    g = _graph(_nodes(labels=[["P", "Q"], ["R"]]), engine)
    query = "RETURN n.node_id AS k, n.labels AS l ORDER BY k"
    grouped = [(k, list(v)) for k, v in _rows(g, "MATCH (n) " + GROUP + query, engine)]
    assert grouped == [("x", ["P", "Q"]), ("y", ["R"])]


@pytest.mark.parametrize("engine", ENGINES)
def test_repeated_bound_key_is_not_guessed(engine: str) -> None:
    """Two rows share a key but differ in ``id``: the key cannot tell them apart, so no value is picked."""
    g = _graph(_nodes(node_id=["x", "x"]), engine)
    assert _rows(g, "MATCH (n) " + GROUP + "RETURN n.id AS v, n.name AS who ORDER BY who", engine) == [(None, "A"), (None, "B")]


@pytest.mark.parametrize("engine", ENGINES)
def test_entity_rendering_is_unchanged(engine: str) -> None:
    g = _graph(_nodes(), engine)
    assert _rows(g, "MATCH (n) " + GROUP + "RETURN n, c ORDER BY n.name", engine) == [
        ("(:t1 {name: 'A'})", 1), ("(:t2 {name: 'B'})", 1),
    ]
