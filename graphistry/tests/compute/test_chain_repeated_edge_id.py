"""Regression tests for GFQL chains and hops with repeated bound edge IDs (#3207, #2950).

When a graph binds ``edges(..., edge="eid")`` whose values repeat across rows,
traversals must select edges by row identity and keep the bound ``edge`` column
as plain data — never re-joining or deduplicating edges by ``eid`` — on both
pandas and Polars, with and without ``gfql_index_edges()``.
"""
from typing import Any, List, Tuple

import pandas as pd
import pytest

import graphistry
from graphistry.compute.ast import e_forward, n

ENGINES = ["pandas", "cudf", "polars"]


def _make_graph(
    nodes_pd: pd.DataFrame,
    edges_pd: pd.DataFrame,
    engine: str,
    indexed: bool,
    *,
    src: str = "s",
    dst: str = "d",
    edge: str = "eid",
) -> Any:
    if engine == "polars":
        pl = pytest.importorskip("polars")
        nodes: Any = pl.from_pandas(nodes_pd)
        edges: Any = pl.from_pandas(edges_pd)
    elif engine == "cudf":
        cudf = pytest.importorskip("cudf")
        nodes = cudf.from_pandas(nodes_pd)
        edges = cudf.from_pandas(edges_pd)
    else:
        nodes = nodes_pd.copy()
        edges = edges_pd.copy()
    g = graphistry.nodes(nodes, "id").edges(edges, src, dst, edge=edge)
    if indexed:
        g = g.gfql_index_edges(engine=engine)
    return g


def _to_pandas(df: Any) -> pd.DataFrame:
    return df.to_pandas() if hasattr(df, "to_pandas") else df


def _edge_tuples(res: Any, cols: List[str]) -> List[Tuple[Any, ...]]:
    pdf = _to_pandas(res._edges)
    return sorted(tuple(row) for row in pdf[cols].itertuples(index=False, name=None))


def _node_ids(res: Any) -> List[Any]:
    pdf = _to_pandas(res._nodes)
    return sorted(pdf["id"].tolist())


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("indexed", [False, True], ids=["scan", "indexed"])
def test_two_hop_repeated_edge_id_shared_with_unrelated_edge(engine: str, indexed: bool) -> None:
    """#3207 reproducer: unrelated edge sharing eid=1 must not be returned or inflate rows."""
    nodes = pd.DataFrame({"id": ["a", "b", "c", "d", "e"]})
    edges = pd.DataFrame({"s": ["a", "b", "d"], "d": ["b", "c", "e"], "eid": [1, 2, 1]})
    query = [n({"id": "a"}), e_forward(name="r1"), n(), e_forward(name="r2"), n()]

    g = _make_graph(nodes, edges, engine, indexed)
    out = g.gfql(query, engine=engine)

    assert out._edge == "eid"
    assert _node_ids(out) == ["a", "b", "c"]
    assert _edge_tuples(out, ["s", "d", "eid", "r1", "r2"]) == [
        ("a", "b", 1, True, False),
        ("b", "c", 2, False, True),
    ]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("indexed", [False, True], ids=["scan", "indexed"])
def test_two_hop_repeated_edge_id_unnamed(engine: str, indexed: bool) -> None:
    """Unnamed two-hop chain must also avoid pulling in an unrelated edge sharing eid."""
    nodes = pd.DataFrame({"id": ["a", "b", "c", "d", "e"]})
    edges = pd.DataFrame({"s": ["a", "b", "d"], "d": ["b", "c", "e"], "eid": [1, 2, 1]})
    query = [n({"id": "a"}), e_forward(), n(), e_forward(), n()]

    g = _make_graph(nodes, edges, engine, indexed)
    out = g.gfql(query, engine=engine)

    assert out._edge == "eid"
    assert _node_ids(out) == ["a", "b", "c"]
    assert _edge_tuples(out, ["s", "d", "eid"]) == [
        ("a", "b", 1),
        ("b", "c", 2),
    ]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("indexed", [False, True], ids=["scan", "indexed"])
def test_two_hop_repeated_edge_id_shared_by_two_matched_edges(engine: str, indexed: bool) -> None:
    """Two matched edges on different hops sharing eid=1 keep distinct r1/r2 flags and 1 row each."""
    nodes = pd.DataFrame({"id": ["a", "b", "c"]})
    edges = pd.DataFrame({"s": ["a", "b"], "d": ["b", "c"], "eid": [1, 1]})
    query = [n({"id": "a"}), e_forward(name="r1"), n(), e_forward(name="r2"), n()]

    g = _make_graph(nodes, edges, engine, indexed)
    out = g.gfql(query, engine=engine)

    assert out._edge == "eid"
    assert _node_ids(out) == ["a", "b", "c"]
    assert _edge_tuples(out, ["s", "d", "eid", "r1", "r2"]) == [
        ("a", "b", 1, True, False),
        ("b", "c", 1, False, True),
    ]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("indexed", [False, True], ids=["scan", "indexed"])
@pytest.mark.parametrize("named", [False, True], ids=["unnamed", "named"])
def test_one_hop_repeated_edge_id_shared_with_unrelated_edge(
    engine: str, indexed: bool, named: bool
) -> None:
    """One-hop chain with destination_node_match must not pull in unrelated edge sharing eid."""
    nodes = pd.DataFrame({"id": ["a", "b", "d", "e"], "t": [0, 1, 0, 0]})
    edges = pd.DataFrame({"s": ["a", "d"], "d": ["b", "e"], "eid": [1, 1]})
    edge_op = e_forward(destination_node_match={"t": 1}, name="r1" if named else None)
    query = [n({"id": "a"}), edge_op, n()]

    g = _make_graph(nodes, edges, engine, indexed)
    out = g.gfql(query, engine=engine)

    assert out._edge == "eid"
    assert _node_ids(out) == ["a", "b"]
    if named:
        assert _edge_tuples(out, ["s", "d", "eid", "r1"]) == [("a", "b", 1, True)]
    else:
        assert _edge_tuples(out, ["s", "d", "eid"]) == [("a", "b", 1)]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("indexed", [False, True], ids=["scan", "indexed"])
def test_one_hop_repeated_edge_id_shared_by_two_matched_edges(engine: str, indexed: bool) -> None:
    """One-hop chain matching two edges with the same eid returns each row once (no unrelated edge)."""
    nodes = pd.DataFrame({"id": ["a", "b", "c", "d", "e"], "t": [0, 1, 1, 0, 0]})
    edges = pd.DataFrame({"s": ["a", "a", "d"], "d": ["b", "c", "e"], "eid": [5, 5, 5]})
    query = [n({"id": "a"}), e_forward(destination_node_match={"t": 1}, name="r1"), n()]

    g = _make_graph(nodes, edges, engine, indexed)
    out = g.gfql(query, engine=engine)

    assert out._edge == "eid"
    assert _node_ids(out) == ["a", "b", "c"]
    assert _edge_tuples(out, ["s", "d", "eid", "r1"]) == [
        ("a", "b", 5, True),
        ("a", "c", 5, True),
    ]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("indexed", [False, True], ids=["scan", "indexed"])
def test_one_hop_direct_and_gfql_repeated_edge_id_2950(engine: str, indexed: bool) -> None:
    """#2950 reproducer: gfql() and hop() agree with and without gfql_index_edges()."""
    nodes = pd.DataFrame({"id": [0, 1], "s": [1, 0]})
    edges = pd.DataFrame({"u": [0, 1], "v": [1, 0], "eid": [7, 7]})
    query = [n({"s": 1}), e_forward(), n()]

    g = _make_graph(nodes, edges, engine, indexed, src="u", dst="v", edge="eid")
    out_gfql = g.gfql(query, engine=engine)
    assert out_gfql._edge == "eid"
    assert _edge_tuples(out_gfql, ["u", "v", "eid"]) == [(0, 1, 7)]

    seed = g._nodes[g._nodes["s"] == 1] if engine != "polars" else g._nodes.filter(g._nodes["s"] == 1)
    out_hop = g.hop(nodes=seed, hops=1, direction="forward", engine=engine)
    assert out_hop._edge == "eid"
    assert _edge_tuples(out_hop, ["u", "v", "eid"]) == [(0, 1, 7)]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("indexed", [False, True], ids=["scan", "indexed"])
def test_unique_edge_id_control(engine: str, indexed: bool) -> None:
    """Unique-id control: 1-hop and 2-hop chains preserve eid binding and exact matches."""
    nodes = pd.DataFrame({"id": ["a", "b", "c", "d", "e"], "t": [0, 1, 1, 0, 0]})
    edges = pd.DataFrame({"s": ["a", "b", "d"], "d": ["b", "c", "e"], "eid": [1, 2, 3]})

    g = _make_graph(nodes, edges, engine, indexed)

    out1 = g.gfql([n({"id": "a"}), e_forward(destination_node_match={"t": 1}, name="r1"), n()], engine=engine)
    assert out1._edge == "eid"
    assert _node_ids(out1) == ["a", "b"]
    assert _edge_tuples(out1, ["s", "d", "eid", "r1"]) == [("a", "b", 1, True)]

    out2 = g.gfql([n({"id": "a"}), e_forward(name="r1"), n(), e_forward(name="r2"), n()], engine=engine)
    assert out2._edge == "eid"
    assert _node_ids(out2) == ["a", "b", "c"]
    assert _edge_tuples(out2, ["s", "d", "eid", "r1", "r2"]) == [
        ("a", "b", 1, True, False),
        ("b", "c", 2, False, True),
    ]


def test_pandas_duplicate_dataframe_index_with_repeated_edge_id() -> None:
    """Non-unique pandas edge DataFrame index must not conflate distinct edge rows."""
    nodes = pd.DataFrame({"id": ["a", "b", "c", "d", "e"]})
    edges = pd.DataFrame({"s": ["a", "b", "d"], "d": ["b", "c", "e"], "eid": [1, 2, 1]}, index=[0, 1, 0])
    query = [n({"id": "a"}), e_forward(name="r1"), n(), e_forward(name="r2"), n()]

    g = graphistry.nodes(nodes, "id").edges(edges, "s", "d", edge="eid")
    out = g.gfql(query, engine="pandas")

    assert out._edge == "eid"
    assert _node_ids(out) == ["a", "b", "c"]
    assert _edge_tuples(out, ["s", "d", "eid", "r1", "r2"]) == [
        ("a", "b", 1, True, False),
        ("b", "c", 2, False, True),
    ]
