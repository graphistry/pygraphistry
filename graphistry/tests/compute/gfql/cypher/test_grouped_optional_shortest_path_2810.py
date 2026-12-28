"""Grouped aggregates after OPTIONAL MATCH p = shortestPath(...) compile and count every incoming row (#2810)."""
from collections import Counter
from graphistry.tests.gpu_lanes import CUDF_LANE

import pandas as pd
import pytest

import graphistry


_ENGINES = ["pandas", "cudf"]

_NODES = pd.DataFrame({
    "id": ["a1", "a2", "b1", "b2", "b3"],
    "kind": ["A", "A", "B", "B", "B"],
    "nv": [None, None, 10.0, 20.0, None],
})
_NV = {"b1": 10.0, "b2": 20.0, "b3": None}

# name -> edges; a2 never reaches a B
_GRAPHS = {
    "fully matched": [("a1", "b1"), ("a1", "b2"), ("a1", "b3")],
    "two hops": [("a1", "b1"), ("b1", "b2"), ("b2", "b3")],
    "partially matched": [("a1", "b1")],
    "unreachable": [("b1", "b2")],
}

_MATCH = "MATCH (a {{kind: 'A'}}), (b {{kind: 'B'}}){where} OPTIONAL MATCH p = shortestPath((a)-[:R*]->(b)) RETURN "


def _hops(edges, start, end):
    """Breadth-first shortest path length, or None when unreachable."""
    frontier, seen, hops = {start}, {start}, 0
    while frontier:
        frontier = {d for s, d in edges if s in frontier} - seen
        seen |= frontier
        hops += 1
        if end in frontier:
            return hops
    return None


def _run(edges, returns, engine, where=""):
    if engine == "cudf" and not CUDF_LANE:
        pytest.skip("cudf tests need TEST_CUDF=1")
    nodes = _NODES
    edges_df = pd.DataFrame({"s": [s for s, _ in edges], "d": [d for _, d in edges], "type": ["R"] * len(edges)})
    if engine == "cudf":
        import cudf
        nodes, edges_df = cudf.from_pandas(nodes), cudf.from_pandas(edges_df)
    g = graphistry.nodes(nodes, "id").edges(edges_df, "s", "d")
    frame = g.gfql(_MATCH.format(where=where) + returns, engine=engine)._nodes
    frame = frame.to_pandas() if engine == "cudf" else frame
    return frame


@pytest.mark.parametrize("engine", _ENGINES)
@pytest.mark.parametrize("graph", sorted(_GRAPHS))
def test_grouped_by_source_counts_every_incoming_row(engine, graph):
    # The MATCH pairs each source with all three B nodes, so reachability must not change these counts.
    out = _run(
        _GRAPHS[graph], "a.id AS aid, count(*) AS c, count(b.nv) AS cb, sum(b.nv) AS total ORDER BY aid", engine
    )
    assert list(out.columns) == ["aid", "c", "cb", "total"]
    assert out.to_dict("records") == [
        {"aid": "a1", "c": 3, "cb": 2, "total": 30.0},
        {"aid": "a2", "c": 3, "cb": 2, "total": 30.0},
    ]


@pytest.mark.parametrize("engine", _ENGINES)
@pytest.mark.parametrize("graph", sorted(_GRAPHS))
def test_grouped_by_path_length_matches_breadth_first_search(engine, graph):
    edges = _GRAPHS[graph]
    out = _run(edges, "length(p) AS hops, count(*) AS c", engine)
    expected = Counter(_hops(edges, a, b) for a in ("a1", "a2") for b in _NV)
    assert {None if pd.isna(h) else int(h): c for h, c in zip(out["hops"], out["c"])} == expected
    assert len(out) == len(expected)


@pytest.mark.parametrize("engine", _ENGINES)
@pytest.mark.parametrize("ret", ["count(*) AS c", "count(b.nv) AS c", "count(*) AS c, count(b.nv) AS cb"])
def test_empty_required_match_has_no_groups(engine, ret):
    edges, where = _GRAPHS["fully matched"], " WHERE b.id = 'b9'"
    assert len(_run(edges, f"a.id AS aid, {ret}", engine, where=where)) == 0
    # Without a group key, SQL and Cypher both return one zero row.
    ungrouped = _run(edges, ret, engine, where=where).to_dict("records")
    assert len(ungrouped) == 1 and set(ungrouped[0].values()) == {0}


@pytest.mark.parametrize("engine", _ENGINES)
def test_expression_over_a_grouped_count(engine):
    out = _run(_GRAPHS["partially matched"], "a.id AS aid, count(*) > 2 AS many ORDER BY aid", engine)
    assert out.to_dict("records") == [{"aid": "a1", "many": True}, {"aid": "a2", "many": True}]
