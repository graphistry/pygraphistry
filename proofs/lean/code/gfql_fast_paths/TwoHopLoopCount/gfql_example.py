"""Executable GFQL examples for the two-hop relationship-count proof.

Run from the repository root with:

    PYTHONPATH=. python3 proofs/lean/code/gfql_fast_paths/TwoHopLoopCount/gfql_example.py

OpenAI Codex assisted in preparing this executable example.
"""
from __future__ import annotations

import sys
from typing import List, Sequence, Tuple

import pandas as pd

import graphistry


def _count(graph: graphistry.Plotter, query: str) -> int:
    rows = graph.gfql(query, engine="pandas")._nodes
    assert rows is not None
    return int(rows["n"].iloc[0])


def _per_vertex_flag_count(incoming: Sequence[int], outgoing: Sequence[int]) -> int:
    """Wrong control: subtract one when any loop ID is shared."""
    has_shared_id = not set(incoming).isdisjoint(outgoing)
    return len(incoming) * len(outgoing) - int(has_shared_id)


def _q8_example() -> Tuple[int, int]:
    # Physical relationship IDs are row positions. Rows 0..6 are filtered out
    # by the inline property predicate, leaving IDs [7, 8, 9, 10].
    edges = pd.DataFrame({
        "s": [2] * 7 + [0, 0, 1, 0],
        "d": [2] * 7 + [0, 0, 0, 2],
        "kind": ["noise"] * 7 + ["keep"] * 4,
    })
    graph = graphistry.nodes(pd.DataFrame({"id": [0, 1, 2]}), "id").edges(edges, "s", "d")
    incoming: List[int] = [7, 8, 9]
    outgoing: List[int] = [7, 8, 10]
    ordinary = _count(
        graph,
        "MATCH (a)-[r {kind: 'keep'}]->(b)-[s {kind: 'keep'}]->(c) RETURN count(*) AS n",
    )
    reuse = _count(
        graph,
        "MATCH (a)-[r {kind: 'keep'}]->(b) "
        "MATCH (b)-[s {kind: 'keep'}]->(c) RETURN count(*) AS n",
    )
    flag = _per_vertex_flag_count(incoming, outgoing)
    assert (ordinary, reuse, flag) == (7, 9, 8)

    lines = [
        f"Q8 eligible incoming IDs: {incoming}",
        f"Q8 eligible outgoing IDs: {outgoing}",
        f"Q8 ordinary MATCH: {ordinary}",
        f"Q8 per-vertex flag negative control: {flag}",
        f"Q8 separate MATCH reuse: {reuse}",
    ]
    sys.stdout.write("\n".join(lines) + "\n")
    return ordinary, reuse


def _parallel_loop_example() -> Tuple[int, int]:
    graph = graphistry.nodes(
        pd.DataFrame({"id": [0, 1]}),
        "id",
    ).edges(
        pd.DataFrame({"s": [0, 0, 0], "d": [0, 0, 1]}),
        "s",
        "d",
    )
    ordinary = _count(graph, "MATCH (a)-->(b)-->(c) RETURN count(*) AS n")
    reuse = _count(graph, "MATCH (a)-->(b) MATCH (b)-->(c) RETURN count(*) AS n")
    flag = _per_vertex_flag_count([0, 1], [0, 1, 2])
    assert (ordinary, reuse, flag) == (4, 6, 5)

    lines = [
        f"parallel-loop ordinary MATCH: {ordinary}",
        f"parallel-loop per-vertex flag negative control: {flag}",
        f"parallel-loop separate MATCH reuse: {reuse}",
    ]
    sys.stdout.write("\n".join(lines) + "\n")
    return ordinary, reuse


def _separate_match_example() -> Tuple[int, int]:
    graph = graphistry.nodes(
        pd.DataFrame({"id": [0, 1, 2]}),
        "id",
    ).edges(
        pd.DataFrame({"s": [0, 1, 2], "d": [1, 2, 2]}),
        "s",
        "d",
    )
    ordinary = _count(graph, "MATCH (a)-->(b)-->(c) RETURN count(*) AS n")
    reuse = _count(graph, "MATCH (a)-->(b) MATCH (b)-->(c) RETURN count(*) AS n")
    assert (ordinary, reuse) == (2, 3)

    lines = [
        f"separate-MATCH ordinary count: {ordinary}",
        f"separate-MATCH reuse count: {reuse}",
    ]
    sys.stdout.write("\n".join(lines) + "\n")
    return ordinary, reuse


def main() -> None:
    _q8_example()
    _parallel_loop_example()
    _separate_match_example()


if __name__ == "__main__":
    main()
