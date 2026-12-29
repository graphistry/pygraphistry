import os
import subprocess
import sys
from itertools import combinations
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import pytest

import graphistry
from graphistry.layout import layered
from graphistry.layout.layered import LayeredLayout, count_crossings, has_cycle, layered_layout


def _layout(edges: List[Tuple[int, int]], n: int, root: Optional[int] = None) -> LayeredLayout:
    src, dst = np.array(edges, dtype=np.int64).reshape(-1, 2).T
    return layered_layout(src, dst, n, root)


def _random_edges(seed: int) -> Tuple[np.ndarray, np.ndarray, int]:
    rng = np.random.RandomState(seed)
    n, m = rng.randint(1, 14), rng.randint(0, 24)
    return rng.randint(0, n, m), rng.randint(0, n, m), n


def _segment_crossings(edges: List[Tuple[int, int]], out: LayeredLayout) -> int:
    def side(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
        return np.sign(round((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]), 9))

    points = np.c_[out.x, out.level]
    segments = [(points[s], points[d]) for s, d in edges]
    return sum(
        side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0
        for (a, b), (c, d) in combinations(segments, 2))


def test_tree_centers_parents_and_has_no_crossings() -> None:
    edges = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6), (2, 7)]
    out = _layout(edges, 8)
    assert out.level.tolist() == [0, 1, 1, 2, 2, 2, 2, 2]
    assert out.x.tolist() == [2.0, 0.5, 3.0, 0.0, 1.0, 2.0, 3.0, 4.0]
    assert _segment_crossings(edges, out) == 0


def test_dag_levels_follow_the_longest_path() -> None:
    assert _layout([(0, 1), (1, 2), (0, 2), (2, 3), (0, 3)], 4).level.tolist() == [0, 1, 2, 3]


def test_ring_flips_only_the_closing_edge() -> None:
    assert _layout([(0, 1), (1, 2), (2, 3), (3, 0)], 4).level.tolist() == [0, 1, 2, 3]


def test_cycle_is_entered_where_the_rest_of_the_graph_points() -> None:
    assert _layout([(2, 0), (0, 1), (1, 2), (3, 2)], 4).level.tolist() == [2, 3, 1, 0]


def test_cycle_entry_ignores_nodes_after_the_cycle() -> None:
    assert _layout([(0, 1), (1, 0), (1, 2), (3, 2)], 4).level.tolist() == [1, 0, 1, 0]


def test_root_turns_upstream_edges_around() -> None:
    assert _layout([(0, 1), (0, 2), (3, 2)], 4, root=1).level.tolist() == [1, 0, 2, 3]


def test_ordering_removes_avoidable_crossings() -> None:
    edges = [(0, 3), (0, 4), (1, 5), (1, 3), (2, 4), (3, 6), (4, 7), (5, 6)]
    assert _segment_crossings(edges, _layout(edges, 8)) == 0


def test_components_do_not_share_columns() -> None:
    out = _layout([(0, 1), (0, 2), (1, 3), (2, 3), (4, 5), (4, 6), (5, 7), (6, 7)], 9)
    assert out.level.tolist() == [0, 1, 1, 2, 0, 1, 1, 2, 0]
    assert out.x[:4].max() < out.x[4:8].min() <= out.x[4:8].max() < out.x[8]


@pytest.mark.parametrize("edges,n", [([], 0), ([], 3), ([(0, 0)], 1), ([(0, 1), (0, 1), (1, 1)], 2)])
def test_degenerate_edges(edges: List[Tuple[int, int]], n: int) -> None:
    out = _layout(edges, n)
    assert len(out.level) == len(out.x) == n
    assert np.isfinite(out.x).all()


@pytest.mark.parametrize("entry_rounds", [0, layered.CYCLE_ENTRY_ROUNDS])
@pytest.mark.parametrize("rooted", [False, True])
def test_random_graphs_keep_the_layout_rules(monkeypatch: pytest.MonkeyPatch, entry_rounds: int, rooted: bool) -> None:
    monkeypatch.setattr(layered, "CYCLE_ENTRY_ROUNDS", entry_rounds)
    for seed in range(150):
        src, dst, n = _random_edges(seed)
        out = layered_layout(src, dst, n, seed % n if rooted else None)
        order = np.lexsort((out.x, out.level))
        same_level = np.diff(out.level[order]) == 0
        assert (np.diff(out.x[order])[same_level] >= 1 - 1e-9).all(), seed
        loops = src == dst
        assert (out.level[src] != out.level[dst])[~loops].all(), seed
        if rooted:
            assert out.level[seed % n] == 0
        elif not has_cycle(src, dst, n):
            assert (out.level[src] < out.level[dst]).all(), seed


def test_has_cycle_matches_node_removal() -> None:
    for seed in range(200):
        src, dst, n = _random_edges(seed)
        live, before = set(range(n)), -1
        while len(live) != before:
            before = len(live)
            live &= {d for s, d in zip(src.tolist(), dst.tolist()) if s in live}
        assert has_cycle(src, dst, n) == bool(live), seed


def test_count_crossings_matches_pairwise_count() -> None:
    rng = np.random.RandomState(0)
    for _ in range(100):
        top, bottom, m = rng.randint(1, 8), rng.randint(1, 8), rng.randint(0, 20)
        src, dst = rng.randint(0, top, m), top + rng.randint(0, bottom, m)
        rank = np.r_[rng.permutation(top), top + rng.permutation(bottom)]
        pairs = combinations(zip(rank[src], rank[dst]), 2)
        assert count_crossings(src, dst, rank) == sum((a - c) * (b - d) < 0 for (a, b), (c, d) in pairs)


def test_virtual_node_budget_still_places_every_node(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(layered, "VIRTUAL_NODE_FACTOR", 0)
    out = _layout([(i, i + 1) for i in range(9)] + [(0, 9), (0, 5)], 10)
    assert out.level.tolist() == list(range(10))
    assert np.isfinite(out.x).all()


HASH_SEED_SCRIPT = """
import pandas as pd, graphistry
ids = [f"n{i * 7 % 40}" for i in range(80)]
edges = pd.DataFrame({"s": ids[:60], "d": [ids[(i * i + 3) % 80] for i in range(60)]})
print(graphistry.edges(edges, "s", "d").tree_layout()._nodes.to_csv(index=False))
"""


def test_tree_layout_is_equal_across_hash_seeds() -> None:
    outputs = {
        subprocess.run(
            [sys.executable, "-c", HASH_SEED_SCRIPT], env={**os.environ, "PYTHONHASHSEED": seed},
            check=True, stdout=subprocess.PIPE).stdout
        for seed in ("0", "1", "42")}
    assert len(outputs) == 1 and b"level" in outputs.pop()


def test_tree_layout_places_disconnected_components_and_isolated_nodes() -> None:
    edges = pd.DataFrame({"s": ["a", "a", "x"], "d": ["b", "c", "y"]})
    nodes = pd.DataFrame({"n": ["a", "b", "c", "x", "y", "alone"]})
    out = graphistry.edges(edges, "s", "d").nodes(nodes, "n").tree_layout(width=30)._nodes
    assert out["level"].tolist() == [0, 1, 1, 0, 1, 0]
    assert out["y"].tolist() == [1, 0, 0, 1, 0, 1]
    assert out["x"].tolist() == [5.0, 0.0, 10.0, 20.0, 20.0, 30.0]


def test_tree_layout_handles_null_ids_and_does_not_change_inputs() -> None:
    edges = pd.DataFrame({"s": ["a", None, "b"], "d": ["b", "a", None]})
    nodes = pd.DataFrame({"n": ["a", "b", None]})
    before = nodes.copy()
    out = graphistry.edges(edges, "s", "d").nodes(nodes, "n").tree_layout()._nodes
    assert out["level"].tolist() == [0, 1, 0]
    assert out["x"].tolist() == [0.0, 0.0, 1.0]
    pd.testing.assert_frame_equal(nodes, before)


def test_tree_layout_places_every_node_when_the_first_has_a_self_loop() -> None:
    edges = pd.DataFrame({"s": [0, 0, 1], "d": [0, 1, 2]})
    out = graphistry.edges(edges, "s", "d").tree_layout()._nodes
    assert out["level"].tolist() == [0, 1, 2]
    assert out["y"].tolist() == [2, 1, 0]


def test_tree_layout_keeps_64_bit_ids_apart() -> None:
    base = 2**60
    edges = pd.DataFrame({"s": [base, base + 1], "d": [base + 1, base + 2]})
    out = graphistry.edges(edges, "s", "d").tree_layout()._nodes
    assert out["level"].tolist() == [0, 1, 2]


def test_tree_layout_ignores_an_unknown_root() -> None:
    g = graphistry.edges(pd.DataFrame({"s": ["a"], "d": ["b"]}), "s", "d")
    pd.testing.assert_frame_equal(g.tree_layout(root="missing")._nodes, g.tree_layout()._nodes)


@pytest.mark.parametrize("edges", [[("a", "b"), ("b", "a")], [("a", "b"), ("b", "b")]])
def test_tree_layout_rejects_cycles_on_request(edges: List[Tuple[str, str]]) -> None:
    g = graphistry.edges(pd.DataFrame(edges, columns=["s", "d"]), "s", "d")
    with pytest.raises(ValueError, match="cycle"):
        g.tree_layout(allow_cycles=False)


@pytest.mark.parametrize("node_dtype,edge_dtype", [
    ("int64", "uint64"), ("uint64", "int64"), ("Int64", "UInt64"), ("UInt64", "Int64"),
])
def test_tree_layout_distinct_large_ids(node_dtype: str, edge_dtype: str) -> None:
    ids = [2**53 + i for i in range(3)]
    nodes = pd.DataFrame({"id": ids}, dtype=node_dtype)
    edges = pd.DataFrame({"src": ids[:-1], "dst": ids[1:]}, dtype=edge_dtype)
    g = graphistry.nodes(nodes, "id").edges(edges, "src", "dst")
    result = g.tree_layout()._nodes
    assert result["id"].tolist() == ids
    assert result["level"].tolist() == [0, 1, 2]
