"""
Benchmark: tree_layout()'s layered layout against the legacy SugiyamaLayout.

Usage:
  python3 benchmarks/layout/layered.py [--sizes 100 1000 10000] [--legacy-max 1000]

Prints a Markdown table: seconds (best of 3) and straight-line edge crossings.
Crossings are counted for graphs of up to 2000 nodes; "error" marks a legacy failure.
"""
import argparse
import sys
import time
from pathlib import Path
from typing import Callable, Dict, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from graphistry.layout.layered import layered_layout  # noqa: E402
from graphistry.layout.sugiyama import SugiyamaLayout  # noqa: E402

Edges = Tuple[np.ndarray, np.ndarray]
Points = Tuple[np.ndarray, np.ndarray]


def make_graphs(n: int) -> Dict[str, Edges]:
    rng = np.random.RandomState(0)
    children = np.arange(1, n)
    parents = (rng.random_sample(n - 1) * (children // 2 + 1)).astype(int)
    a, b = rng.randint(0, n, (2, n // 5))
    low, high = np.minimum(a, b), np.maximum(a, b)
    return {
        "tree": (parents, children),
        "dag": (np.r_[parents, low[low < high]], np.r_[children, high[low < high]]),
        "cyclic": (np.r_[parents, a], np.r_[children, b]),
    }


def run_new(src: np.ndarray, dst: np.ndarray, n: int) -> Points:
    out = layered_layout(src, dst, n)
    return out.x, out.level


def run_legacy(src: np.ndarray, dst: np.ndarray, n: int) -> Points:
    graph = SugiyamaLayout.graph_from_pandas(pd.DataFrame({"s": src, "d": dst}), "s", "d")
    out = SugiyamaLayout.arrange(graph, topological_coordinates=True, include_levels=True)
    return np.array([out[i][0] for i in range(n)]), np.array([out[i][2] for i in range(n)])


def segment_crossings(src: np.ndarray, dst: np.ndarray, points: Points) -> int:
    x, y = points
    ax, ay, bx, by = x[src], y[src], x[dst], y[dst]

    def side(px: np.ndarray, py: np.ndarray) -> np.ndarray:
        cross = (bx - ax)[:, None] * (py[None] - ay[:, None]) - (by - ay)[:, None] * (px[None] - ax[:, None])
        return np.sign(np.round(cross, 12))

    straddles = side(ax, ay) * side(bx, by) < 0
    return int((straddles & straddles.T).sum() // 2)


def measure(run: Callable[[np.ndarray, np.ndarray, int], Points], edges: Edges, n: int) -> Tuple[str, str]:
    best, crossings = float("inf"), "-"
    for _ in range(3):
        start = time.perf_counter()
        try:
            points = run(*edges, n)
        except (TypeError, RecursionError):
            return "error", "error"
        best = min(best, time.perf_counter() - start)
    if n <= 2000:
        crossings = str(segment_crossings(*edges, points))
    return f"{best:.3f}", crossings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[100, 1000, 10000])
    parser.add_argument("--legacy-max", type=int, default=1000)
    args = parser.parse_args()
    print("| graph | nodes | edges | new (s) | legacy (s) | new crossings | legacy crossings |")
    print("|---|---|---|---|---|---|---|")
    for n in args.sizes:
        for name, edges in make_graphs(n).items():
            new = measure(run_new, edges, n)
            old = measure(run_legacy, edges, n) if n <= args.legacy_max else ("-", "-")
            print(f"| {name} | {n} | {len(edges[0])} | {new[0]} | {old[0]} | {new[1]} | {old[1]} |", flush=True)


if __name__ == "__main__":
    main()
