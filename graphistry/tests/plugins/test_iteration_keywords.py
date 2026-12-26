"""tol= and max_iter= mean the same as the same value in params, on every plugin that takes it there."""
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest

import graphistry

# tests/plugins has folders named graphblas, networkit and scipy, which satisfy `import x` when x is not installed
REAL_MODULE = {"graphblas": "graphblas.semiring", "networkit": "networkit.centrality", "scipy": "scipy.sparse"}
PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 4), (2, 5), (3, 5), (3, 6), (4, 6), (5, 6), (6, 0), (6, 1), (2, 0)]
CASES = [
    ("scipy", "compute_scipy", "eigenvector_centrality"), ("scipy", "compute_scipy", "katz_centrality"),
    ("graphblas", "compute_graphblas", "eigenvector_centrality"), ("graphblas", "compute_graphblas", "katz_centrality"),
    ("graphblas", "compute_graphblas", "hits"), ("graphblas", "compute_graphblas", "personalized_pagerank"),
    ("networkit", "compute_networkit", "katz_centrality"),
]


def run(frames: str, method: str, alg: str, **kwargs: Any) -> Any:
    nodes, edges = pd.DataFrame({"id": range(7)}), pd.DataFrame(PAIRS, columns=["s", "d"])
    if frames == "polars":
        pl = pytest.importorskip("polars")
        nodes, edges = pl.from_pandas(nodes), pl.from_pandas(edges)
    if alg == "personalized_pagerank":
        kwargs["params"] = {"personalization": {0: 1.0}, **kwargs.get("params", {})}
    try:
        frame = getattr(graphistry.nodes(nodes, "id").edges(edges, "s", "d"), method)(alg, **kwargs)._nodes
    except Exception as exc:  # non-convergence is an outcome the two spellings must share
        return type(exc).__name__ + " " + str(exc)[:60]
    frame = frame.to_pandas() if frames == "polars" else frame
    return np.round(frame.drop(columns="id").to_numpy(dtype=float), 9).tolist()


def loosest(library: str, alg: str) -> Dict[str, object]:
    return {"tol": 0.9} if library != "graphblas" or alg != "hits" else {"tol": 0.5}


@pytest.mark.parametrize("frames", ["pandas", "polars"])
@pytest.mark.parametrize("library,method,alg", CASES)
def test_tol_keyword_matches_params(library: str, method: str, alg: str, frames: str) -> None:
    pytest.importorskip(REAL_MODULE[library])
    option = loosest(library, alg)

    assert run(frames, method, alg, **option) == run(frames, method, alg, params=dict(option))
    assert run(frames, method, alg, **option) != run(frames, method, alg), "tol has no effect here, so this proves nothing"


@pytest.mark.parametrize("library,method,alg", [case for case in CASES if case[0] != "networkit"])
def test_max_iter_keyword_matches_params(library: str, method: str, alg: str) -> None:
    pytest.importorskip(REAL_MODULE[library])

    assert run("pandas", method, alg, max_iter=1) == run("pandas", method, alg, params={"max_iter": 1})
    assert run("pandas", method, alg, max_iter=1) != run("pandas", method, alg), "max_iter has no effect here"


@pytest.mark.parametrize("library,method,alg", CASES)
def test_params_wins_over_the_keyword(library: str, method: str, alg: str) -> None:
    pytest.importorskip(REAL_MODULE[library])

    assert run("pandas", method, alg, tol=0.9, params={"tol": 1e-9}) == run("pandas", method, alg, params={"tol": 1e-9})


@pytest.mark.parametrize("library,method", [("scipy", "compute_scipy"), ("graphblas", "compute_graphblas"),
                                            ("networkit", "compute_networkit")])
def test_omitted_keywords_keep_the_pagerank_defaults(library: str, method: str) -> None:
    pytest.importorskip(REAL_MODULE[library])
    explicit: Dict[str, Any] = {"tol": 1e-9} if library == "networkit" else {"tol": 1e-6, "max_iter": 100}

    assert run("pandas", method, "pagerank") == run("pandas", method, "pagerank", **explicit)
