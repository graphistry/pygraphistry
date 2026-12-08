"""Assertions shared by optional GPU dataframe backend tests."""

import numpy as np


def _as_rows(frame):
    if hasattr(frame, "to_pandas"):
        frame = frame.to_pandas()
    if hasattr(frame, "to_dicts"):
        return frame.to_dicts()
    return frame.to_dict(orient="records")


def assert_graph_frame_family(result, frame_type):
    """Check that a graph result retains both dataframe frames in its input family."""
    assert isinstance(result._nodes, frame_type)
    assert isinstance(result._edges, frame_type)


def assert_pagerank_result(result, frame_type, node_count=3):
    """Check a backend-preserving PageRank result has normalized finite scores."""
    assert_graph_frame_family(result, frame_type)
    rows = sorted(_as_rows(result._nodes), key=lambda row: row["id"])
    scores = np.asarray([row["pagerank"] for row in rows], dtype=np.float64)
    assert scores.shape == (node_count,)
    assert np.isfinite(scores).all()
    assert (scores >= 0).all()
    np.testing.assert_allclose(scores.sum(), 1.0, rtol=1e-12, atol=1e-12)


def assert_scipy_pagerank_roundtrip(graph, frame_type):
    """Check SciPy results retain the backend and contain valid PageRank values."""
    assert_pagerank_result(graph.compute_scipy("pagerank"), frame_type)
