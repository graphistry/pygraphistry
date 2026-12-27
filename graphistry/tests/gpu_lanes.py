"""Shared opt-in switches for GPU-specific test lanes."""

import os

import pytest

CUDF_LANE = os.environ.get("TEST_CUDF") == "1"


def polars_gpu_lane_on(environ=os.environ) -> bool:
    """Return whether the polars-gpu test lane was explicitly enabled."""
    return environ.get("TEST_POLARS_GPU") == "1"


POLARS_GPU_LANE = polars_gpu_lane_on()
requires_cudf = pytest.mark.skipif(not CUDF_LANE, reason="cuDF lane off: set TEST_CUDF=1")


def skip_unless_cudf() -> None:
    """Skip the current test unless the cuDF lane was explicitly enabled."""
    if not CUDF_LANE:
        pytest.skip("cuDF lane off: set TEST_CUDF=1")
