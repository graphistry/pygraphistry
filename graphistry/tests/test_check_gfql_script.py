"""bin/check-gfql.sh: a GPU lane that ran no tests passes only as a
deliberate empty selection, never after its xdist workers fail (#2653)."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
BASH = shutil.which("bash")

# Stands in for python: imports succeed, and only the GPU lane's pytest run
# takes the outcome under test; the pandas lane passes.
FAKE_PYTHON = """#!/bin/bash
[ "$1" = "-c" ] && exit 0
if [ -z "${TEST_CUDF:-}${TEST_POLARS_GPU:-}" ]; then echo "1 passed"; exit 0; fi
case "$FAKE_PYTEST" in
  worker-down)
    echo "[gw0] node down: simulated worker startup failure"
    echo "no tests ran"; exit 5 ;;
  empty) echo "no tests ran"; exit 5 ;;
  *) echo "1 passed"; exit 0 ;;
esac
"""


def _run(tmp_path, lane, outcome, pytest_args, extra_env=None):
    (tmp_path / "bin").mkdir()
    shutil.copy(REPO / "bin" / "check-gfql.sh", tmp_path / "bin" / "check-gfql.sh")
    (tmp_path / "bin" / "test-polars.sh").write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    fake = tmp_path / "fake-python"
    fake.write_text(FAKE_PYTHON, encoding="utf-8")
    for script in (fake, tmp_path / "bin" / "check-gfql.sh", tmp_path / "bin" / "test-polars.sh"):
        script.chmod(0o755)
    # A GPU flag inherited from the parent would make the fake pandas step take the GPU outcome.
    env = {key: value for key, value in os.environ.items() if key not in ("TEST_CUDF", "TEST_POLARS_GPU")}
    env.update({"PYTHON_BIN": fake.as_posix(), "FAKE_PYTEST": outcome, **(extra_env or {})})
    args = [BASH, (tmp_path / "bin" / "check-gfql.sh").as_posix(), "--no-lint", lane]
    if pytest_args:
        args += ["--", *pytest_args]
    return subprocess.run(args, env=env, capture_output=True, text=True, timeout=60)


@pytest.mark.skipif(BASH is None, reason="needs bash")
@pytest.mark.parametrize("lane", ["--cudf", "--polars-gpu"])
@pytest.mark.parametrize(
    ("outcome", "pytest_args", "summary", "rc"),
    [
        ("worker-down", [], "FAIL  {name} (no tests ran)", 1),
        ("worker-down", ["-k", "nothing"], "FAIL  {name} (no tests ran)", 1),
        ("empty", [], "FAIL  {name} (no tests ran)", 1),
        ("empty", ["-k", "nothing"], "none  {name} (no tests matched)", 0),
        ("empty", ["-knothing"], "none  {name} (no tests matched)", 0),
        ("empty", ["-m", "nothing"], "none  {name} (no tests matched)", 0),
        ("empty", ["--tb=short"], "FAIL  {name} (no tests ran)", 1),
        ("pass", [], "ok    {name}", 0),
    ],
    ids=[
        "worker-down", "worker-down-with-filter", "empty-without-filter", "unmatched-filter",
        "unmatched-attached-filter", "unmatched-marker", "empty-with-non-filter-option", "pass",
    ],
)
def test_gpu_lane_with_no_tests_run_fails_unless_a_filter_matched_nothing(
    tmp_path, lane, outcome, pytest_args, summary, rc
):
    result = _run(tmp_path, lane, outcome, pytest_args)

    name = lane[2:]
    lines = result.stdout.splitlines()
    assert summary.format(name=name) in lines, result.stdout
    assert result.returncode == rc, result.stdout + result.stderr
    if rc:
        assert f"first failing step: {name}" in lines


@pytest.mark.skipif(BASH is None, reason="needs bash")
@pytest.mark.parametrize("lane", ["--cudf", "--polars-gpu"])
def test_unmatched_filter_fails_when_the_output_cannot_be_captured(tmp_path, lane):
    """Without a capture there is no way to rule out a worker that went down."""
    result = _run(tmp_path, lane, "empty", ["-k", "nothing"], {"TMPDIR": (tmp_path / "missing").as_posix()})

    name = lane[2:]
    lines = result.stdout.splitlines()
    assert f"FAIL  {name} (no tests ran)" in lines, result.stdout
    assert result.returncode == 1, result.stdout + result.stderr


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_an_inherited_gpu_flag_does_not_reach_the_pandas_step(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_CUDF", "1")
    monkeypatch.setenv("TEST_POLARS_GPU", "1")
    result = _run(tmp_path, "--cudf", "worker-down", [])

    lines = result.stdout.splitlines()
    assert "ok    pandas" in lines, result.stdout
    assert "FAIL  cudf (no tests ran)" in lines, result.stdout
