"""CPU-only regression tests for bin/check-gfql.sh's pytest exit handling."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
CHECK_SCRIPT = REPO_ROOT / "bin" / "check-gfql.sh"


def _fixture_repo(tmp_path: Path, *, failing_test: bool = False) -> Path:
    repo = tmp_path / "repo"
    bin_dir = repo / "bin"
    tests_dir = repo / "graphistry" / "tests"
    compute_dir = tests_dir / "compute"
    bin_dir.mkdir(parents=True)
    compute_dir.mkdir(parents=True)

    # The Polars lane is stubbed below, so only satisfy the script's import
    # preflight without requiring the optional dependency in minimal CI jobs.
    (repo / "polars.py").write_text("", encoding="utf-8")

    check_script = bin_dir / "check-gfql.sh"
    shutil.copyfile(CHECK_SCRIPT, check_script)
    check_script.chmod(0o755)

    # The Polars CPU lane is outside the behavior under test. Keep the real
    # check-gfql.sh control flow while making that lane a deterministic no-op.
    polars_script = bin_dir / "test-polars.sh"
    polars_script.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    polars_script.chmod(0o755)

    (tests_dir / "conftest.py").write_text(
        "import os\n"
        "import pytest\n"
        "\n"
        "def pytest_configure(config):\n"
        "    if 'workerinput' in vars(config) and os.environ.get('CHECK_GFQL_TEST_FAIL_WORKER') == '1':\n"
        "        raise pytest.UsageError('simulated worker startup failure')\n",
        encoding="utf-8",
    )
    (compute_dir / "test_sentinel.py").write_text("def test_sentinel():\n    assert True\n", encoding="utf-8")
    if failing_test:
        (compute_dir / "test_failure.py").write_text(
            "def test_failure():\n    assert False, 'intentional check-gfql failure'\n",
            encoding="utf-8",
        )

    # `check-gfql.sh` uses `-n auto` in its pandas lane. Cap that lane in the
    # fixture so test cost does not depend on the DGX host's reported CPUs.
    python_wrapper = bin_dir / "python"
    python_wrapper.write_text(
        "#!/usr/bin/env python3\n"
        "import os\n"
        "import sys\n"
        "\n"
        "args = sys.argv[1:]\n"
        "for index, arg in enumerate(args[:-1]):\n"
        "    if arg == '-n' and args[index + 1] == 'auto':\n"
        "        args[index + 1] = '2'\n"
        "if '-m' in args:\n"
        "    module_index = args.index('-m')\n"
        "    if args[module_index + 1] == 'pytest':\n"
        "        if os.environ.pop('TEST_CUDF', None) == '1' or os.environ.pop('TEST_POLARS_GPU', None) == '1':\n"
        "            os.environ['CHECK_GFQL_TEST_FAIL_WORKER'] = '1'\n"
        "        args[module_index + 2:module_index + 2] = ['-p', 'graphistry.tests.conftest']\n"
        f"os.execv({sys.executable!r}, [{sys.executable!r}, *args])\n",
        encoding="utf-8",
    )
    python_wrapper.chmod(0o755)
    return repo


def _run_check(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHON_BIN"] = str(repo / "bin" / "python")
    env["PYTEST_ADDOPTS"] = "--max-worker-restart=0"
    env.pop("TEST_CUDF", None)
    env.pop("TEST_POLARS_GPU", None)
    env.pop("CHECK_GFQL_TEST_FAIL_WORKER", None)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT), env.get("PYTHONPATH", "")])
    return subprocess.run(
        ["bash", str(repo / "bin" / "check-gfql.sh"), "--no-lint", *args],
        cwd=repo,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.mark.parametrize(
    ("switch", "lane"),
    [("--cudf", "cudf"), ("--polars-gpu", "polars-gpu")],
)
@pytest.mark.parametrize("with_filter", [False, True])
def test_worker_startup_failure_fails_named_gpu_lane(tmp_path: Path, switch: str, lane: str, with_filter: bool) -> None:
    repo = _fixture_repo(tmp_path)
    args = [switch]
    if with_filter:
        args.extend(["--", "-k", "test_sentinel"])

    result = _run_check(repo, *args)

    assert result.returncode != 0, result.stdout + result.stderr
    assert f"FAIL  {lane}" in result.stdout
    assert f"first failing step: {lane}" in result.stdout
    assert "no tests matched" not in result.stdout.split("=== summary", 1)[-1]
    assert "xdist worker/collection failure" in result.stdout


def test_genuine_unmatched_filter_is_reported_as_no_tests(tmp_path: Path) -> None:
    repo = _fixture_repo(tmp_path)

    result = _run_check(repo, "--", "-k", "nonexistent_filter_xyz")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "none  pandas (no tests matched)" in result.stdout
    assert "first failing step:" not in result.stdout


def test_normal_passing_execution_exits_zero(tmp_path: Path) -> None:
    repo = _fixture_repo(tmp_path)

    result = _run_check(repo)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "ok    pandas" in result.stdout
    assert "ok    polars" in result.stdout
    assert "first failing step:" not in result.stdout


def test_ordinary_test_failure_is_reported_as_fail(tmp_path: Path) -> None:
    repo = _fixture_repo(tmp_path, failing_test=True)

    result = _run_check(repo)

    assert result.returncode != 0, result.stdout + result.stderr
    assert "FAIL  pandas" in result.stdout
    assert "first failing step: pandas" in result.stdout


def test_xdist_hook_is_safe_when_xdist_is_disabled(tmp_path: Path) -> None:
    test_file = tmp_path / "test_clean.py"
    test_file.write_text("def test_clean():\n    assert True\n", encoding="utf-8")
    env = os.environ.copy()
    env.pop("TEST_CUDF", None)
    env.pop("TEST_POLARS_GPU", None)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT), env.get("PYTHONPATH", "")])

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "graphistry.tests.conftest",
            "-p",
            "no:xdist",
            str(test_file),
        ],
        cwd=tmp_path,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed" in result.stdout
