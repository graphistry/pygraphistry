"""Pins the centralized cuDF lane audit in bin/ci/ci_gpu_gate_audit.py."""

import importlib.util
import os
import shlex
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
AUDIT_PATH = os.path.join(REPO_ROOT, "bin", "ci", "ci_gpu_gate_audit.py")

pytestmark = pytest.mark.skipif(
    not os.path.exists(AUDIT_PATH), reason="audit script is not shipped in the installed package"
)


def _load_audit():
    spec = importlib.util.spec_from_file_location("ci_gpu_gate_audit", AUDIT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


AUDIT = _load_audit() if os.path.exists(AUDIT_PATH) else None


@pytest.mark.parametrize("lane", ["cudf", "polars-gpu"])
def test_local_gpu_checks_keep_startup_in_the_pytest_process(lane):
    with open(os.path.join(REPO_ROOT, "bin", "check-gfql.sh"), encoding="utf-8") as runner:
        commands = [shlex.split(line, comments=True) for line in runner if f'run_step "{lane}"' in line]
    (command,) = commands
    assert "pytest" in command
    assert command[-2:] == ["-n", "0"]


def test_audit_finds_executable_environment_reads_but_ignores_strings(tmp_path):
    (tmp_path / "test_sample.py").write_text(
        '"""TEST_CUDF is mentioned in this docstring."""\n'
        'MESSAGE = "os.environ.get(\\"TEST_CUDF\\")"\n'
        'import os\n'
        'enabled = os.environ.get("TEST_CUDF") == "1"\n'
        'bracketed = os.environ["TEST_CUDF"]\n'
        'present = "TEST_CUDF" in os.environ\n'
        'dynamic = __import__("os").environ.get("TEST_CUDF")\n'
        'from os import environ as process_env\n'
        'aliased = process_env.get("TEST_CUDF")\n'
        'read = os.getenv("TEST_CUDF")\n'
        'from os import getenv as read_flag\n'
        'alias_read = read_flag("TEST_CUDF")\n'
        'dynamic_subscript = __import__("os").environ["TEST_CUDF"]\n'
        'from os import environ as second_env\n'
        'alias_subscript = second_env["TEST_CUDF"]\n',
        encoding="utf-8",
    )
    reads, errors = AUDIT.find_flag_reads(tmp_path)  # type: ignore[attr-defined]
    assert errors == []
    assert [line.rsplit(":", 1)[-1] for line in reads] == ["4", "5", "6", "7", "9", "10", "12", "13", "15"]


def test_audit_finds_raw_polars_gpu_environment_reads(tmp_path):
    sample = tmp_path / "test_sample.py"
    sample.write_text('import os\nenabled = os.environ.get("TEST_POLARS_GPU") == "1"\n', encoding="utf-8")
    reads, errors = AUDIT.find_flag_reads(tmp_path, "TEST_POLARS_GPU")  # type: ignore[attr-defined]
    assert errors == []
    assert len(reads) == 1


def test_repository_has_no_raw_reads_outside_the_shared_modules():
    for flag in (AUDIT.FLAG, AUDIT.POLARS_GPU_FLAG):  # type: ignore[attr-defined]
        reads, errors = AUDIT.find_flag_reads(AUDIT.TESTS, flag)  # type: ignore[attr-defined]
        assert errors == []
        leaks = [
            where for where in reads
            if os.path.basename(where.split(":", 1)[0]) not in {"gpu_lanes.py", "conftest.py"}
        ]
        assert leaks == []


def test_the_repository_conftest_uses_the_central_rule():
    assert AUDIT.central_rule_present(AUDIT.CONFTEST.read_text(encoding="utf-8"))  # type: ignore[attr-defined]


@pytest.mark.parametrize("conftest", [
    "",
    'from graphistry.tests.gpu_lanes import CUDF_LANE\nif not CUDF_LANE: pass\n',
    'from graphistry.tests.gpu_lanes import CUDF_LANE\ndef pytest_configure(config):\n    if CUDF_LANE: pass\n',
])
def test_a_conftest_without_both_central_rules_is_flagged(conftest):
    assert not AUDIT.central_rule_present(conftest)  # type: ignore[attr-defined]


def test_workflow_cross_check_stays_enabled(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    repo = tmp_path / "repo"
    tests = repo / "graphistry" / "tests"
    workflows = repo / ".github" / "workflows"
    tests.mkdir(parents=True)
    workflows.mkdir(parents=True)
    (tests / "gpu_lanes.py").write_text(
        'CUDF_LANE = os.environ.get("TEST_CUDF") == "1"\n'
        'POLARS_GPU_LANE = os.environ.get("TEST_POLARS_GPU") == "1"\n', encoding="utf-8"
    )
    (tests / "conftest.py").write_text(
        'from graphistry.tests.gpu_lanes import CUDF_LANE, POLARS_GPU_LANE\n'
        'def _hide_cudf(modules=sys.modules):\n    modules["cudf"] = None\n'
        'def _hide_cudf_polars(modules=sys.modules):\n    modules["cudf_polars"] = None\n'
        'if not CUDF_LANE:\n    _hide_cudf()\n'
        'if not POLARS_GPU_LANE:\n    _hide_cudf_polars()\n'
        'def _check_cudf_runtime():\n    pass\n'
        'def _polars_gpu_unusable_reason():\n    return None\n'
        'def pytest_configure(config):\n    if CUDF_LANE:\n        _check_cudf_runtime()\n'
        '    if POLARS_GPU_LANE:\n        _polars_gpu_unusable_reason()\n',
        encoding="utf-8",
    )
    develop = repo / "DEVELOP.md"
    develop.write_text("no CI lane executes cuDF\n", encoding="utf-8")
    monkeypatch.setattr(AUDIT, "REPO", repo)  # type: ignore[attr-defined]
    monkeypatch.setattr(AUDIT, "TESTS", tests)  # type: ignore[attr-defined]
    monkeypatch.setattr(AUDIT, "WORKFLOWS", workflows)  # type: ignore[attr-defined]
    monkeypatch.setattr(AUDIT, "DEVELOP", develop)  # type: ignore[attr-defined]
    monkeypatch.setattr(AUDIT, "CONFTEST", tests / "conftest.py")  # type: ignore[attr-defined]
    monkeypatch.setattr(AUDIT, "HELPER", tests / "gpu_lanes.py")  # type: ignore[attr-defined]

    assert AUDIT.main() == 0  # type: ignore[attr-defined]
    (workflows / "ci.yml").write_text("env: TEST_CUDF=1\n", encoding="utf-8")
    assert AUDIT.main() == 1  # type: ignore[attr-defined]
    assert "remove the" in capsys.readouterr().err
