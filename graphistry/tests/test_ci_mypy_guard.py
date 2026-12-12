"""Pins for bin/ci/ci_mypy_guard.py: what the ratchet must fail on, and what it must not."""

import importlib.util
import json
import os
import re
import subprocess
import sys
from typing import Any, Dict, List, Optional

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GUARD_PATH = os.path.join(REPO_ROOT, "bin", "ci", "ci_mypy_guard.py")
BASELINE_PATH = os.path.join(REPO_ROOT, "bin", "ci", "ci_mypy_baseline.json")
CONFIG_PATH = os.path.join(REPO_ROOT, "mypy.ini")
TYPECHECK_SH = os.path.join(REPO_ROOT, "bin", "typecheck.sh")
WORKFLOW_PATH = os.path.join(REPO_ROOT, ".github", "workflows", "ci.yml")


pytestmark = pytest.mark.skipif(
    not os.path.exists(GUARD_PATH), reason="guard script is not shipped in the installed package"
)


def _load_guard() -> Any:
    spec = importlib.util.spec_from_file_location("ci_mypy_guard", GUARD_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


GUARD = _load_guard() if os.path.exists(GUARD_PATH) else None


def diagnostic(path: str, line: int = 1, severity: str = "error") -> Dict[str, Any]:
    return {
        "file": os.path.join(REPO_ROOT, path),
        "line": line,
        "column": 0,
        "message": "synthetic mypy finding at %s:%d" % (path, line),
        "hint": None,
        "code": "operator",
        "severity": severity,
    }


def version_entry(
    errors: Dict[str, int],
    files_checked: int = 400,
    mypy_version: str = "2.4.1",
) -> Dict[str, Any]:
    return {
        "mypy_version": mypy_version,
        "files_checked": files_checked,
        "errors": errors,
    }


def write_baseline_file(tmp_path: Any, entry: Optional[Dict[str, Any]] = None) -> str:
    path = tmp_path / "baseline.json"
    payload = {"versions": {"3.12": entry if entry is not None else version_entry({})}}
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def run(
    tmp_path: Any,
    diagnostics: List[Dict[str, Any]],
    errors: Dict[str, int],
    argv: Any = (),
    files_checked: int = 400,
) -> int:
    report_path = tmp_path / "mypy.jsonl"
    report_path.write_text(
        "\n".join(json.dumps(item) for item in diagnostics) + "\n", encoding="utf-8"
    )
    baseline_path = write_baseline_file(tmp_path, version_entry(errors, 400))
    args = [
        "--from-json", str(report_path),
        "--baseline", baseline_path,
        "--python-version", "3.12",
        "--mypy-version", "2.4.1",
        "--files-checked", str(files_checked),
    ]
    return GUARD.main(args + list(argv))


def run_with_entry(tmp_path: Any, entry: Dict[str, Any], files_checked: int = 400) -> int:
    report_path = tmp_path / "mypy.jsonl"
    report_path.write_text("", encoding="utf-8")
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(json.dumps({"versions": {"3.12": entry}}), encoding="utf-8")
    return GUARD.main(
        [
            "--from-json", str(report_path),
            "--baseline", str(baseline_path),
            "--python-version", "3.12",
            "--files-checked", str(files_checked),
        ]
    )


def _fake_runner(returncode: int, stdout: str, stderr: str = "") -> Any:
    """Replace the subprocess runner while keeping the version probe healthy."""

    def fake(args: Any, env: Any = None) -> Any:
        if list(args) == ["--version"]:
            return subprocess.CompletedProcess(args, 0, "mypy 2.4.1 (compiled: yes)\n", "")
        return subprocess.CompletedProcess(args, returncode, stdout, stderr)

    return fake


def test_a_new_error_in_a_file_with_no_budget_fails(tmp_path):
    found = [diagnostic("graphistry/a.py")]
    assert run(tmp_path, found, {}) == 1


def test_an_error_within_its_file_budget_passes(tmp_path):
    found = [diagnostic("graphistry/a.py")]
    assert run(tmp_path, found, {"graphistry/a.py": 1}) == 0


def test_one_more_error_than_the_budget_fails_and_prints_the_diagnostic(tmp_path, capsys):
    found = [diagnostic("graphistry/a.py", 1), diagnostic("graphistry/a.py", 2)]
    assert run(tmp_path, found, {"graphistry/a.py": 1}) == 1
    out = capsys.readouterr().out
    assert "graphistry/a.py:1: synthetic mypy finding at graphistry/a.py:1" in out
    assert "graphistry/a.py:2: synthetic mypy finding at graphistry/a.py:2" in out


def test_a_budget_does_not_carry_across_files(tmp_path):
    """Moved code is new code: b.py may not spend a.py's allowance."""
    found = [diagnostic("graphistry/b.py")]
    assert run(tmp_path, found, {"graphistry/a.py": 1}) == 1


def test_notes_do_not_count_as_errors(tmp_path):
    found = [diagnostic("graphistry/a.py", severity="note")]
    assert run(tmp_path, found, {}) == 0


def test_an_improvement_passes_but_strict_demands_the_baseline_be_relocked(tmp_path):
    found: List[Dict[str, Any]] = []
    assert run(tmp_path, found, {"graphistry/a.py": 2}) == 0
    assert run(tmp_path, found, {"graphistry/a.py": 2}, ["--strict"]) == 1


def test_report_always_exits_zero_even_over_budget(tmp_path):
    found = [diagnostic("graphistry/a.py")]
    assert run(tmp_path, found, {}, ["--report"]) == 0


def test_a_missing_python_version_is_not_a_silent_pass(tmp_path):
    found: List[Dict[str, Any]] = []
    assert run(tmp_path, found, {}) == 0
    report_path = tmp_path / "empty.jsonl"
    report_path.write_text("", encoding="utf-8")
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(json.dumps({"versions": {}}), encoding="utf-8")
    assert GUARD.main(
        ["--from-json", str(report_path), "--baseline", str(baseline_path),
         "--python-version", "3.9", "--files-checked", "400"]
    ) == 1


def test_a_run_that_sees_far_fewer_files_is_a_collapsed_gate_not_an_improvement(tmp_path, capsys):
    """Widening mypy.ini's exclude must not quiet this gate."""
    assert run(tmp_path, [], {}, files_checked=150) == 1
    assert "collapsed gate" in capsys.readouterr().out


def test_zero_files_checked_is_rejected(tmp_path, capsys):
    assert run(tmp_path, [], {}, files_checked=0) == 1
    assert "files_checked must be a positive integer" in capsys.readouterr().out


def test_writing_a_baseline_records_the_mypy_and_scope(tmp_path):
    out = tmp_path / "baseline.json"
    GUARD.write_baseline(str(out), "3.12", {"graphistry/a.py": 2}, 366, "2.4.1")
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["versions"]["3.12"] == version_entry({"graphistry/a.py": 2}, 366)
    assert "mypy" in written["_comment"]


def test_writing_one_version_keeps_the_other_versions(tmp_path):
    out = tmp_path / "baseline.json"
    GUARD.write_baseline(str(out), "3.11", {"graphistry/a.py": 1}, 366, "2.4.1")
    GUARD.write_baseline(str(out), "3.12", {"graphistry/b.py": 2}, 366, "2.4.1")
    written = json.loads(out.read_text(encoding="utf-8"))
    assert set(written["versions"]) == {"3.11", "3.12"}
    assert written["versions"]["3.11"]["errors"] == {"graphistry/a.py": 1}


def test_writing_a_baseline_rejects_falsey_or_negative_scope(tmp_path):
    for bad in (0, -1, True):
        with pytest.raises(GUARD.GuardError):
            GUARD.write_baseline(str(tmp_path / "baseline.json"), "3.12", {}, bad, "2.4.1")


def test_ci_keeps_all_seven_python_versions_in_the_typecheck_matrix():
    if not os.path.exists(WORKFLOW_PATH):
        pytest.skip("CI workflow is not shipped in the installed package")
    with open(WORKFLOW_PATH, "r", encoding="utf-8") as handle:
        workflow = handle.read()
    job = workflow.split("python-lint-types:", 1)[1].split("python-pyright:", 1)[0]
    matrix = re.search(r"python-version:\s*\[([^\]]+)\]", job)
    assert matrix is not None, "python-lint-types must declare a python-version matrix"
    versions = {entry.strip().strip("'\"") for entry in matrix.group(1).split(",")}
    assert versions == {"3.8", "3.9", "3.10", "3.11", "3.12", "3.13", "3.14"}


def test_committed_baseline_covers_the_whole_ci_matrix_and_validates():
    with open(BASELINE_PATH, "r", encoding="utf-8") as handle:
        baseline = json.load(handle)
    GUARD.validate_baseline(baseline)
    assert set(baseline["versions"]) == {"3.8", "3.9", "3.10", "3.11", "3.12", "3.13", "3.14"}
    for entry in baseline["versions"].values():
        assert entry["mypy_version"], "the baseline must record the mypy that produced it"
        assert entry["files_checked"] > 0
        assert entry["errors"], "a baseline entry that records no debt is suspicious"


# --- fail-closed runner -----------------------------------------------------


def test_non_json_output_is_not_a_clean_run(tmp_path, monkeypatch, capsys):
    baseline_path = write_baseline_file(tmp_path)
    monkeypatch.setattr(GUARD, "run_typecheck", _fake_runner(1, "not json\n"))
    assert GUARD.main(["--baseline", baseline_path, "--files-checked", "400"]) == 1
    assert "non-JSON" in capsys.readouterr().out


def test_truncated_json_output_is_not_a_clean_run(tmp_path, monkeypatch, capsys):
    baseline_path = write_baseline_file(tmp_path)
    complete = json.dumps(diagnostic("graphistry/a.py"))
    truncated = '{"file": "graphistry/a.py", "line": 2'
    monkeypatch.setattr(GUARD, "run_typecheck", _fake_runner(1, complete + "\n" + truncated))
    assert GUARD.main(["--baseline", baseline_path, "--files-checked", "400"]) == 1
    out = capsys.readouterr().out
    assert "non-JSON" in out or "truncated" in out


def test_a_mypy_crash_fails_even_without_a_traceback_in_stderr(tmp_path, monkeypatch, capsys):
    baseline_path = write_baseline_file(tmp_path)
    monkeypatch.setattr(GUARD, "run_typecheck", _fake_runner(2, "", "boom"))
    assert GUARD.main(["--baseline", baseline_path, "--files-checked", "400"]) == 1
    assert "failed to run" in capsys.readouterr().out


def test_exit_one_with_zero_parsed_errors_fails(tmp_path, monkeypatch, capsys):
    baseline_path = write_baseline_file(tmp_path)
    monkeypatch.setattr(GUARD, "run_typecheck", _fake_runner(1, ""))
    assert GUARD.main(["--baseline", baseline_path, "--files-checked", "400"]) == 1
    assert "exited 1 but no error diagnostics" in capsys.readouterr().out


def test_exit_one_with_only_notes_fails(tmp_path, monkeypatch, capsys):
    baseline_path = write_baseline_file(tmp_path)
    notes = json.dumps(diagnostic("graphistry/a.py", severity="note"))
    monkeypatch.setattr(GUARD, "run_typecheck", _fake_runner(1, notes + "\n"))
    assert GUARD.main(["--baseline", baseline_path, "--files-checked", "400"]) == 1
    assert "exited 1 but no error diagnostics" in capsys.readouterr().out


def test_a_traceback_with_diagnostics_fails(tmp_path, monkeypatch, capsys):
    baseline_path = write_baseline_file(tmp_path)
    found = json.dumps(diagnostic("graphistry/a.py")) + "\n"
    monkeypatch.setattr(
        GUARD,
        "run_typecheck",
        _fake_runner(1, found, "Traceback (most recent call last):\n  boom"),
    )
    assert GUARD.main(["--baseline", baseline_path, "--files-checked", "400"]) == 1
    assert "crashed" in capsys.readouterr().out


# --- reporting --------------------------------------------------------------


def test_mixed_regression_and_improvement_reports_a_non_negative_total(tmp_path, capsys):
    found = [
        diagnostic("graphistry/a.py", 1),
        diagnostic("graphistry/a.py", 2),
        diagnostic("graphistry/b.py", 1),
    ]
    assert run(tmp_path, found, {"graphistry/a.py": 1, "graphistry/b.py": 5}) == 1
    out = capsys.readouterr().out
    assert "1 new error(s)" in out
    assert "-1 new error" not in out
    assert "graphistry/a.py:1: synthetic mypy finding at graphistry/a.py:1" in out
    assert "graphistry/a.py:2: synthetic mypy finding at graphistry/a.py:2" in out
    assert "4 grandfathered error(s) also improved" in out


def test_running_and_baseline_mypy_versions_are_surfaced(tmp_path, capsys):
    assert run(tmp_path, [], {}, ["--mypy-version", "1.0.0"]) == 0
    out = capsys.readouterr().out
    assert "running 1.0.0, baseline 2.4.1" in out
    assert "test-py3.12.lock refreshes weekly" in out


# --- scope derived from mypy.ini -------------------------------------------


def test_scope_is_derived_from_mypy_ini_exclusions(tmp_path):
    tree = tmp_path / "tree"
    (tree / "nested" / "tests").mkdir(parents=True)
    (tree / "nested" / "ok").mkdir(parents=True)
    (tree / "__pycache__").mkdir(parents=True)
    (tree / ".hidden").mkdir(parents=True)
    for relative in (
        "a.py",
        "skip_me.py",
        "nested/tests/b.py",
        "nested/ok/c.py",
        "__pycache__/cached.py",
        ".hidden/hidden.py",
    ):
        path = tree / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x = 1\n", encoding="utf-8")

    config = tmp_path / "mypy.ini"
    config.write_text("[mypy]\nexclude = skip_me|nested/tests\n", encoding="utf-8")
    assert GUARD.source_scope(str(config), [str(tree)]) == 2

    # The count must follow the config, not a parallel exclusion list.
    config.write_text("[mypy]\nexclude = skip_me|nested\n", encoding="utf-8")
    assert GUARD.source_scope(str(config), [str(tree)]) == 1


def test_committed_mypy_ini_exclusions_apply_to_real_paths():
    pattern = GUARD.config_exclude(CONFIG_PATH)
    assert "graphistry/tests" in pattern
    assert GUARD.is_excluded(os.path.join(REPO_ROOT, "graphistry", "tests", "test_x.py"), pattern)
    assert GUARD.is_excluded(os.path.join(REPO_ROOT, "graphistry", "versioneer.py"), pattern)
    assert not GUARD.is_excluded(os.path.join(REPO_ROOT, "graphistry", "Engine.py"), pattern)
    assert GUARD.source_scope(CONFIG_PATH, [GUARD.DEFAULT_TARGET]) > 0


# --- baseline schema --------------------------------------------------------


@pytest.mark.parametrize(
    "budget",
    [True, False, -1, -10, "1", 1.5, None],
    ids=["true", "false", "negative", "negative-ten", "string", "float", "null"],
)
def test_invalid_budget_types_are_rejected(tmp_path, budget, capsys):
    assert run_with_entry(tmp_path, version_entry({"graphistry/a.py": budget})) == 1
    assert "non-negative integer" in capsys.readouterr().out


@pytest.mark.parametrize(
    "scope",
    [True, False, -1, 0, "400", 400.0, None],
    ids=["true", "false", "negative", "zero", "string", "float", "null"],
)
def test_invalid_files_checked_types_are_rejected(tmp_path, scope, capsys):
    assert run_with_entry(tmp_path, version_entry({}, scope)) == 1
    assert "positive integer" in capsys.readouterr().out


def test_missing_mypy_version_is_rejected(tmp_path, capsys):
    entry = version_entry({})
    del entry["mypy_version"]
    assert run_with_entry(tmp_path, entry) == 1
    assert "mypy_version" in capsys.readouterr().out


def test_malformed_baseline_json_fails_closed(tmp_path, capsys):
    report_path = tmp_path / "empty.jsonl"
    report_path.write_text("", encoding="utf-8")
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text("{", encoding="utf-8")
    assert GUARD.main(
        ["--from-json", str(report_path), "--baseline", str(baseline_path),
         "--python-version", "3.12", "--files-checked", "400"]
    ) == 1
    assert "cannot read baseline" in capsys.readouterr().out


# --- end-to-end entrypoint --------------------------------------------------


def test_injected_stub_backed_error_fails_the_ci_entrypoint(tmp_path):
    """A stub-only typing error must fail through the entrypoint CI invokes.

    The source code is clean without the stub (the import is `Any` under
    `ignore_missing_imports`); pointing MYPYPATH at a stub turns the call into a
    real argument-type error. The guard must run bin/typecheck.sh and reject it.
    """
    if not os.access(TYPECHECK_SH, os.X_OK):
        pytest.skip("bin/typecheck.sh is not executable in this checkout")

    stubs = tmp_path / "stubs" / "stub_demo"
    stubs.mkdir(parents=True)
    (stubs / "__init__.pyi").write_text(
        "def need_int(value: int) -> int: ...\n", encoding="utf-8"
    )
    source = tmp_path / "src"
    source.mkdir()
    (source / "injected.py").write_text(
        "from stub_demo import need_int\n\nneed_int(\"not an int\")\n", encoding="utf-8"
    )
    config = tmp_path / "mypy.ini"
    config.write_text(
        "[mypy]\nexclude = ^$\nignore_missing_imports = True\n", encoding="utf-8"
    )
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(
        json.dumps(
            {
                "versions": {
                    GUARD.python_key(): {
                        "mypy_version": "e2e",
                        "files_checked": 1,
                        "errors": {},
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    env = dict(os.environ)
    if sys.prefix != getattr(sys, "base_prefix", sys.prefix):
        # Simulate `source pygraphistry/bin/activate` when pytest was launched
        # through the venv interpreter without an activated shell.
        env["VIRTUAL_ENV"] = sys.prefix
    env["MYPYPATH"] = str(tmp_path / "stubs")
    env.pop("MYPY_CONFIG_FILE", None)

    try:
        probe = subprocess.run(
            [TYPECHECK_SH, "--version"],
            cwd=REPO_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        pytest.skip("timed out resolving the project mypy for the end-to-end test")
    if probe.returncode != 0:
        pytest.skip("no usable project mypy for the end-to-end test: %s" % probe.stderr.strip())

    command = [
        sys.executable, GUARD_PATH,
        "--baseline", str(baseline_path),
        "--config-file", str(config),
        "--target", str(source),
    ]
    positive = subprocess.run(
        command,
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        timeout=120,
    )
    output = positive.stdout + positive.stderr
    assert positive.returncode == 1, output
    assert re.search(r"injected\.py:\d+: Argument 1", output), output
    assert "incompatible type" in output
    assert "1 new error(s)" in output

    # Control: without the stub the import is Any and the same tree passes.
    control_env = dict(env)
    control_env.pop("MYPYPATH")
    control = subprocess.run(
        command,
        cwd=REPO_ROOT,
        env=control_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        timeout=120,
    )
    control_output = control.stdout + control.stderr
    assert control.returncode == 0, control_output


# --- shell runner resolution ------------------------------------------------


def test_runner_env_supplies_the_guard_venv_without_overriding_activation(monkeypatch):
    if sys.prefix == getattr(sys, "base_prefix", sys.prefix):
        pytest.skip("pytest is not running inside a virtualenv")
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    assert GUARD.runner_env()["VIRTUAL_ENV"] == sys.prefix
    monkeypatch.setenv("VIRTUAL_ENV", "/explicitly/activated")
    assert GUARD.runner_env()["VIRTUAL_ENV"] == "/explicitly/activated"


def _write_executable(path: Any, body: str) -> None:
    path.write_text(body, encoding="utf-8")
    os.chmod(str(path), 0o755)


@pytest.mark.skipif(sys.platform == "win32", reason="the runner scripts are bash")
def test_uvx_is_not_used_inside_an_active_venv_without_mypy(tmp_path):
    if not os.access(TYPECHECK_SH, os.X_OK):
        pytest.skip("bin/typecheck.sh is not executable in this checkout")

    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    _write_executable(venv / "bin" / "python", "#!/bin/bash\nexit 1\n")

    fakebin = tmp_path / "fakebin"
    fakebin.mkdir()
    marker = tmp_path / "uvx-ran"
    _write_executable(
        fakebin / "uvx",
        "#!/bin/bash\n: > %r\nexit 0\n" % str(marker),
    )

    env = dict(os.environ)
    env["VIRTUAL_ENV"] = str(venv)
    env["PATH"] = str(fakebin) + os.pathsep + "/usr/bin" + os.pathsep + "/bin"
    env.pop("MYPY_CMD", None)
    proc = subprocess.run(
        [TYPECHECK_SH, "--version"],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        timeout=60,
    )
    assert proc.returncode != 0
    assert not marker.exists(), "uvx must not run inside an active venv"
    assert "has no mypy" in proc.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="the runner scripts are bash")
def test_uvx_is_the_bare_shell_fallback(tmp_path):
    if not os.access(TYPECHECK_SH, os.X_OK):
        pytest.skip("bin/typecheck.sh is not executable in this checkout")

    # A PATH with only this directory: no host python with mypy, no host mypy.
    fakebin = tmp_path / "fakebin"
    fakebin.mkdir()
    _write_executable(fakebin / "python", "#!/bin/bash\nexit 1\n")
    _write_executable(
        fakebin / "dirname",
        '#!/bin/bash\nexec /usr/bin/dirname "$@"\n',
    )
    marker = tmp_path / "uvx-ran"
    _write_executable(
        fakebin / "uvx",
        "#!/bin/bash\n: > %r\necho 'mypy 2.4.1 (compiled: yes)'\n" % str(marker),
    )

    env = dict(os.environ)
    env["PATH"] = str(fakebin)
    env.pop("VIRTUAL_ENV", None)
    env.pop("MYPY_CMD", None)
    proc = subprocess.run(
        [TYPECHECK_SH, "--version"],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert marker.exists(), "the bare-shell fallback should invoke uvx"
    assert "mypy 2.4.1" in proc.stdout
    assert "falling back" in proc.stderr
