import importlib.util
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]


def _load(name):
    path = ROOT / "bin" / "ci" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(module)
    return module


REPORT = _load("mypy_report")
POLICY = _load("mypy_policy")
GUARD = _load("ci_mypy_guard")
PY_KEY = f"{sys.version_info.major}.{sys.version_info.minor}"

ERROR = "graphistry/a.py:13: error: incompatible type"
END = "Found 1 error in 1 file (checked 404 source files)"
CLEAN = "Success: no issues found in 404 source files"


def _skip_without_supported_stubs():
    from importlib.metadata import distribution

    missing = []
    for name in GUARD.REQUIRED_STUBS:
        try:
            distribution(name)
        except Exception:
            missing.append(name)
    if missing:
        pytest.skip("supported stub distributions absent: " + ", ".join(missing))


def _write_executable(path, text):
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def test_report_rejects_incomplete_or_inconsistent_output():
    with pytest.raises(ValueError):
        REPORT.diagnostics("", 1)
    with pytest.raises(ValueError):
        REPORT.diagnostics(ERROR, 1)
    with pytest.raises(ValueError):
        REPORT.diagnostics(ERROR + "\n" + END, 2)
    with pytest.raises(ValueError):
        REPORT.diagnostics(ERROR + "\n" + END.replace("1 error", "2 errors"), 1)
    with pytest.raises(ValueError):
        REPORT.diagnostics("garbage\n" + END, 1)


def test_report_accepts_clean_and_external_notes():
    note = "/venv/site-packages/pandas-stubs/frame.pyi:17: note: defined here"
    assert REPORT.diagnostics(CLEAN, 0) == (404, {})
    assert REPORT.diagnostics(ERROR + "\n" + note + "\n" + END, 1)[1] == {"graphistry/a.py": [ERROR]}


def test_policy_rejects_scope_reduction_and_moved_findings():
    checked, findings = REPORT.diagnostics(ERROR + "\n" + END, 1)
    assert POLICY.compare(checked, findings, checked, {"graphistry/a.py": 1}) == []
    assert POLICY.compare(checked, findings, checked, {"graphistry/b.py": 1}) == [ERROR]
    with pytest.raises(ValueError):
        POLICY.compare(checked - 1, findings, checked, {})
    with pytest.raises(ValueError):
        POLICY.compare(checked, findings, checked, {"graphistry/a.py": -1})


def test_baseline_requires_exact_keys_and_project_paths():
    entry = {"mypy_version": "1.0", "files_checked": 1, "errors": {}}
    assert GUARD.validate_baseline({"versions": {PY_KEY: entry}}, PY_KEY) == {}
    for payload in [None, {}, {"versions": {PY_KEY: dict(entry, extra=1)}}]:
        with pytest.raises(RuntimeError):
            GUARD.validate_baseline(payload, PY_KEY)
    bad = dict(entry, errors={"other.py": 1})
    with pytest.raises(RuntimeError):
        GUARD.validate_baseline({"versions": {PY_KEY: bad}}, PY_KEY)


@pytest.mark.parametrize(
    "section,text",
    [
        ("mypy", "ignore_errors = True"),
        ("mypy", "disable_error_code = operator"),
        ("mypy", "follow_imports = silent"),
        ("mypy-graphistry.*", "ignore_errors = True"),
        ("mypy-other.*, graphistry.*", "ignore_errors = True"),
        ("mypy-*.compute.*", "ignore_errors = True"),
    ],
)
def test_project_diagnostic_suppression_fails_closed(tmp_path, section, text):
    config = tmp_path / "mypy.ini"
    if section == "mypy":
        config.write_text(f"[{section}]\n{text}\n", encoding="utf-8")
    else:
        config.write_text(f"[mypy]\n[{section}]\n{text}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="suppresses project diagnostics"):
        GUARD.validate_config(config)


def test_third_party_ignore_errors_is_allowed(tmp_path):
    config = tmp_path / "mypy.ini"
    config.write_text("[mypy]\n[mypy-pyarrow-stubs.*]\nignore_errors = True\n", encoding="utf-8")
    GUARD.validate_config(config)


def test_entrypoint_selects_project_python_for_raw_and_guard(tmp_path):
    python = tmp_path / "python"
    _write_executable(python, '#!/bin/bash\nprintf "%s\\n" "$*"\n')
    uvx = tmp_path / "uvx"
    _write_executable(uvx, "#!/bin/bash\necho uvx\nexit 42\n")
    env = dict(os.environ, PYTHON_BIN=str(python), PATH=str(tmp_path) + ":" + os.environ["PATH"])
    raw = subprocess.check_output([ROOT / "bin/typecheck.sh", "--version"], env=env, text=True)
    guard = subprocess.check_output([ROOT / "bin/typecheck.sh"], env=env, text=True)
    assert "-m mypy --version" in raw
    assert guard.strip() == str(ROOT / "bin/ci/ci_mypy_guard.py")
    assert "uvx" not in raw + guard


def test_missing_project_python_fails_closed(tmp_path):
    env = dict(os.environ, PYTHON_BIN="", VIRTUAL_ENV=str(tmp_path / "missing"))
    env["PATH"] = str(tmp_path)
    for name in ("python", "python3"):
        (tmp_path / name).unlink(missing_ok=True)
    proc = subprocess.run([ROOT / "bin/typecheck.sh"], env=env, text=True, capture_output=True)
    assert proc.returncode == 1
    assert "Project Python is not executable" in proc.stderr


def test_guard_detects_stub_backed_error(tmp_path):
    _skip_without_supported_stubs()
    mypy = subprocess.check_output([sys.executable, "-m", "mypy", "--version"], text=True).strip()
    (tmp_path / "graphistry").mkdir()
    (tmp_path / "graphistry" / "probe.py").write_text('import helper\n\nhelper.describe("bad")\n')
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    (stubs / "helper.pyi").write_text("def describe(value: int) -> None: ...\n")
    (tmp_path / "mypy.ini").write_bytes((ROOT / "mypy.ini").read_bytes())
    bin_dir = tmp_path / "bin" / "ci"
    bin_dir.mkdir(parents=True)
    for name in ("mypy_report.py", "mypy_policy.py", "ci_mypy_guard.py"):
        (bin_dir / name).write_bytes((ROOT / "bin" / "ci" / name).read_bytes())
    entry = {"mypy_version": mypy, "files_checked": 1, "errors": {}}
    (bin_dir / "ci_mypy_baseline.json").write_text(json.dumps({"versions": {PY_KEY: entry}}))
    env = dict(os.environ, MYPYPATH=str(stubs), PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run(
        [sys.executable, bin_dir / "ci_mypy_guard.py"], cwd=tmp_path, env=env, text=True, capture_output=True
    )
    assert proc.returncode == 1
    assert "Argument 1 to" in proc.stderr


def test_guard_fails_closed_for_missing_stub(tmp_path):
    _skip_without_supported_stubs()
    mypy = subprocess.check_output([sys.executable, "-m", "mypy", "--version"], text=True).strip()
    (tmp_path / "graphistry").mkdir()
    (tmp_path / "graphistry" / "probe.py").write_text("import helper\n\nhelper.describe(1)\n")
    (tmp_path / "mypy.ini").write_bytes((ROOT / "mypy.ini").read_bytes())
    bin_dir = tmp_path / "bin" / "ci"
    bin_dir.mkdir(parents=True)
    for name in ("mypy_report.py", "mypy_policy.py", "ci_mypy_guard.py"):
        (bin_dir / name).write_bytes((ROOT / "bin" / "ci" / name).read_bytes())
    entry = {"mypy_version": mypy, "files_checked": 1, "errors": {}}
    (bin_dir / "ci_mypy_baseline.json").write_text(json.dumps({"versions": {PY_KEY: entry}}))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run(
        [sys.executable, bin_dir / "ci_mypy_guard.py"], cwd=tmp_path, env=env, text=True, capture_output=True
    )
    assert proc.returncode == 2
    assert "required mypy stubs are missing; install the project lock sets" in proc.stderr


def test_missing_supported_stub_distribution_fails_closed(monkeypatch):
    def distribution(name):
        if name == "types-requests":
            raise Exception("not found")

    monkeypatch.setattr(GUARD, "distribution", distribution)
    assert GUARD.report() == 2


def test_space_safe_project_python_remains_one_argument(tmp_path):
    python = tmp_path / "project python"
    python.write_text('#!/bin/bash\nprintf "%s\\n" "$*"\n')
    python.chmod(0o755)
    output = subprocess.check_output(
        [ROOT / "bin/typecheck.sh", "--version"],
        env=dict(os.environ, PYTHON_BIN=str(python)),
        text=True,
    )
    assert "-m mypy --version" in output
