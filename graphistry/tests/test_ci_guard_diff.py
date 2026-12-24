"""Behavioral tests for the source ratchet diff helpers."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def load_guard(name):
    path = ROOT / "bin" / "ci" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module

TYPE = load_guard("ci_type_hygiene_guard")
COMMENT = load_guard("ci_comment_density_guard")


def init_repo(tmp_path, source, baseline_counts, guard):
    root = tmp_path / "repo"
    package = root / "graphistry"
    package.mkdir(parents=True)
    source_path = package / "sample.py"
    source_path.write_text(source, encoding="utf-8")
    baseline_path = root / "baseline.json"
    checks = dict((check, {}) for check in guard.CHECKS)
    for check, count in baseline_counts.items():
        checks[check] = count
    baseline_path.write_text(json.dumps({"checks": checks}), encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "config", "user.email", "tests@example.invalid"], check=True)
    subprocess.run(["git", "-C", str(root), "config", "user.name", "Guard Tests"], check=True)
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    subprocess.run(["git", "-C", str(root), "commit", "-qm", "base"], check=True)
    base = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    return root, source_path, baseline_path, base


def run_guard(monkeypatch, guard, root, package, baseline, *args):
    monkeypatch.setattr(guard, "REPO_ROOT", str(root))
    monkeypatch.setattr(guard, "SCAN_ROOT", str(package))
    return guard.main(["--baseline", str(baseline), *args])


def commit_changes(root):
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    subprocess.run(["git", "-C", str(root), "commit", "-qm", "change"], check=True)


def test_type_diff_rejects_new_finding_even_when_head_baseline_allows_it(tmp_path, monkeypatch):
    root, source, baseline, base = init_repo(tmp_path, "def f(value: str) -> bool:\n    return True\n", {}, TYPE)
    source.write_text("def f(value: str) -> bool:\n    return hasattr(value, x)\n", encoding="utf-8")
    TYPE.write_baseline(str(baseline), {check: {"graphistry/sample.py": 1} if check == "dynamic-attr" else {} for check in TYPE.CHECKS})
    commit_changes(root)
    assert run_guard(monkeypatch, TYPE, root, root / "graphistry", baseline, "--diff", base) == 1


def test_type_diff_ignores_unchanged_finding_when_only_later_line_changes(tmp_path, monkeypatch):
    source_text = "def f(value: str) -> bool:\n    return hasattr(value, x)\n"
    root, source, baseline, base = init_repo(tmp_path, source_text, {"dynamic-attr": {"graphistry/sample.py": 1}}, TYPE)
    source.write_text(source_text + "\nVALUE = 1\n", encoding="utf-8")
    commit_changes(root)
    assert run_guard(monkeypatch, TYPE, root, root / "graphistry", baseline, "--diff", base) == 0


def test_comment_diff_rejects_new_multiline_block(tmp_path, monkeypatch):
    root, source, baseline, base = init_repo(tmp_path, "VALUE = 1\n", {}, COMMENT)
    source.write_text("VALUE = 1\n# new explanation\n# second explanation\n", encoding="utf-8")
    COMMENT.write_baseline(str(baseline), {check: {"graphistry/sample.py": 1} if check == "comment-block" else {} for check in COMMENT.CHECKS})
    commit_changes(root)
    assert run_guard(monkeypatch, COMMENT, root, root / "graphistry", baseline, "--diff", base) == 1


def test_strict_touched_requires_recording_a_reduction(tmp_path, monkeypatch, capsys):
    source_text = "def f(value: str) -> bool:\n    return hasattr(value, x)\n"
    root, source, baseline, base = init_repo(tmp_path, source_text, {"dynamic-attr": {"graphistry/sample.py": 1}}, TYPE)
    source.write_text("def f(value: str) -> bool:\n    return True\n", encoding="utf-8")
    commit_changes(root)
    assert run_guard(monkeypatch, TYPE, root, root / "graphistry", baseline, "--strict-touched", base) == 1
    assert "./bin/ci/ci_type_hygiene_guard.py --update-baseline" in capsys.readouterr().out
    TYPE.write_baseline(str(baseline), {check: {} for check in TYPE.CHECKS})
    assert run_guard(monkeypatch, TYPE, root, root / "graphistry", baseline, "--strict-touched", base) == 0


def test_diff_gracefully_skips_when_base_is_unavailable(tmp_path, monkeypatch):
    root, source, baseline, _ = init_repo(tmp_path, "def f(value: str) -> bool:\n    return True\n", {}, TYPE)
    assert run_guard(monkeypatch, TYPE, root, root / "graphistry", baseline, "--diff", "missing-base") == 0


def test_diff_helper_handles_rename_and_deletion(tmp_path):
    helper_path = ROOT / "bin" / "ci" / "guard_diff.py"
    spec = importlib.util.spec_from_file_location("guard_diff_tests", str(helper_path))
    assert spec is not None and spec.loader is not None
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    root = tmp_path / "repo"
    root.mkdir()
    old = root / "graphistry" / "old.py"
    old.parent.mkdir()
    old.write_text("X = 1\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "config", "user.email", "tests@example.invalid"], check=True)
    subprocess.run(["git", "-C", str(root), "config", "user.name", "Guard Tests"], check=True)
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    subprocess.run(["git", "-C", str(root), "commit", "-qm", "base"], check=True)
    base = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    new = root / "graphistry" / "new.py"
    old.rename(new)
    new.write_text("X = 1\nY = 2\n", encoding="utf-8")
    commit_changes(root)
    assert helper.touched_paths(str(root), base) == {"graphistry/old.py", "graphistry/new.py"}
    assert helper.changed_lines(str(root), base)["graphistry/new.py"] == {2}
    new.unlink()
    commit_changes(root)
    assert helper.touched_paths(str(root), base) == {"graphistry/old.py"}
    assert helper.changed_lines(str(root), base) == {}


def test_strict_touched_requires_removing_deleted_file_entry(tmp_path, monkeypatch):
    source_text = "def f(value: str) -> bool:\n    return hasattr(value, 'x')\n"
    root, source, baseline, base = init_repo(
        tmp_path, source_text, {"dynamic-attr": {"graphistry/sample.py": 1}}, TYPE
    )
    source.unlink()
    commit_changes(root)
    assert run_guard(
        monkeypatch, TYPE, root, root / "graphistry", baseline,
        "--strict-touched", base,
    ) == 1
    TYPE.write_baseline(str(baseline), {check: {} for check in TYPE.CHECKS})
    assert run_guard(
        monkeypatch, TYPE, root, root / "graphistry", baseline,
        "--strict-touched", base,
    ) == 0


def test_strict_touched_tracks_comment_density_improvement(tmp_path, monkeypatch):
    source_text = "VALUE = 1\n# first note\n# second note\n"
    root, source, baseline, base = init_repo(
        tmp_path, source_text, {"comment-block": {"graphistry/sample.py": 1}}, COMMENT
    )
    source.write_text("VALUE = 1\n", encoding="utf-8")
    commit_changes(root)
    assert run_guard(
        monkeypatch, COMMENT, root, root / "graphistry", baseline,
        "--strict-touched", base,
    ) == 1
    COMMENT.write_baseline(str(baseline), {check: {} for check in COMMENT.CHECKS})
    assert run_guard(
        monkeypatch, COMMENT, root, root / "graphistry", baseline,
        "--strict-touched", base,
    ) == 0


def test_guards_use_merge_base_when_develop_advances_unrelated_file(tmp_path, monkeypatch):
    source_with_finding = "def f(value: str) -> bool:\n    return hasattr(value, 'x')\n"
    root, source, baseline, base = init_repo(
        tmp_path,
        source_with_finding,
        {"dynamic-attr": {"graphistry/sample.py": 1}},
        TYPE,
    )
    subprocess.run(["git", "-C", str(root), "checkout", "-qb", "feature"], check=True)
    feature_file = root / "graphistry" / "feature.py"
    feature_file.write_text("VALUE = 1\n", encoding="utf-8")
    commit_changes(root)

    subprocess.run(["git", "-C", str(root), "checkout", "-qb", "develop", base], check=True)
    source.write_text("def f(value: str) -> bool:\n    return True\n", encoding="utf-8")
    TYPE.write_baseline(str(baseline), {check: {} for check in TYPE.CHECKS})
    commit_changes(root)
    advanced_base = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    subprocess.run(["git", "-C", str(root), "checkout", "-q", "feature"], check=True)

    assert run_guard(
        monkeypatch,
        TYPE,
        root,
        root / "graphistry",
        baseline,
        "--diff",
        advanced_base,
        "--strict-touched",
        advanced_base,
    ) == 0
