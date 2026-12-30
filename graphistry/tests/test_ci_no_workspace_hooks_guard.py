"""Tests for the workspace-level agent hook ban guard."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
GUARD_PATH = REPO_ROOT / "bin" / "ci" / "ci_no_workspace_hooks_guard.py"
spec = importlib.util.spec_from_file_location("ci_no_workspace_hooks_guard", GUARD_PATH)
assert spec is not None and spec.loader is not None
guard = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = guard
spec.loader.exec_module(guard)


def test_clean_repo_passes_workspace_hook_guard(tmp_path: Path) -> None:
    (tmp_path / ".agents" / "skills" / "screen-untrusted" / "scripts").mkdir(parents=True)
    (tmp_path / ".agents" / "skills" / "screen-untrusted" / "scripts" / "screen_untrusted.py").write_text(
        "# ok\n", encoding="utf-8"
    )
    assert guard.scan_repo(tmp_path) == []
    assert guard.main([str(tmp_path)]) == 0


def test_forbidden_workspace_hooks_are_rejected(tmp_path: Path) -> None:
    forbidden = [
        ".agents/hooks.json",
        ".agents/hooks/pre_tool_use.py",
        ".agent/hooks/startup.sh",
        ".claude/hooks/post_tool.sh",
        ".claude/settings.json",
        ".claude/settings.local.json",
        ".cursor/hooks.json",
        "subdir/.agents/hooks.json",
        "subdir/.claude/hooks/evil.py",
    ]
    for rel in forbidden:
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("{}\n", encoding="utf-8")

    found = guard.scan_repo(tmp_path)
    assert found == sorted(forbidden)
    assert guard.main([str(tmp_path)]) == 1


def test_repo_root_currently_has_no_forbidden_hooks() -> None:
    assert guard.scan_repo(REPO_ROOT) == []
