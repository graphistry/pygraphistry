"""Unit tests for Antigravity PreToolUse hook and offline queue guard scripts."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
HOOK_PATH = REPO_ROOT / ".agents" / "hooks" / "pre_tool_use_agy.py"
HOOKS_JSON_PATH = REPO_ROOT / ".agents" / "hooks.json"
CI_GUARD_PATH = (
    REPO_ROOT / ".agents" / "skills" / "external-pr-queue" / "scripts" / "check_ci_approval_guard.py"
)
RELEASE_BOUNDARY_PATH = (
    REPO_ROOT / ".agents" / "skills" / "external-pr-queue" / "scripts" / "check_release_boundary.py"
)


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


HOOK = _load_module("pre_tool_use_agy", HOOK_PATH)
CI_GUARD = _load_module("check_ci_approval_guard", CI_GUARD_PATH)
REL_BOUNDARY = _load_module("check_release_boundary", RELEASE_BOUNDARY_PATH)


def _hook_payload(cmd: str, *, bypass: bool = True, tool: str = "run_command") -> dict[str, Any]:
    return {
        "toolCall": {
            "id": "tool_1",
            "name": tool,
            "args": {
                "CommandLine": cmd,
                "BypassSandbox": bypass,
            },
        }
    }


def test_hooks_json_references_existing_script() -> None:
    cfg = json.loads(HOOKS_JSON_PATH.read_text(encoding="utf-8"))
    entries = cfg["agy-unsandboxed-command-guard"]["PreToolUse"]
    assert entries[0]["matcher"] == "run_command"
    cmd = entries[0]["hooks"][0]["command"]
    assert "pre_tool_use_agy.py" in cmd
    assert HOOK_PATH.is_file()


@pytest.mark.parametrize(
    "cmd",
    [
        "gh api repos/graphistry/pygraphistry/pulls/3363 --jq '[.number,.head.sha]|@tsv'",
        "gh api -X POST repos/graphistry/pygraphistry/actions/runs/52675130007/approve",
        "gh api graphql -f query='query($c:String){viewer{login}}'",
        "git fetch origin develop",
    ],
)
def test_pre_tool_use_allows_direct_literal_gh_and_git(cmd: str) -> None:
    res = HOOK.evaluate_pre_tool_use(_hook_payload(cmd, bypass=True))
    assert res == {"decision": "allow"}


def test_pre_tool_use_allows_arbitrary_sandboxed_commands() -> None:
    cmd = "bash plans/foo/bar.sh && echo $HOME | grep x"
    res = HOOK.evaluate_pre_tool_use(_hook_payload(cmd, bypass=False))
    assert res == {"decision": "allow"}


@pytest.mark.parametrize(
    "cmd,expected_hint",
    [
        ("tmux send-keys -t pygraphistryplanner:0.0 'hi' Enter", "file waiter"),
        ("bash /home/user/repo/plans/pr-queue/w296/approve-ci.sh 3363", "check_ci_approval_guard.py"),
        ("sh -c 'gh pr checks 3363'", "BypassSandbox: true"),
        ("node plans/pr-queue/w296/status.cjs", "gitignored script"),
        ("gh pr checks 3363 && gh pr checks 3346", "shell operator '&&'"),
        ("gh api repos/graphistry/pygraphistry/pulls/$PR", "$VAR expansion"),
        ("gh pr checks $(cat pr.txt)", "$(...) command substitution"),
        ("gh pr checks 3363 | head -n 5", "shell operator '|'"),
        ("git -c core.sshCommand=ssh fetch origin develop", "before the git subcommand"),
        ("git -C /tmp/l4p-w199-JVZWfd/base push https://github.com/pcbeingused33/pygraphistry.git abc:refs/heads/fix", "gh api"),
        ("git -C /tmp/l4p-w199-JVZWfd/w296/sys-agy-hooks push origin HEAD", "gh api"),
        ("git push https://github.com/pcbeingused33/pygraphistry.git abc:refs/heads/fix", "pure `gh api`"),
        ("git --git-dir=/tmp/foo/.git push origin main", "before the git subcommand"),
    ],
)
def test_pre_tool_use_denies_prompt_prone_unsandboxed_shapes(cmd: str, expected_hint: str) -> None:
    res = HOOK.evaluate_pre_tool_use(_hook_payload(cmd, bypass=True))
    assert res["decision"] == "deny"
    assert expected_hint in res["reason"]


def test_pre_tool_use_normalizes_screen_untrusted_path() -> None:
    abs_cmd = (
        "python3 /home/user/repo/.agents/skills/screen-untrusted/scripts/screen_untrusted.py "
        "pr 3363 --out /tmp/s3363"
    )
    res = HOOK.evaluate_pre_tool_use(_hook_payload(abs_cmd, bypass=True))
    assert res["decision"] == "allow"
    assert res["overwrite"]["CommandLine"] == (
        "python3 .agents/skills/screen-untrusted/scripts/screen_untrusted.py pr 3363 --out /tmp/s3363"
    )
    assert res["permissionOverrides"] == [
        "command(python3 .agents/skills/screen-untrusted/scripts/screen_untrusted.py)"
    ]


def test_pre_tool_use_keeps_canonical_screen_untrusted_without_overwrite() -> None:
    canon = "python3 .agents/skills/screen-untrusted/scripts/screen_untrusted.py pr 3363 --out /tmp/s3363"
    res = HOOK.evaluate_pre_tool_use(_hook_payload(canon, bypass=True))
    assert res["decision"] == "allow"
    assert "overwrite" not in res
    assert res["permissionOverrides"] == [
        "command(python3 .agents/skills/screen-untrusted/scripts/screen_untrusted.py)"
    ]


def _setup_guard_fixture(tmp_path: Path, *, base_sha: str | None = None) -> tuple[Path, str, str]:
    sha = "a" * 40
    dev = "b" * 40
    bsha = base_sha if base_sha is not None else dev
    wake = tmp_path / "w296"
    sdir = wake / "s3363"
    sdir.mkdir(parents=True)
    manifest = sdir / "manifest.json"
    manifest.write_text(json.dumps({"head": sha}), encoding="utf-8")
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    rel_manifest = os.path.relpath(manifest, tmp_path)
    (sdir / "verdict.md").write_text(
        f"2026-12-30T04:00:00Z PASS #3363 {sha}\n{digest}  {rel_manifest}\n",
        encoding="utf-8",
    )
    (wake / "dev").write_text(dev + "\n", encoding="utf-8")
    (wake / "3363.tip").write_text(
        f"3363\t{sha}\tdevelop\t{bsha}\t2026-12-30T03:57:58Z\topen\ttrue\n",
        encoding="utf-8",
    )
    (wake / "52675130007.before").write_text(
        json.dumps([sha, "pull_request", "action_required", "completed"]),
        encoding="utf-8",
    )
    (wake / "52675130007.guard").write_text(
        f"{sha}\tdevelop\t2026-12-30T03:57:58Z\topen\t{bsha}\n",
        encoding="utf-8",
    )
    return wake, sha, dev


def test_ci_approval_guard_passes_and_returns_direct_gh_command(tmp_path: Path) -> None:
    wake, _, _ = _setup_guard_fixture(tmp_path)
    ok, msg = CI_GUARD.verify_approval_guard(
        wake_dir=wake, pr_number=3363, run_id=52675130007, root_dir=tmp_path
    )
    assert ok is True
    assert msg == "gh api -X POST repos/graphistry/pygraphistry/actions/runs/52675130007/approve"


def test_ci_approval_guard_rejects_tampered_manifest_and_updated_tip(tmp_path: Path) -> None:
    wake, sha, _ = _setup_guard_fixture(tmp_path)
    (wake / "s3363" / "manifest.json").write_text(json.dumps({"head": sha, "extra": 1}), encoding="utf-8")
    ok, msg = CI_GUARD.verify_approval_guard(
        wake_dir=wake, pr_number=3363, run_id=52675130007, root_dir=tmp_path
    )
    assert ok is False
    assert "checksum mismatch" in msg

    wake2, _, _ = _setup_guard_fixture(tmp_path / "case2")
    (wake2 / "52675130007.guard").write_text(
        f"{sha}\tdevelop\t2026-12-30T04:01:00Z\topen\t{'b' * 40}\n", encoding="utf-8"
    )
    ok2, msg2 = CI_GUARD.verify_approval_guard(
        wake_dir=wake2, pr_number=3363, run_id=52675130007, root_dir=tmp_path / "case2"
    )
    assert ok2 is False
    assert "PR state changed" in msg2


def test_ci_approval_guard_enforces_verified_ancestor(tmp_path: Path) -> None:
    old_base = "c" * 40
    wake, sha, dev = _setup_guard_fixture(tmp_path, base_sha=old_base)
    ok, msg = CI_GUARD.verify_approval_guard(
        wake_dir=wake, pr_number=3363, run_id=52675130007, root_dir=tmp_path
    )
    assert ok is False
    assert "verified-ancestors" in msg

    (wake / "verified-ancestors").write_text(f"3363 {sha} {old_base} {dev}\n", encoding="utf-8")
    ok2, _ = CI_GUARD.verify_approval_guard(
        wake_dir=wake, pr_number=3363, run_id=52675130007, root_dir=tmp_path
    )
    assert ok2 is True


def test_release_boundary_classifies_development_same_and_history() -> None:
    base = (
        "# Changelog\n\n"
        "## [Development]\n"
        "<!-- Do Not Erase This Section - Used for tracking unreleased changes -->\n\n"
        "### Fixed\n\n- existing fix\n\n"
        "## [0.63.2] - 2026-12-29\n\n"
        "### Fixed\n\n- shipped fix\n"
    )
    good = base.replace("- existing fix", "- new fix\n- existing fix")
    bad_history = base.replace("- shipped fix", "- misplaced fix\n- shipped fix")
    bad_release_cut = base.replace("- existing fix", "## [0.63.3]\n- cut too early\n- existing fix")
    bad_section = base.replace("- existing fix", "## Unreleased Notes\n- wrong heading\n- existing fix")

    assert REL_BOUNDARY.check_release_boundary(base, base) == "same"
    assert REL_BOUNDARY.check_release_boundary(base, good) == "development"
    assert REL_BOUNDARY.check_release_boundary(base, bad_history) == "HISTORY"
    assert REL_BOUNDARY.check_release_boundary(base, bad_release_cut) == "HISTORY"
    assert REL_BOUNDARY.check_release_boundary(base, bad_section) == "SECTION"
