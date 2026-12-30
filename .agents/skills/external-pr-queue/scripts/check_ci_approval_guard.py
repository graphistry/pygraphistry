#!/usr/bin/env python3
"""Offline sandboxable guard verifier before approving a fork PR's CI runs.

Performs zero network calls so it runs cleanly inside a strict terminal sandbox
(BypassSandbox: false) and identically under Codex, Claude Code, and Antigravity.
Validates the screen-untrusted verdict, manifest/diff SHA-256 checksums,
action_required run snapshot, PR tip guard, and target branch ancestry, then
prints the exact direct literal `gh api` approval command to execute.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import List, Optional, Tuple

SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_LINE_RE = re.compile(r"^([0-9a-f]{64})  (.+)$")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_approval_guard(
    *,
    wake_dir: Path,
    pr_number: int,
    run_id: int,
    screen_dir: Optional[Path] = None,
    repo: str = "graphistry/pygraphistry",
    expected_base: str = "develop",
    root_dir: Optional[Path] = None,
) -> Tuple[bool, str]:
    """Validate all local pre-approval invariants; return (ok, message_or_command)."""
    sdir = screen_dir if screen_dir is not None else wake_dir / f"s{pr_number}"
    manifest_path = sdir / "manifest.json"
    verdict_path = sdir / "verdict.md"
    before_path = wake_dir / f"{run_id}.before"
    guard_path = wake_dir / f"{run_id}.guard"
    tip_path = wake_dir / f"{pr_number}.tip"
    dev_path = wake_dir / "dev"
    pre_utc_path = wake_dir / f"{run_id}.preUTC"

    for required in (manifest_path, verdict_path, before_path, guard_path, tip_path, dev_path):
        if not required.is_file():
            return False, f"missing required guard artifact: {required}"
    if pre_utc_path.exists():
        return False, f"refusing duplicate approval: {pre_utc_path} already exists"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sha = str(manifest.get("head", ""))
    if not SHA40_RE.match(sha):
        return False, f"invalid manifest head SHA: {sha!r}"

    verdict_text = verdict_path.read_text(encoding="utf-8")
    if f"PASS #{pr_number} {sha}" not in verdict_text:
        return False, f"verdict missing exact pass line 'PASS #{pr_number} {sha}'"

    checked_hashes = 0
    base_root = root_dir if root_dir is not None else Path.cwd()
    for line in verdict_text.splitlines():
        m = SHA256_LINE_RE.match(line.strip())
        if not m:
            continue
        expected_digest, rel_path = m.group(1), m.group(2)
        if not (rel_path.endswith("manifest.json") or rel_path.endswith(".diff")):
            continue
        target = Path(rel_path) if Path(rel_path).is_absolute() else base_root / rel_path
        if not target.is_file():
            return False, f"verdict checksum target missing: {rel_path}"
        actual_digest = _sha256_file(target)
        if actual_digest != expected_digest:
            return False, f"checksum mismatch for {rel_path}: {actual_digest} != {expected_digest}"
        checked_hashes += 1
    if checked_hashes == 0:
        return False, "verdict missing manifest.json SHA-256 line"

    before = json.loads(before_path.read_text(encoding="utf-8"))
    if before != [sha, "pull_request", "action_required", "completed"]:
        return False, f"unexpected run before-state: {before!r}"

    tip_parts = tip_path.read_text(encoding="utf-8").strip().split("\t")
    if len(tip_parts) < 6:
        return False, f"malformed tip record in {tip_path}"
    tn, tsha, tbase, tbsha, tupd, tstate = tip_parts[:6]
    if (tn, tsha, tbase, tstate) != (str(pr_number), sha, expected_base, "open"):
        return False, f"tip mismatch: got {(tn, tsha, tbase, tstate)!r}"

    guard_parts = guard_path.read_text(encoding="utf-8").strip().split("\t")
    if len(guard_parts) != 5:
        return False, f"malformed guard record in {guard_path}"
    gsha, gbase, gupd, gstate, gbsha = guard_parts
    if (gsha, gbase, gupd, gstate, gbsha) != (sha, expected_base, tupd, "open", tbsha):
        return False, (
            f"PR state changed since screen/tip: guard={(gsha, gbase, gupd, gstate, gbsha)!r} "
            f"vs tip={(sha, expected_base, tupd, 'open', tbsha)!r}"
        )

    dev_sha = dev_path.read_text(encoding="utf-8").strip()
    if not SHA40_RE.match(dev_sha):
        return False, f"invalid dev SHA in {dev_path}: {dev_sha!r}"
    if gbsha != dev_sha:
        ancestors_path = wake_dir / "verified-ancestors"
        expected_entry = f"{pr_number} {sha} {gbsha} {dev_sha}"
        if not ancestors_path.is_file():
            return False, f"base {gbsha} != {dev_sha} and missing {ancestors_path}"
        lines = [ln.strip() for ln in ancestors_path.read_text(encoding="utf-8").splitlines()]
        if expected_entry not in lines:
            return False, f"unverified base ancestor: missing '{expected_entry}' in {ancestors_path}"

    return True, f"gh api -X POST repos/{repo}/actions/runs/{run_id}/approve"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Verify offline CI-approval guard invariants.")
    parser.add_argument("--wake-dir", type=Path, required=True)
    parser.add_argument("--pr", type=int, required=True)
    parser.add_argument("--run-id", type=int, required=True)
    parser.add_argument("--screen-dir", type=Path, default=None)
    parser.add_argument("--repo", default="graphistry/pygraphistry")
    parser.add_argument("--base", default="develop")
    parser.add_argument("--root-dir", type=Path, default=None)
    ns = parser.parse_args(argv)

    ok, msg = verify_approval_guard(
        wake_dir=ns.wake_dir,
        pr_number=ns.pr,
        run_id=ns.run_id,
        screen_dir=ns.screen_dir,
        repo=ns.repo,
        expected_base=ns.base,
        root_dir=ns.root_dir,
    )
    if not ok:
        sys.stderr.write(f"GUARD_FAIL: {msg}\n")
        return 1
    sys.stdout.write(f"GUARD_OK: {msg}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
