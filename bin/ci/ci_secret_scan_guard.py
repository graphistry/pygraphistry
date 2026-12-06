#!/usr/bin/env python3
"""Fast diff-only secret-scan guard for local lint and PR CI.

Scans added lines in the current git diff for high-signal secret patterns
(private keys, provider tokens, JWTs, bearer headers, credentialed DB URIs,
and non-placeholder literals in ``graphistry.register(...)``).

Stdlib-only, Python 3.8+, runs in tens of milliseconds. Never prints matched
secret values in diagnostics. Lines with ``# pragma: allowlist secret`` are
explicitly exempted for auditable synthetic test fixtures.
"""
import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parent.parent.parent
ALLOWLIST_MARKER = "pragma: allowlist secret"

_PLACEHOLDER_MARKERS = (
    "***",
    "xxx",
    "your_",
    "your-",
    "<",
    ">",
    "placeholder",
    "dummy",
    "test",
    "example",
    "changeme",
    "secret",
    "password",
    "redacted",
    "fake",
    "mock",
    "sample",
    "token",
)

_PATTERNS: Tuple[Tuple[str, "re.Pattern[str]"], ...] = (
    (
        "private_key_header",
        re.compile(r"-----BEGIN (?:RSA |DSA |EC |OPENSSH |PGP )?PRIVATE KEY-----"),
    ),
    (
        "github_token",
        re.compile(r"\b(?:(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{22,})\b"),
    ),
    (
        "aws_access_key",
        re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    ),
    (
        "llm_api_key",
        re.compile(r"\bsk-(?:proj-|ant-api\d+-)?[A-Za-z0-9_-]{32,}\b"),
    ),
    (
        "slack_token",
        re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b"),
    ),
    (
        "jwt_token",
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    ),
    (
        "bearer_header",
        re.compile(r"\bAuthorization\s*[:=]\s*[\"']?Bearer\s+[A-Za-z0-9._-]{20,}", re.IGNORECASE),
    ),
    (
        "connection_uri_creds",
        re.compile(r"\b(?:mongodb(?:\+srv)?|postgres(?:ql)?|mysql|redis|amqp)://[^/\s:@]+:[^/\s@]{4,}@"),
    ),
)

_REGISTER_SECRET_RE = re.compile(
    r"graphistry\.register\([^)]*\b(?:password|personal_key_secret)\s*=\s*[\"']([^\"']{6,})[\"']"
)


def _is_placeholder(value: str) -> bool:
    low = value.strip().lower()
    if len(set(low)) <= 2:
        return True
    return any(marker in low for marker in _PLACEHOLDER_MARKERS)


def scan_line(line: str) -> List[str]:
    """Return list of triggered rule names for a single added line (never secret values)."""
    if ALLOWLIST_MARKER in line:
        return []
    hits: List[str] = []
    for name, pattern in _PATTERNS:
        if pattern.search(line):
            hits.append(name)
    for match in _REGISTER_SECRET_RE.finditer(line):
        if not _is_placeholder(match.group(1)):
            hits.append("graphistry_register_literal_secret")
            break
    return hits


def scan_unified_diff(diff_text: str) -> List[Tuple[str, int, str]]:
    """Parse ``git diff --unified=0`` output and return ``(path, lineno, rule)`` tuples."""
    findings: List[Tuple[str, int, str]] = []
    current_path = "<unknown>"
    current_line = 0
    hunk_re = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")

    for raw in diff_text.splitlines():
        if raw.startswith("+++ b/"):
            current_path = raw[6:]
            continue
        if raw.startswith("+++ "):
            continue
        hunk = hunk_re.match(raw)
        if hunk:
            current_line = int(hunk.group(1))
            continue
        if raw.startswith("+"):
            added = raw[1:]
            for rule in scan_line(added):
                findings.append((current_path, current_line, rule))
            current_line += 1
    return findings


def _git_diff(repo: Path, args: Sequence[str]) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), "diff", "--unified=0", "--no-color", *args],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return ""
    return proc.stdout


def _ref_exists(repo: Path, ref: str) -> bool:
    proc = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--verify", "--quiet", ref],
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0


def _collect_diffs(repo: Path, base_ref: Optional[str]) -> Iterable[str]:
    if base_ref and _ref_exists(repo, base_ref):
        yield _git_diff(repo, [f"{base_ref}...HEAD"])
    elif not base_ref:
        gh_base = os.environ.get("GITHUB_BASE_REF", "").strip()
        if gh_base:
            candidate = f"origin/{gh_base}"
            if _ref_exists(repo, candidate):
                yield _git_diff(repo, [f"{candidate}...HEAD"])
    yield _git_diff(repo, ["HEAD"])


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Fast diff-only secret-scan guard.")
    parser.add_argument(
        "--base",
        default=None,
        help="Optional git base ref to diff against (scans <base>...HEAD plus working tree).",
    )
    args = parser.parse_args(argv)

    seen = set()
    findings: List[Tuple[str, int, str]] = []
    for diff_text in _collect_diffs(REPO, args.base):
        if not diff_text:
            continue
        for item in scan_unified_diff(diff_text):
            if item not in seen:
                seen.add(item)
                findings.append(item)

    if findings:
        for path, lineno, rule in findings:
            print(
                f"ERROR: {path}:{lineno}: potential secret ({rule}). "
                f"Remove it or add '# {ALLOWLIST_MARKER}' if synthetic.",
                file=sys.stderr,
            )
        return 1
    print("Secret-scan diff guard: OK (0 findings)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
