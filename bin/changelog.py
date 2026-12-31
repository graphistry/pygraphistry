#!/usr/bin/env python3
"""Fragment-based changelog validator, renderer, and release auditor.

Stdlib-only (Python 3.8+). Contributors add one file per PR under `changelog.d/`
so concurrent PRs never conflict in `CHANGELOG.md`. At release time, fragments
are deterministically assembled into a new version section while preserving all
past releases byte-for-byte.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

DEV_HEADING = "## [Development]"
DEV_MARKER = "<!-- Do Not Erase This Section - Used for tracking unreleased changes -->"

CATEGORY_ORDER: Tuple[Tuple[str, str], ...] = (
    ("breaking", "Breaking"),
    ("deprecated", "Deprecated"),
    ("security", "Security"),
    ("performance", "Performance"),
    ("added", "Added"),
    ("fixed", "Fixed"),
    ("changed", "Changed"),
    ("removed", "Removed"),
    ("docs", "Docs"),
    ("tests", "Tests"),
    ("infra", "Infra"),
    ("contributor", "New Contributors"),
)

CATEGORY_ALIASES: Dict[str, str] = {
    "breaking": "breaking",
    "deprecated": "deprecated",
    "security": "security",
    "perf": "performance",
    "performance": "performance",
    "added": "added",
    "add": "added",
    "feat": "added",
    "feature": "added",
    "fixed": "fixed",
    "fix": "fixed",
    "bugfix": "fixed",
    "changed": "changed",
    "change": "changed",
    "removed": "removed",
    "remove": "removed",
    "docs": "docs",
    "doc": "docs",
    "documentation": "docs",
    "tests": "tests",
    "test": "tests",
    "infra": "infra",
    "ci": "infra",
    "contributor": "contributor",
    "contributors": "contributor",
    "new-contributor": "contributor",
    "ignore": "ignore",
    "internal": "ignore",
    "skip": "ignore",
    "trivial": "ignore",
}

HEADING_TO_CATEGORY: Dict[str, str] = {
    heading.lower(): cat for cat, heading in CATEGORY_ORDER
}
HEADING_TO_CATEGORY["documentation"] = "docs"
HEADING_TO_CATEGORY["bug fixes"] = "fixed"

RESERVED_FILES: Set[str] = {"README.md", "TEMPLATE.md", ".gitkeep"}
FRAGMENT_NAME_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)\.([A-Za-z-]+)\.md$")
LEADING_ID_RE = re.compile(r"^(\d+)(?:[-_.]|$)")
PR_REF_RE = re.compile(r"(?:^|[^A-Za-z0-9])#(\d+)\b|/pull/(\d+)\b|/issues/(\d+)\b")
SUBJECT_PR_RE = re.compile(r"\(#(\d+)\)\s*$")
VERSION_HEADING_RE = re.compile(r"^## \[([^\]]+)\](?:\s*-\s*(\S+))?\s*$")
SECTION_HEADING_RE = re.compile(r"^###\s+(.+?)\s*$")
META_COMMENT_RE = re.compile(r"<!--\s*(.*?)\s*-->", re.DOTALL)
REVERT_COMMIT_RE = re.compile(r"This reverts commit ([0-9a-f]{7,40})\b")
REVERT_SUBJECT_RE = re.compile(r'^Revert\s+"(.+)"\s*$')
GFQL_EXAMPLE_RE = re.compile(
    r"\b(?:MATCH|RETURN|UNWIND|OPTIONAL\s+MATCH|CALL|GRAPH\s*\{)\b|"
    r"\.(?:gfql|hop|chain)\s*\(|\b(?:e_forward|e_reverse|e_undirected|n)\s*\(",
    re.IGNORECASE,
)
GFQL_CODE_PREFIXES: Tuple[str, ...] = (
    "graphistry/compute/gfql/",
    "graphistry/compute/gfql_unified.py",
    "graphistry/compute/gfql_fast_paths.py",
    "graphistry/compute/chain.py",
    "graphistry/compute/hop.py",
)
SKIP_TRAILER_RE = re.compile(r"^\s*Changelog-skip:\s*(\S.*)$", re.IGNORECASE | re.MULTILINE)


@dataclass(frozen=True)
class Fragment:
    path: Path
    filename: str
    stem: str
    category: str
    raw_text: str
    rendered_bullet: str
    primary_id: Optional[int]
    refs: Tuple[int, ...]
    meta: Dict[str, str]
    is_exclusion: bool


@dataclass
class CheckResult:
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    fragments: List[Fragment] = field(default_factory=list)


@dataclass
class AuditCommit:
    sha: str
    subject: str
    body: str
    parents: Tuple[str, ...]
    files: Tuple[str, ...]
    pr_number: Optional[int]
    reverts_sha: Optional[str]
    reverts_subject: Optional[str]
    skip_reason: Optional[str]
    patch_id: Optional[str]


@dataclass
class AuditReport:
    from_ref: str
    to_ref: str
    accounted_notes: List[Dict[str, object]] = field(default_factory=list)
    accounted_exclusions: List[Dict[str, object]] = field(default_factory=list)
    reverted_pairs: List[Dict[str, object]] = field(default_factory=list)
    hotfix_deduped: List[Dict[str, object]] = field(default_factory=list)
    missing: List[Dict[str, object]] = field(default_factory=list)
    duplicates: List[Dict[str, object]] = field(default_factory=list)
    stale: List[Dict[str, object]] = field(default_factory=list)
    collisions: List[Dict[str, object]] = field(default_factory=list)

    def ok(self) -> bool:
        return not (self.missing or self.duplicates or self.stale or self.collisions)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalize_for_dedup(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lstrip("-* ").strip()).lower()


def _parse_meta(raw_text: str) -> Tuple[Dict[str, str], str]:
    meta: Dict[str, str] = {}

    def _consume(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if ":" not in inner:
            return match.group(0)
        parsed_any = False
        for part in re.split(r"[;\n]+", inner):
            part = part.strip()
            if not part or ":" not in part:
                continue
            key, val = part.split(":", 1)
            norm_key = key.strip().lower().replace("-", "_")
            if re.fullmatch(r"[a-z][a-z0-9_]*", norm_key):
                meta[norm_key] = val.strip()
                parsed_any = True
        return "" if parsed_any else match.group(0)

    stripped = META_COMMENT_RE.sub(_consume, raw_text).strip()
    return meta, stripped


def _extract_refs(stem: str, body: str, meta: Dict[str, str]) -> Tuple[Optional[int], Tuple[int, ...]]:
    refs: Set[int] = set()
    primary_id: Optional[int] = None

    if "pr" in meta:
        m = re.search(r"(\d+)", meta["pr"])
        if m:
            primary_id = int(m.group(1))
            refs.add(primary_id)

    m_lead = LEADING_ID_RE.match(stem)
    if m_lead:
        lead_num = int(m_lead.group(1))
        refs.add(lead_num)
        if primary_id is None:
            primary_id = lead_num

    for key in ("issues", "issue", "refs", "prs"):
        if key in meta:
            for num in re.findall(r"\d+", meta[key]):
                refs.add(int(num))

    for match in PR_REF_RE.finditer(body):
        num_str = match.group(1) or match.group(2) or match.group(3)
        if num_str:
            num_val = int(num_str)
            refs.add(num_val)
            if primary_id is None:
                primary_id = num_val

    return primary_id, tuple(sorted(refs))


def _format_bullet(body: str) -> str:
    lines = [line.rstrip() for line in body.strip().splitlines()]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return ""

    first = lines[0]
    if first.startswith("- "):
        formatted = [first]
    elif first.startswith("* "):
        formatted = ["- " + first[2:]]
    else:
        formatted = ["- " + first.lstrip()]

    for line in lines[1:]:
        if not line.strip():
            formatted.append("")
        elif line.startswith("  "):
            formatted.append(line)
        else:
            formatted.append("  " + line)
    return "\n".join(formatted)


def _has_unclosed_fence(text: str) -> bool:
    fence_count = 0
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            fence_count += 1
    return fence_count % 2 != 0


def parse_fragment(path: Path) -> Tuple[Optional[Fragment], List[str]]:
    errors: List[str] = []
    filename = path.name
    match = FRAGMENT_NAME_RE.match(filename)
    if not match:
        return None, [
            f"{filename}: invalid fragment filename; expected '<id-or-slug>.<category>.md' "
            f"(e.g. '3409-spanner-arg-order.fixed.md')"
        ]

    stem, raw_cat = match.group(1), match.group(2).lower()
    category = CATEGORY_ALIASES.get(raw_cat)
    if category is None:
        valid = ", ".join(sorted(set(CATEGORY_ALIASES.keys())))
        return None, [f"{filename}: unknown category '{raw_cat}'; valid categories: {valid}"]

    try:
        raw_text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        return None, [f"{filename}: invalid UTF-8 ({exc})"]

    meta, body = _parse_meta(raw_text)
    if not body:
        return None, [f"{filename}: fragment body is empty"]

    if _has_unclosed_fence(body):
        errors.append(f"{filename}: unclosed fenced code block (```)")

    for line in body.splitlines():
        if VERSION_HEADING_RE.match(line.strip()) or SECTION_HEADING_RE.match(line.strip()):
            errors.append(f"{filename}: must not contain release or section headings ('{line.strip()}')")

    primary_id, refs = _extract_refs(stem, body, meta)
    rendered_bullet = "" if category == "ignore" else _format_bullet(body)
    if category != "ignore" and not rendered_bullet:
        errors.append(f"{filename}: fragment rendered to empty bullet")

    frag = Fragment(
        path=path,
        filename=filename,
        stem=stem,
        category=category,
        raw_text=raw_text,
        rendered_bullet=rendered_bullet,
        primary_id=primary_id,
        refs=refs,
        meta=meta,
        is_exclusion=(category == "ignore"),
    )
    return frag, errors


def load_fragments(fragments_dir: Path) -> CheckResult:
    result = CheckResult()
    if not fragments_dir.exists():
        return result

    seen_stems: Dict[str, List[str]] = {}
    seen_bullets: Dict[str, str] = {}
    seen_pr_meta: Dict[int, str] = {}

    for entry in sorted(fragments_dir.iterdir(), key=lambda p: p.name):
        if entry.is_dir():
            result.errors.append(f"{entry.name}/: nested directories are not allowed in {fragments_dir.name}/")
            continue
        if entry.name in RESERVED_FILES:
            continue
        frag, errs = parse_fragment(entry)
        result.errors.extend(errs)
        if frag is None:
            continue
        result.fragments.append(frag)

        stem_key = frag.stem.lower()
        seen_stems.setdefault(stem_key, []).append(frag.filename)

        if not frag.is_exclusion:
            norm = _normalize_for_dedup(frag.rendered_bullet)
            if norm in seen_bullets:
                result.errors.append(
                    f"{frag.filename}: duplicate changelog bullet text (matches {seen_bullets[norm]})"
                )
            else:
                seen_bullets[norm] = frag.filename

            if "pr" in frag.meta and frag.primary_id is not None:
                if frag.primary_id in seen_pr_meta:
                    result.errors.append(
                        f"{frag.filename}: duplicate PR #{frag.primary_id} already covered by {seen_pr_meta[frag.primary_id]}"
                    )
                else:
                    seen_pr_meta[frag.primary_id] = frag.filename

    for stem_key, names in sorted(seen_stems.items()):
        if len(names) > 1:
            result.errors.append(
                f"stem collision for '{stem_key}': multiple fragments share the same stem ({', '.join(names)})"
            )

    return result


def split_changelog(changelog_bytes: bytes) -> Tuple[str, str, bytes]:
    """Split CHANGELOG.md into (prefix_through_dev_marker, dev_body, released_tail_exact_bytes)."""
    marker_idx = changelog_bytes.find(DEV_MARKER.encode("utf-8"))
    if marker_idx == -1:
        dev_idx = changelog_bytes.find(DEV_HEADING.encode("utf-8"))
        if dev_idx == -1:
            raise ValueError(f"CHANGELOG.md is missing '{DEV_HEADING}'")
        line_end = changelog_bytes.find(b"\n", dev_idx)
        header_end = len(changelog_bytes) if line_end == -1 else line_end + 1
    else:
        line_end = changelog_bytes.find(b"\n", marker_idx)
        header_end = len(changelog_bytes) if line_end == -1 else line_end + 1

    prefix = changelog_bytes[:header_end].decode("utf-8")
    rest = changelog_bytes[header_end:]

    release_match = re.search(rb"(?m)^## \[(?!Development\])[^\]]+\]", rest)
    if release_match is None:
        return prefix, rest.decode("utf-8"), b""

    dev_body = rest[: release_match.start()].decode("utf-8")
    released_tail = rest[release_match.start() :]
    return prefix, dev_body, released_tail


def parse_manual_dev_sections(dev_body: str) -> Dict[str, List[str]]:
    """Parse legacy manual bullets under ## [Development] into canonical categories."""
    sections: Dict[str, List[str]] = {}
    current_cat: Optional[str] = None
    current_lines: List[str] = []

    def _flush() -> None:
        nonlocal current_lines
        if current_cat is not None and current_lines:
            bullet = "\n".join(current_lines).strip()
            if bullet:
                sections.setdefault(current_cat, []).append(bullet)
        current_lines = []

    for line in dev_body.splitlines():
        sec_m = SECTION_HEADING_RE.match(line.strip())
        if sec_m:
            _flush()
            heading_key = sec_m.group(1).strip().lower()
            current_cat = HEADING_TO_CATEGORY.get(heading_key, "changed")
            continue
        if current_cat is None:
            continue
        if line.startswith("- ") or line.startswith("* "):
            _flush()
            current_lines = ["- " + line[2:].rstrip()]
        elif current_lines:
            if line.strip():
                current_lines.append(line.rstrip())
            else:
                current_lines.append("")
    _flush()
    return sections


def _fragment_sort_key(frag: Fragment) -> Tuple[int, int, str]:
    if frag.primary_id is not None:
        return (0, -frag.primary_id, frag.filename)
    return (1, 0, frag.filename)


def render_release_section(
    version: str,
    date_str: str,
    fragments: Sequence[Fragment],
    manual_sections: Optional[Dict[str, List[str]]] = None,
) -> str:
    by_cat: Dict[str, List[str]] = {}
    seen_norm: Set[str] = set()

    for frag in sorted(
        (f for f in fragments if not f.is_exclusion),
        key=_fragment_sort_key,
    ):
        norm = _normalize_for_dedup(frag.rendered_bullet)
        if norm in seen_norm:
            continue
        seen_norm.add(norm)
        by_cat.setdefault(frag.category, []).append(frag.rendered_bullet)

    if manual_sections:
        for cat, bullets in manual_sections.items():
            for bullet in bullets:
                norm = _normalize_for_dedup(bullet)
                if norm not in seen_norm:
                    seen_norm.add(norm)
                    by_cat.setdefault(cat, []).append(bullet)

    parts: List[str] = [f"## [{version}] - {date_str}"]
    for cat, heading in CATEGORY_ORDER:
        cat_bullets = by_cat.get(cat)
        if not cat_bullets:
            continue
        parts.append("")
        parts.append(f"### {heading}")
        parts.append("")
        parts.append("\n\n".join(cat_bullets))

    return "\n".join(parts) + "\n\n"


def render_changelog_bytes(
    changelog_bytes: bytes,
    version: str,
    date_str: str,
    fragments: Sequence[Fragment],
    include_unreleased_manual: bool = True,
) -> Tuple[bytes, str, str]:
    """Render updated CHANGELOG.md bytes and prove released tail SHA-256 is byte-identical."""
    prefix, dev_body, released_tail = split_changelog(changelog_bytes)
    before_tail_sha = _sha256_bytes(released_tail)

    manual_sections = parse_manual_dev_sections(dev_body) if include_unreleased_manual else None
    remaining_dev = "\n" if include_unreleased_manual else (dev_body if dev_body.endswith("\n") else dev_body + "\n")
    release_block = render_release_section(version, date_str, fragments, manual_sections=manual_sections)

    updated = prefix.encode("utf-8") + remaining_dev.encode("utf-8") + release_block.encode("utf-8") + released_tail
    _, _, after_tail = split_changelog(updated)
    # Strip the newly inserted release block to confirm historical releases match byte-for-byte.
    if released_tail:
        if not updated.endswith(released_tail):
            raise AssertionError("Historical released tail was not preserved byte-for-byte")
        after_tail_sha = _sha256_bytes(updated[-len(released_tail) :])
    else:
        after_tail_sha = _sha256_bytes(b"")
    if before_tail_sha != after_tail_sha:
        raise AssertionError("Released tail SHA-256 mismatch")
    return updated, before_tail_sha, after_tail_sha


def _git(repo_root: Path, args: Sequence[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo_root),
        check=check,
        capture_output=True,
        text=True,
    )


def _git_bytes(repo_root: Path, args: Sequence[str]) -> bytes:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo_root),
        check=True,
        capture_output=True,
    )
    return proc.stdout


def _commit_patch_id(repo_root: Path, sha: str) -> Optional[str]:
    diff_proc = subprocess.run(
        ["git", "show", "--format=", sha],
        cwd=str(repo_root),
        check=False,
        capture_output=True,
    )
    if diff_proc.returncode != 0 or not diff_proc.stdout.strip():
        return None
    pid_proc = subprocess.run(
        ["git", "patch-id", "--stable"],
        cwd=str(repo_root),
        input=diff_proc.stdout,
        check=False,
        capture_output=True,
    )
    if pid_proc.returncode != 0 or not pid_proc.stdout.strip():
        return None
    return pid_proc.stdout.decode("utf-8", errors="replace").split()[0]


def _extract_released_refs_and_bullets(released_tail: bytes) -> Tuple[Set[int], Set[str]]:
    text = released_tail.decode("utf-8", errors="replace")
    refs: Set[int] = set()
    bullets: Set[str] = set()
    for m in PR_REF_RE.finditer(text):
        num_str = m.group(1) or m.group(2) or m.group(3)
        if num_str:
            refs.add(int(num_str))
    for line in text.splitlines():
        if line.startswith("- ") or line.startswith("* "):
            bullets.add(_normalize_for_dedup(line))
    return refs, bullets


def check_repo(
    repo_root: Path,
    fragments_dir: Path,
    changelog_path: Path,
    base_ref: Optional[str] = None,
    head_ref: str = "HEAD",
) -> CheckResult:
    res = load_fragments(fragments_dir)

    if changelog_path.exists():
        cl_bytes = changelog_path.read_bytes()
        try:
            _, dev_body, released_tail = split_changelog(cl_bytes)
        except ValueError as exc:
            res.errors.append(str(exc))
            return res

        _, released_bullets = _extract_released_refs_and_bullets(released_tail)
        dev_manual = parse_manual_dev_sections(dev_body)
        manual_bullets = {
            _normalize_for_dedup(b) for bullets in dev_manual.values() for b in bullets
        }
        for frag in res.fragments:
            if frag.is_exclusion:
                continue
            norm = _normalize_for_dedup(frag.rendered_bullet)
            if norm in released_bullets:
                res.errors.append(
                    f"{frag.filename}: bullet text already exists in a released section of CHANGELOG.md"
                )
            elif norm in manual_bullets:
                res.errors.append(
                    f"{frag.filename}: bullet text duplicates an existing entry under ## [Development] in CHANGELOG.md"
                )

    if base_ref is not None:
        base_cl = _git_bytes(repo_root, ["show", f"{base_ref}:CHANGELOG.md"])
        head_cl = changelog_path.read_bytes() if head_ref == "WORKTREE" else _git_bytes(repo_root, ["show", f"{head_ref}:CHANGELOG.md"])
        _, _, base_tail = split_changelog(base_cl)
        _, _, head_tail = split_changelog(head_cl)
        if base_tail != head_tail:
            res.errors.append(
                f"CHANGELOG.md past released sections modified vs {base_ref} "
                f"(base sha256={_sha256_bytes(base_tail)[:12]}, head sha256={_sha256_bytes(head_tail)[:12]})"
            )

        diff_args = ["diff", "--name-only", base_ref] if head_ref == "WORKTREE" else ["diff", "--name-only", base_ref, head_ref]
        changed_files = [f for f in _git(repo_root, diff_args).stdout.splitlines() if f.strip()]
        if head_ref == "WORKTREE":
            untracked = _git(
                repo_root,
                ["ls-files", "--others", "--exclude-standard", "--", fragments_dir.name],
                check=False,
            ).stdout.splitlines()
            changed_files.extend(f.strip() for f in untracked if f.strip())
        touches_gfql_code = any(
            (f.startswith(GFQL_CODE_PREFIXES) and f.endswith(".py") and "/tests/" not in f)
            for f in changed_files
        )
        added_frags = [
            f for f in res.fragments
            if str(f.path.relative_to(repo_root)).replace("\\", "/") in changed_files
        ]
        if touches_gfql_code and added_frags:
            non_excl = [f for f in added_frags if not f.is_exclusion]
            if non_excl and not any(
                GFQL_EXAMPLE_RE.search(f.rendered_bullet) or f.meta.get("gfql_example", "").lower().startswith("n/a")
                for f in non_excl
            ):
                res.errors.append(
                    "GFQL code changed (#2455): fragment must include a short concrete query example "
                    "(Cypher or chain syntax) or explicit '<!-- gfql_example: n/a (<reason>) -->'"
                )

    return res


def _read_commits(repo_root: Path, from_ref: str, to_ref: str) -> List[AuditCommit]:
    fmt = "%H%x1f%P%x1f%s%x1f%b%x1e"
    out = _git(repo_root, ["log", "--first-parent", "--reverse", f"--format={fmt}", f"{from_ref}..{to_ref}"]).stdout
    commits: List[AuditCommit] = []
    for raw_rec in out.split("\x1e"):
        rec = raw_rec.strip("\n")
        if not rec:
            continue
        parts = rec.split("\x1f")
        if len(parts) < 4:
            continue
        sha, parents_str, subject, body = parts[0], parts[1], parts[2], parts[3]
        parents = tuple(p for p in parents_str.split() if p)
        files_out = _git(repo_root, ["diff-tree", "--no-commit-id", "--name-only", "-r", "-m", "--first-parent", sha]).stdout
        files = tuple(sorted({line.strip() for line in files_out.splitlines() if line.strip()}))

        pr_match = SUBJECT_PR_RE.search(subject)
        pr_number = int(pr_match.group(1)) if pr_match else None
        if pr_number is None:
            merge_pr = re.search(r"Merge pull request #(\d+)\b", subject)
            if merge_pr:
                pr_number = int(merge_pr.group(1))

        rev_sha_m = REVERT_COMMIT_RE.search(body)
        rev_subj_m = REVERT_SUBJECT_RE.match(subject)
        skip_m = SKIP_TRAILER_RE.search(body)

        commits.append(
            AuditCommit(
                sha=sha,
                subject=subject,
                body=body,
                parents=parents,
                files=files,
                pr_number=pr_number,
                reverts_sha=rev_sha_m.group(1) if rev_sha_m else None,
                reverts_subject=rev_subj_m.group(1) if rev_subj_m else None,
                skip_reason=skip_m.group(1).strip() if skip_m else None,
                patch_id=_commit_patch_id(repo_root, sha),
            )
        )
    return commits


def audit_release(
    repo_root: Path,
    from_ref: str,
    to_ref: str,
    fragments_dir: Path,
    changelog_path: Path,
    hotfix_ref: Optional[str] = None,
) -> AuditReport:
    report = AuditReport(from_ref=from_ref, to_ref=to_ref)
    check_res = load_fragments(fragments_dir)
    for err in check_res.errors:
        report.collisions.append({"error": err})

    commits = _read_commits(repo_root, from_ref, to_ref)
    fragments = check_res.fragments
    frag_by_rel: Dict[str, Fragment] = {
        str(f.path.relative_to(repo_root)).replace("\\", "/"): f for f in fragments
    }

    # 1. Identify reverts and cancel the reverted commit(s).
    reverted_shas: Set[str] = set()
    revert_commit_shas: Set[str] = set()
    reverted_prs: Set[int] = set()
    reverted_frag_paths: Set[str] = set()

    for commit in commits:
        target: Optional[AuditCommit] = None
        if commit.reverts_sha:
            for prev in commits:
                if prev.sha.startswith(commit.reverts_sha) and prev.sha != commit.sha:
                    target = prev
                    break
        if target is None and commit.reverts_subject:
            for prev in commits:
                if prev.subject == commit.reverts_subject and prev.sha != commit.sha:
                    target = prev
                    break
        if target is not None:
            reverted_shas.add(target.sha)
            revert_commit_shas.add(commit.sha)
            if target.pr_number is not None:
                reverted_prs.add(target.pr_number)
            for f in target.files:
                if f.startswith(fragments_dir.name + "/"):
                    reverted_frag_paths.add(f)
            report.reverted_pairs.append(
                {
                    "reverted_sha": target.sha[:8],
                    "reverted_subject": target.subject,
                    "revert_sha": commit.sha[:8],
                    "revert_subject": commit.subject,
                }
            )

    # 2. Identify hotfixes already shipped on hotfix_ref (e.g. master / prev patch tag).
    hotfix_patch_ids: Set[str] = set()
    hotfix_prs: Set[int] = set()
    if hotfix_ref:
        base_merge = _git(repo_root, ["merge-base", from_ref, hotfix_ref], check=False).stdout.strip()
        if base_merge:
            for hc in _read_commits(repo_root, base_merge, hotfix_ref):
                if hc.patch_id:
                    hotfix_patch_ids.add(hc.patch_id)
                if hc.pr_number is not None:
                    hotfix_prs.add(hc.pr_number)

    released_refs: Set[int] = set()
    if changelog_path.exists():
        _, _, released_tail = split_changelog(changelog_path.read_bytes())
        released_refs, _ = _extract_released_refs_and_bullets(released_tail)

    # 3. Map fragments to commits and detect collisions / duplicates / stale fragments.
    matched_fragments: Set[str] = set()
    pr_to_fragments: Dict[int, List[str]] = {}
    for frag in fragments:
        if frag.primary_id is not None and not frag.is_exclusion:
            pr_to_fragments.setdefault(frag.primary_id, []).append(frag.filename)
    for pr_id, names in sorted(pr_to_fragments.items()):
        if len(names) > 1:
            report.duplicates.append({"pr": pr_id, "fragments": names, "reason": "multiple fragments for same PR/issue"})

    for frag in fragments:
        rel = str(frag.path.relative_to(repo_root)).replace("\\", "/")
        if rel in reverted_frag_paths or (frag.primary_id is not None and frag.primary_id in reverted_prs):
            report.stale.append({"fragment": frag.filename, "reason": "belongs to a reverted commit/PR"})
            continue
        if (
            not frag.is_exclusion
            and frag.primary_id is not None
            and (frag.primary_id in hotfix_prs or frag.primary_id in released_refs)
        ):
            report.duplicates.append(
                {"fragment": frag.filename, "pr": frag.primary_id, "reason": "already released in hotfix/past release"}
            )

    # Track commits that only edit/fix an existing fragment (corrections).
    frag_touched_in_range: Set[str] = set()
    for commit in commits:
        for f in commit.files:
            if f in frag_by_rel:
                frag_touched_in_range.add(f)

    for commit in commits:
        if commit.sha in reverted_shas or commit.sha in revert_commit_shas:
            continue

        # Already shipped as a hotfix?
        is_hotfix_dup = (
            (commit.patch_id is not None and commit.patch_id in hotfix_patch_ids)
            or (commit.pr_number is not None and commit.pr_number in hotfix_prs)
        )
        if is_hotfix_dup:
            report.hotfix_deduped.append({"sha": commit.sha[:8], "subject": commit.subject, "pr": commit.pr_number})
            continue

        # Match fragments touched by this commit or referencing its PR number.
        commit_frags: List[Fragment] = []
        for f in commit.files:
            if f in frag_by_rel:
                commit_frags.append(frag_by_rel[f])
        if not commit_frags and commit.pr_number is not None:
            for frag in fragments:
                if frag.primary_id == commit.pr_number or commit.pr_number in frag.refs:
                    commit_frags.append(frag)

        if commit_frags:
            non_excl = [frag for frag in commit_frags if not frag.is_exclusion]
            excl = [frag for frag in commit_frags if frag.is_exclusion]
            for frag in commit_frags:
                matched_fragments.add(frag.filename)
            if non_excl:
                report.accounted_notes.append(
                    {
                        "sha": commit.sha[:8],
                        "subject": commit.subject,
                        "pr": commit.pr_number,
                        "fragments": [frag.filename for frag in non_excl],
                        "merge": len(commit.parents) > 1,
                    }
                )
            elif excl:
                report.accounted_exclusions.append(
                    {
                        "sha": commit.sha[:8],
                        "subject": commit.subject,
                        "pr": commit.pr_number,
                        "exclusion": excl[0].filename,
                    }
                )
            continue

        if commit.skip_reason:
            report.accounted_exclusions.append(
                {
                    "sha": commit.sha[:8],
                    "subject": commit.subject,
                    "pr": commit.pr_number,
                    "exclusion": f"Changelog-skip: {commit.skip_reason}",
                }
            )
            continue

        if commit.files and all(f.startswith(fragments_dir.name + "/") for f in commit.files):
            report.accounted_exclusions.append(
                {
                    "sha": commit.sha[:8],
                    "subject": commit.subject,
                    "pr": commit.pr_number,
                    "exclusion": "changelog-only maintenance",
                }
            )
            continue

        report.missing.append(
            {
                "sha": commit.sha[:8],
                "subject": commit.subject,
                "pr": commit.pr_number,
                "merge": len(commit.parents) > 1,
            }
        )

    # Detect stale fragments not tied to any commit in from_ref..to_ref.
    already_stale = {str(s["fragment"]) for s in report.stale}
    already_dup = {str(d["fragment"]) for d in report.duplicates if "fragment" in d}
    for frag in fragments:
        rel = str(frag.path.relative_to(repo_root)).replace("\\", "/")
        if frag.filename in already_stale or frag.filename in already_dup:
            continue
        if frag.filename not in matched_fragments and rel not in frag_touched_in_range:
            report.stale.append(
                {"fragment": frag.filename, "reason": f"not matched to any commit in {from_ref}..{to_ref}"}
            )

    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Fragment-based changelog tool.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_check = sub.add_parser("check", help="Validate changelog.d/ fragments and guardrails.")
    p_check.add_argument("--repo-root", type=Path, default=Path("."))
    p_check.add_argument("--fragments-dir", type=Path, default=None)
    p_check.add_argument("--changelog", type=Path, default=None)
    p_check.add_argument("--base", type=str, default=None)
    p_check.add_argument("--head", type=str, default="WORKTREE")

    p_render = sub.add_parser("render", help="Render a release section from changelog.d/ without modifying files.")
    p_render.add_argument("--version", required=True)
    p_render.add_argument("--date", required=True)
    p_render.add_argument("--repo-root", type=Path, default=Path("."))
    p_render.add_argument("--fragments-dir", type=Path, default=None)
    p_render.add_argument("--changelog", type=Path, default=None)
    p_render.add_argument("--no-manual-dev", action="store_true")
    p_render.add_argument("--output", type=Path, default=None)

    p_rel = sub.add_parser("release", help="Render CHANGELOG.md and remove consumed fragments.")
    p_rel.add_argument("--version", required=True)
    p_rel.add_argument("--date", required=True)
    p_rel.add_argument("--repo-root", type=Path, default=Path("."))
    p_rel.add_argument("--fragments-dir", type=Path, default=None)
    p_rel.add_argument("--changelog", type=Path, default=None)
    p_rel.add_argument("--no-manual-dev", action="store_true")
    p_rel.add_argument("--apply", action="store_true")

    p_audit = sub.add_parser("audit", help="Audit release commits against changelog.d/ fragments and exclusions.")
    p_audit.add_argument("--from-ref", required=True)
    p_audit.add_argument("--to-ref", default="HEAD")
    p_audit.add_argument("--hotfix-ref", default=None)
    p_audit.add_argument("--repo-root", type=Path, default=Path("."))
    p_audit.add_argument("--fragments-dir", type=Path, default=None)
    p_audit.add_argument("--changelog", type=Path, default=None)
    p_audit.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)
    repo_root: Path = args.repo_root.resolve()
    fragments_dir: Path = (args.fragments_dir or (repo_root / "changelog.d")).resolve()
    changelog_path: Path = (args.changelog or (repo_root / "CHANGELOG.md")).resolve()

    if args.cmd == "check":
        res = check_repo(repo_root, fragments_dir, changelog_path, base_ref=args.base, head_ref=args.head)
        for err in res.errors:
            sys.stderr.write(f"ERROR: {err}\n")
        if res.errors:
            return 1
        sys.stdout.write(f"changelog check OK ({len(res.fragments)} fragment(s) validated)\n")
        return 0

    if args.cmd in ("render", "release"):
        check_res = check_repo(repo_root, fragments_dir, changelog_path)
        if check_res.errors:
            for err in check_res.errors:
                sys.stderr.write(f"ERROR: {err}\n")
            return 1
        updated, before_sha, after_sha = render_changelog_bytes(
            changelog_path.read_bytes(),
            version=args.version,
            date_str=args.date,
            fragments=check_res.fragments,
            include_unreleased_manual=not args.no_manual_dev,
        )
        if args.cmd == "render":
            if args.output:
                args.output.write_bytes(updated)
            else:
                sys.stdout.write(updated.decode("utf-8"))
            sys.stderr.write(f"rendered {args.version} (past releases tail sha256={after_sha[:12]} unchanged)\n")
            return 0

        if args.apply:
            changelog_path.write_bytes(updated)
            removed = 0
            for frag in check_res.fragments:
                frag.path.unlink()
                removed += 1
            sys.stdout.write(
                f"released {args.version}: updated {changelog_path.name}, removed {removed} fragment(s), "
                f"past releases tail sha256={before_sha[:12]} (byte-identical)\n"
            )
        else:
            sys.stdout.write(
                f"dry-run release {args.version}: would consume {len(check_res.fragments)} fragment(s), "
                f"past releases tail sha256={before_sha[:12]} (byte-identical). Pass --apply to write.\n"
            )
        return 0

    if args.cmd == "audit":
        report = audit_release(
            repo_root,
            from_ref=args.from_ref,
            to_ref=args.to_ref,
            fragments_dir=fragments_dir,
            changelog_path=changelog_path,
            hotfix_ref=args.hotfix_ref,
        )
        payload = {
            "ok": report.ok(),
            "from_ref": report.from_ref,
            "to_ref": report.to_ref,
            "counts": {
                "accounted_notes": len(report.accounted_notes),
                "accounted_exclusions": len(report.accounted_exclusions),
                "reverted_pairs": len(report.reverted_pairs),
                "hotfix_deduped": len(report.hotfix_deduped),
                "missing": len(report.missing),
                "duplicates": len(report.duplicates),
                "stale": len(report.stale),
                "collisions": len(report.collisions),
            },
            "accounted_notes": report.accounted_notes,
            "accounted_exclusions": report.accounted_exclusions,
            "reverted_pairs": report.reverted_pairs,
            "hotfix_deduped": report.hotfix_deduped,
            "missing": report.missing,
            "duplicates": report.duplicates,
            "stale": report.stale,
            "collisions": report.collisions,
        }
        if args.json:
            sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        else:
            sys.stdout.write(
                f"audit {report.from_ref}..{report.to_ref}: ok={report.ok()} "
                f"notes={len(report.accounted_notes)} exclusions={len(report.accounted_exclusions)} "
                f"reverts={len(report.reverted_pairs)} hotfixes={len(report.hotfix_deduped)} "
                f"missing={len(report.missing)} duplicates={len(report.duplicates)} "
                f"stale={len(report.stale)} collisions={len(report.collisions)}\n"
            )
            for label, items in (
                ("MISSING", report.missing),
                ("DUPLICATE", report.duplicates),
                ("STALE", report.stale),
                ("COLLISION", report.collisions),
            ):
                for item in items:
                    sys.stderr.write(f"{label}: {json.dumps(item, sort_keys=True)}\n")
        return 0 if report.ok() else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
