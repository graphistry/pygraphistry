#!/usr/bin/env python3
"""Offline changelog release-boundary checker for prospective PR merges.

Verifies that a candidate CHANGELOG.md modifies only the unreleased
`## [Development]` section and never edits released version history, the file
header, or adds new top-level `## ` sections. Runs with zero network access
inside a strict terminal sandbox.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import List, Optional, Tuple

DEVELOPMENT_MARKER = "<!-- Do Not Erase This Section - Used for tracking unreleased changes -->"
DEVELOPMENT_HEADING_RE = re.compile(r"^## \[Development\]\r?$", re.MULTILINE)
RELEASE_HEADING_RE = re.compile(r"^## \[\d+\.\d+\.\d+[^\r\n]*$", re.MULTILINE)
ANY_H2_RE = re.compile(r"^## ", re.MULTILINE)


def _split_changelog(text: str) -> Tuple[str, str, str]:
    if text.count(DEVELOPMENT_MARKER) != 1:
        raise ValueError("missing or duplicated Development marker")
    cut = text.index(DEVELOPMENT_MARKER) + len(DEVELOPMENT_MARKER)
    header = text[:cut]
    rest = text[cut:]
    first_release = RELEASE_HEADING_RE.search(rest)
    if first_release is None or DEVELOPMENT_HEADING_RE.search(header) is None:
        raise ValueError("unrecognized changelog structure")
    return header, rest[: first_release.start()], rest[first_release.start() :]


def check_release_boundary(base_text: str, candidate_text: str) -> str:
    """Return 'development', 'same', 'HISTORY', 'HEADER', or 'SECTION'."""
    base_header, base_dev, base_history = _split_changelog(base_text)
    cand_header, cand_dev, cand_history = _split_changelog(candidate_text)
    if base_history != cand_history:
        return "HISTORY"
    if base_header != cand_header:
        return "HEADER"
    if ANY_H2_RE.search(cand_dev):
        return "SECTION"
    return "same" if base_dev == cand_dev else "development"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Check CHANGELOG.md release boundary.")
    parser.add_argument("base_changelog", type=Path)
    parser.add_argument("candidate_changelog", type=Path)
    ns = parser.parse_args(argv)

    base_text = ns.base_changelog.read_text(encoding="utf-8-sig")
    cand_text = ns.candidate_changelog.read_text(encoding="utf-8-sig")
    verdict = check_release_boundary(base_text, cand_text)
    sys.stdout.write(f"{verdict}\n")
    return 0 if verdict in ("development", "same") else 1


if __name__ == "__main__":
    raise SystemExit(main())
