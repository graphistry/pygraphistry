"""Parse a non-pretty mypy terminal report without accepting partial output."""

import collections
import re
from typing import Dict, List, Tuple


_DIAGNOSTIC = re.compile(r"(.+[.]pyi?):[0-9]+: (note|error): (.+)")
_CLEAN = re.compile(r"Success: no issues found in ([1-9][0-9]*) source files?")
_SUMMARY = re.compile(r"Found ([1-9][0-9]*) errors? in ([1-9][0-9]*) files? [(]checked ([1-9][0-9]*) source files?[)]")


def diagnostics(stdout: str, status: int) -> Tuple[int, Dict[str, List[str]]]:
    lines = stdout.splitlines()
    if status not in (0, 1) or not lines:
        raise ValueError("mypy did not produce a complete report")
    summary = lines.pop()
    findings: Dict[str, List[str]] = collections.defaultdict(list)
    for line in lines:
        match = _DIAGNOSTIC.fullmatch(line)
        if not match:
            raise ValueError("unexpected mypy output: " + line)
        if match[2] == "error":
            findings[match[1]].append(line)
    if status == 0:
        clean = _CLEAN.fullmatch(summary)
        if not clean or findings:
            raise ValueError("mypy success report is inconsistent")
        return int(clean[1]), findings
    summary_match = _SUMMARY.fullmatch(summary)
    if not summary_match:
        raise ValueError("mypy error report is truncated")
    total, files, checked = map(int, summary_match.groups())
    if total != sum(map(len, findings.values())) or files != len(findings):
        raise ValueError("mypy findings and summary disagree")
    return checked, findings
