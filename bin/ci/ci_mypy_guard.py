#!/usr/bin/env python3
"""Run project mypy once and enforce its reviewed per-file baseline."""

from __future__ import annotations

import configparser
import json
import os
from importlib.metadata import distribution
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

from mypy_policy import compare
from mypy_report import diagnostics

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "bin" / "ci" / "ci_mypy_baseline.json"
CONFIG = ROOT / "mypy.ini"
TARGET = "graphistry"
REQUIRED_STUBS = ("pandas-stubs", "types-defusedxml", "types-requests", "types-tqdm")


def _error(message: str) -> RuntimeError:
    return RuntimeError(message)


def validate_config(path: Path) -> None:
    parser = configparser.ConfigParser()
    if not parser.read(path):
        raise _error("cannot read mypy config")
    if not parser.has_section("mypy"):
        raise _error("mypy config has no [mypy] section")
    for section in parser.sections():
        if section == "mypy":
            project = True
        elif section.startswith("mypy-"):
            patterns = [part.strip().lower() for part in section[5:].split(",")]
            project = any(pattern == "*" or pattern.startswith("*") or "graphistry" in pattern for pattern in patterns)
        else:
            continue
        if not project:
            continue
        suppressed = parser.get(section, "disable_error_code", fallback="").strip()
        imports = parser.get(section, "follow_imports", fallback="normal").strip().lower()
        if (
            parser.getboolean(section, "ignore_errors", fallback=False)
            or parser.getboolean(section, "no_ignore_errors", fallback=True) is False
            or suppressed
            or imports in {"skip", "silent"}
        ):
            raise _error("mypy config suppresses project diagnostics in [%s]" % section)


def validate_baseline(payload: object, key: str) -> Dict[str, int]:
    if not isinstance(payload, dict) or not isinstance(payload.get("versions"), dict):
        raise _error("baseline must contain versions")
    versions = payload["versions"]
    if key not in versions:
        raise _error("no reviewed mypy baseline for Python " + key)
    entry = versions[key]
    if not isinstance(entry, dict) or set(entry) != {"mypy_version", "files_checked", "errors"}:
        raise _error("invalid baseline entry for Python " + key)
    if not isinstance(entry["mypy_version"], str) or not entry["mypy_version"].strip():
        raise _error("baseline mypy version must be non-empty")
    floor = entry["files_checked"]
    budgets = entry["errors"]
    if type(floor) is not int or floor < 1 or not isinstance(budgets, dict):
        raise _error("invalid baseline scope or budgets")
    if any(not isinstance(path, str) or not path.startswith("graphistry/") for path in budgets):
        raise _error("baseline paths must be project files")
    if any(type(count) is not int or count < 0 for count in budgets.values()):
        raise _error("baseline budgets must be non-negative integers")
    return budgets


def report() -> int:
    key = "%d.%d" % sys.version_info[:2]
    try:
        missing_stubs = []
        for name in REQUIRED_STUBS:
            try:
                distribution(name)
            except Exception:
                missing_stubs.append(name)
        if missing_stubs:
            raise _error("required mypy stub distributions are missing; install the test extra: " + ", ".join(missing_stubs))
        baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
        budgets = validate_baseline(baseline, key)
        validate_config(CONFIG)
        if (
            baseline["versions"][key]["mypy_version"]
            != subprocess.check_output([sys.executable, "-m", "mypy", "--version"], text=True).strip()
        ):
            raise _error("mypy version does not match reviewed baseline")
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "mypy",
                "--config-file",
                str(CONFIG),
                "--no-pretty",
                "--no-color-output",
                "--no-incremental",
                TARGET,
            ],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if proc.stderr:
            sys.stderr.write(proc.stderr)
            raise _error("mypy wrote an error outside its report")
        checked, findings = diagnostics(proc.stdout, proc.returncode)
        if any("Cannot find implementation or library stub" in line for lines in findings.values() for line in lines):
            raise _error("required mypy stubs are missing; install the project lock sets before a full check")
        failures = compare(checked, findings, baseline["versions"][key]["files_checked"], budgets)
    except (OSError, json.JSONDecodeError, KeyError, RuntimeError, TypeError, ValueError, subprocess.SubprocessError) as exc:
        sys.stderr.write("Cannot verify mypy results: %s\n" % exc)
        return 2
    count = sum(len(lines) for lines in findings.values())
    sys.stdout.write("Python %s: checked %d source files, found %d errors\n" % (key, checked, count))
    if failures:
        sys.stderr.write("\n".join(failures) + "\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(report())
