#!/usr/bin/env python3
"""Resolve newer Spark direct pins without changing names, order, or comments."""

from __future__ import annotations

import ast
import datetime as dt
import re
import subprocess
import sys
import tempfile
from pathlib import Path

CUTOFF_PATTERN = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$")
PIN_PATTERN = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([0-9][A-Za-z0-9._+!-]*)(\s*(?:#.*)?)$")
SETUP_REQUIREMENT = re.compile(
    r"^\s*(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)"
    r"(?:\s*\[(?P<extras>[A-Za-z0-9._,-]+)\])?\s*"
    r"(?P<specifier>(?:(?:===|==|!=|~=|<=|>=|<|>)\s*[^,\s<>=~]+"
    r"(?:\s*,\s*(?:===|==|!=|~=|<=|>=|<|>)\s*[^,\s<>=~]+)*)?)\s*$"
)


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def main() -> None:
    if len(sys.argv) != 4:
        raise SystemExit("usage: bump-spark-lock-pins.py INPUT SETUP_PY CUTOFF")
    input_path, setup_path = map(Path, sys.argv[1:3])
    cutoff = sys.argv[3]
    if not CUTOFF_PATTERN.fullmatch(cutoff):
        raise SystemExit("invalid canonical cutoff: expected YYYY-MM-DDTHH:MM:SSZ")
    try:
        dt.datetime.strptime(cutoff, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError as exc:
        raise SystemExit(f"invalid canonical cutoff: {exc}")
    cutoff_dt = dt.datetime.strptime(cutoff, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
    if cutoff_dt > dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=6):
        raise SystemExit("cutoff is newer than the six-day cooldown")

    setup_tree = ast.parse(setup_path.read_text(encoding="utf-8"))
    assignments: dict[str, object] = {}
    for node in setup_tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    try:
                        assignments[target.id] = ast.literal_eval(node.value)
                    except (ValueError, TypeError):
                        pass
    core = assignments.get("core_requires")
    if not isinstance(core, list) or not all(isinstance(item, str) for item in core):
        raise SystemExit("could not safely extract setup.py core_requires")
    setup_bounds: dict[str, list[str]] = {}
    for raw in core:
        requirement, separator, marker = raw.partition(";")
        match = SETUP_REQUIREMENT.fullmatch(requirement)
        if not match or (separator and not marker.strip()):
            raise SystemExit(f"unsupported setup.py core requirement: {raw!r}")
        name = match.group("name")
        specifier = re.sub(r"\s+", "", match.group("specifier"))
        bound = f"{name}{specifier}"
        if separator:
            bound += f"; {marker.strip()}"
        setup_bounds.setdefault(norm(name), []).append(bound)

    original = input_path.read_text(encoding="ascii")
    lines = original.splitlines(keepends=True)
    direct: dict[str, str] = {}
    resolver_requirements: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = PIN_PATTERN.fullmatch(stripped)
        if not match:
            raise SystemExit(f"unsupported direct pin syntax: {line.rstrip()}")
        name = match.group(1)
        key = norm(name)
        if key in direct:
            raise SystemExit(f"duplicate direct package: {name}")
        direct[key] = name
        resolver_requirements.append(name)

    with tempfile.TemporaryDirectory(prefix="spark-pin-bump-") as temp:
        temp_dir = Path(temp)
        resolver_input = temp_dir / "spark.in"
        constraints = temp_dir / "setup-constraints.txt"
        resolved_lock = temp_dir / "spark.lock"
        resolver_input.write_text("\n".join(resolver_requirements) + "\n", encoding="ascii")
        bound_lines = [bound for values in setup_bounds.values() for bound in values]
        constraints.write_text("\n".join(bound_lines) + "\n", encoding="ascii")
        command = [
            "uv",
            "pip",
            "compile",
            str(resolver_input),
            "--python-version",
            "3.14",
            "--generate-hashes",
            "--exclude-newer",
            cutoff,
            "--upgrade",
            "--constraint",
            str(constraints),
            "-o",
            str(resolved_lock),
        ]
        subprocess.run(command, check=True)
        resolved: dict[str, str] = {}
        for lock_line in resolved_lock.read_text(encoding="ascii").splitlines():
            match = re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([0-9][A-Za-z0-9._+!-]*) \\\s*$", lock_line)
            if match and norm(match.group(1)) in direct:
                resolved[norm(match.group(1))] = match.group(2)
        if set(resolved) != set(direct):
            raise SystemExit(f"resolver package set mismatch: expected {sorted(direct)}, got {sorted(resolved)}")

    updated: list[str] = []
    for line in lines:
        match = re.fullmatch(r"(\s*)([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;#]+)(.*)", line.rstrip("\n"))
        if match and norm(match.group(2)) in resolved:
            newline = "\n" if line.endswith("\n") else ""
            line = f"{match.group(1)}{match.group(2)}=={resolved[norm(match.group(2))]}{match.group(4)}{newline}"
        updated.append(line)
    output = "".join(updated)
    if output != original:
        input_path.write_text(output, encoding="ascii")


if __name__ == "__main__":
    main()
