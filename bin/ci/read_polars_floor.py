#!/usr/bin/env python3
"""Read the lower-bound Polars version declared by setup.py."""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path


def read_polars_floor(setup_path: Path) -> str:
    try:
        tree = ast.parse(setup_path.read_text(encoding="utf-8"), filename=str(setup_path))
    except (OSError, SyntaxError) as exc:
        raise ValueError(f"cannot parse Polars floor from {setup_path}: {exc}") from exc

    for statement in tree.body:
        if not isinstance(statement, ast.Assign):
            continue
        if not any(isinstance(target, ast.Name) and target.id == "base_extras_light" for target in statement.targets):
            continue
        try:
            extras = ast.literal_eval(statement.value)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"base_extras_light in {setup_path} must be a literal dict") from exc
        polars_requirements = extras.get("polars") if isinstance(extras, dict) else None
        if not isinstance(polars_requirements, list):
            raise ValueError(f"base_extras_light['polars'] missing or not a list in {setup_path}")
        floors = [
            match.group(1)
            for requirement in polars_requirements
            if isinstance(requirement, str)
            if (match := re.fullmatch(r"polars\s*>=\s*([0-9]+(?:\.[0-9]+){1,2})", requirement))
        ]
        if len(floors) != 1:
            raise ValueError(f"expected one literal 'polars>=VERSION' requirement, found {len(floors)}")
        version_parts = floors[0].split(".")
        return ".".join(version_parts + ["0"] * (3 - len(version_parts)))
    raise ValueError(f"base_extras_light assignment not found in {setup_path}")


if __name__ == "__main__":
    source = Path(sys.argv[1]) if len(sys.argv) == 2 else Path(__file__).resolve().parents[2] / "setup.py"
    try:
        sys.stdout.write(f"{read_polars_floor(source)}\n")
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
