#!/bin/bash
set -ex

# Run from project root
# Non-zero exit code on fail

# Local convenience wrapper: prefer uvx so a bare shell with no project venv
# still gets a type check. CI's python-lint-types job does not call this script;
# it runs bin/ci/ci_mypy_guard.py so mypy comes from the locked venv and the
# installed NumPy/pandas stubs are actually consulted (issue #2495).

# Resolve mypy command, then delegate to runner (prefer uvx, then venv)
if command -v uvx >/dev/null 2>&1; then
  MYPY_CMD="uvx mypy"
elif command -v python >/dev/null 2>&1; then
  MYPY_CMD="python -m mypy"
else
  MYPY_CMD="mypy"
fi
MYPY_CMD="$MYPY_CMD" ./bin/mypy.sh "$@"
