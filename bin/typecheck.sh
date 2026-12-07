#!/bin/bash
set -euo pipefail

# Run from project root. Non-zero exit code on fail.
#
# Local and CI share this entrypoint: CI's bin/ci/ci_mypy_guard.py runs it with
# `--output json` to ratchet the project-environment errors. bin/mypy.sh resolves
# mypy from the active project venv first, so the locked NumPy/pandas/pandas-stubs
# are visible; `uvx` is only a bare-shell fallback when no project mypy exists
# (issue #2495). Do not reintroduce an unconditional uvx preference here.

SCRIPT_DIR="$( cd "$( dirname -- "${BASH_SOURCE[0]}" )" && pwd )"

exec "$SCRIPT_DIR/mypy.sh" "$@"
