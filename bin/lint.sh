#!/bin/bash
set -ex

# Run from project root
# Non-zero exit code on fail

# Resolve ruff command (prefer uvx, then bare, then python -m)
if command -v uvx >/dev/null 2>&1; then
  RUFF_CMD="uvx ruff"
elif command -v ruff >/dev/null 2>&1; then
  RUFF_CMD="ruff"
elif command -v python >/dev/null 2>&1; then
  RUFF_CMD="python -m ruff"
elif command -v python3 >/dev/null 2>&1; then
  RUFF_CMD="python3 -m ruff"
else
  echo "ruff not found. Install ruff or set it on PATH."
  exit 1
fi

RUFF_CMD="$RUFF_CMD" ./bin/ruff.sh "$@"

# Type-hygiene ratchet (missing annotations, Any/cast, bare generics,
# setattr/attr-writes onto a caller-owned Plottable, closed-vocabulary `str`).
# Per-file counts may shrink but never grow; see DEVELOP.md "Type hygiene guard".
# Stdlib-only, ~1.5s, identical results on py3.8-3.14.
echo "Running type-hygiene guard ..."
if command -v python >/dev/null 2>&1; then
  PY_CMD=python
elif command -v python3 >/dev/null 2>&1; then
  PY_CMD=python3
else
  echo "ERROR: no python interpreter found for the type-hygiene guard."
  exit 1
fi
GUARD_DIFF_ARGS=()
if [ -n "${GUARD_DIFF_BASE:-}" ]; then
  GUARD_DIFF_ARGS=(--diff "$GUARD_DIFF_BASE" --strict-touched "$GUARD_DIFF_BASE")
fi
"$PY_CMD" ./bin/ci/ci_type_hygiene_guard.py "${GUARD_DIFF_ARGS[@]}"

# Comment-encoding ratchet (multi-line comment runs, perf/complexity claims,
# issue numbers used as rationale). Per-file counts may shrink but never grow;
# see DEVELOP.md "Comment density guard".
echo "Running comment-encoding guard ..."
"$PY_CMD" ./bin/ci/ci_comment_density_guard.py "${GUARD_DIFF_ARGS[@]}"

# Check for relative imports with '..' using custom regex
# This will fail if any relative imports with .. are found
echo "Checking for relative imports with '..' ..."
if grep -r "from \.\." graphistry --include="*.py" --exclude-dir="__pycache__"; then
    echo "ERROR: Found relative imports with '..'. Use absolute imports instead."
    exit 1
fi

# Fast static CI guards: stdlib-only, each under one second.
LINT_QUICK_GUARDS="${LINT_QUICK_GUARDS:-1}"
if [ "$LINT_QUICK_GUARDS" != "0" ]; then
  echo "Running quick CI guards ..."
  "$PY_CMD" ./bin/ci/ci_gpu_gate_audit.py
  "$PY_CMD" ./bin/ci/ci_cypher_surface_guard.py
  "$PY_CMD" ./bin/ci/ci_rapids_api_guard.py
  "$PY_CMD" ./bin/ci/ci_gfql_merge_guard.py
  "$PY_CMD" ./bin/ci/ci_no_workspace_hooks_guard.py
else
  echo "Skipping quick CI guards (LINT_QUICK_GUARDS=0)."
fi

