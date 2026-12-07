#!/bin/bash
set -euo pipefail

# Run mypy from the project environment when one is active, so the locked
# NumPy/pandas/pandas-stubs are visible. `uvx` is only a bare-shell fallback: its
# isolated environment cannot see project stubs, which made CI pass vacuously
# (issue #2495). Local `bin/typecheck.sh` and CI's bin/ci/ci_mypy_guard.py both
# come through this script.
#
# Resolution order:
#   1. MYPY_CMD, when the caller sets it explicitly
#   2. the active virtualenv's `python -m mypy` (a venv without mypy is an error,
#      not a reason to leave the project environment for an isolated uvx run)
#   3. `python -m mypy` from the interpreter on PATH
#   4. a host `mypy`
#   5. `uvx mypy`, for a bare shell with no installed mypy
#
#   ./bin/mypy.sh                       # check graphistry/
#   ./bin/mypy.sh graphistry/compute    # narrow the target
#   MYPY_EXTRA_ARGS="--strict" ./bin/mypy.sh
#   MYPY_CONFIG_FILE=/path/to/mypy.ini ./bin/mypy.sh
#   ./bin/mypy.sh --version             # print the resolved mypy version

MYPY_CMD_ARR=()
if [ -n "${MYPY_CMD:-}" ]; then
    read -r -a MYPY_CMD_ARR <<< "$MYPY_CMD"
elif [ -n "${VIRTUAL_ENV:-}" ]; then
    VENV_PYTHON="${VIRTUAL_ENV}/bin/python"
    if [ ! -x "$VENV_PYTHON" ] && [ -x "${VIRTUAL_ENV}/Scripts/python.exe" ]; then
        VENV_PYTHON="${VIRTUAL_ENV}/Scripts/python.exe"
    fi
    if [ -x "$VENV_PYTHON" ] \
        && "$VENV_PYTHON" -m mypy --version >/dev/null 2>&1; then
        MYPY_CMD_ARR=("$VENV_PYTHON" -m mypy)
    else
        echo "bin/mypy.sh: active virtualenv ${VIRTUAL_ENV} has no mypy;" >&2
        echo "bin/mypy.sh: install the project's test extras, or deactivate to use the uvx fallback." >&2
        exit 1
    fi
elif command -v python >/dev/null 2>&1 \
    && python -m mypy --version >/dev/null 2>&1; then
    MYPY_CMD_ARR=(python -m mypy)
elif command -v mypy >/dev/null 2>&1; then
    MYPY_CMD_ARR=(mypy)
elif command -v uvx >/dev/null 2>&1; then
    echo "bin/mypy.sh: no project-environment mypy found; falling back to 'uvx mypy'." >&2
    echo "bin/mypy.sh: the isolated environment may not see project stubs; activate the project venv for a real check." >&2
    MYPY_CMD_ARR=(uvx mypy)
else
    echo "mypy not found. Activate the project venv, set MYPY_CMD, or install mypy/uvx." >&2
    exit 1
fi

# Ensure the resolved command exists rather than installing into the project
# environment (works in CI and avoids PEP 668). `uvx` fetches on demand.
if [ "${#MYPY_CMD_ARR[@]}" -eq 0 ] \
    || ! "${MYPY_CMD_ARR[@]}" --version >/dev/null 2>&1; then
    echo "mypy not found. Activate the project venv, set MYPY_CMD, or install mypy/uvx." >&2
    exit 1
fi

# `--version` answers about the tool, not the tree, so it takes no config or
# targets. The ratchet guard uses this to compare its baseline's mypy version.
if [ "$#" -eq 1 ] && [ "$1" = "--version" ]; then
    exec "${MYPY_CMD_ARR[@]}" --version
fi

MYPY_EXTRA_ARGS_ARR=()
if [ -n "${MYPY_EXTRA_ARGS:-}" ]; then
    read -r -a MYPY_EXTRA_ARGS_ARR <<< "$MYPY_EXTRA_ARGS"
fi

# Get the script directory and repo root
SCRIPT_DIR="$( cd "$( dirname -- "${BASH_SOURCE[0]}" )" && pwd )"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# Change to repo root
cd "$REPO_ROOT"

# Check if specific files were passed as arguments
if [ $# -eq 0 ]; then
    TARGET_ARGS=(graphistry)
else
    TARGET_ARGS=("$@")
fi
CONFIG_FILE="${MYPY_CONFIG_FILE:-mypy.ini}"
CONFIG_ARGS=(--config-file "$CONFIG_FILE")

echo "Running mypy..." >&2
echo "Checking: ${TARGET_ARGS[*]}" >&2

# Show mypy version on stderr so stdout stays machine-readable for the guard.
"${MYPY_CMD_ARR[@]}" --version >&2

# Run mypy with config file
CMD=( "${MYPY_CMD_ARR[@]}" )
if [ "${#MYPY_EXTRA_ARGS_ARR[@]}" -gt 0 ]; then
    CMD+=( "${MYPY_EXTRA_ARGS_ARR[@]}" )
fi
CMD+=( "${CONFIG_ARGS[@]}" )
CMD+=( "${TARGET_ARGS[@]}" )
"${CMD[@]}"

echo "Mypy check completed!" >&2
