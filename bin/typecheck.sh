#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$( cd "$( dirname -- "${BASH_SOURCE[0]}" )" && pwd )"
python_bin="${PYTHON_BIN:-${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}}"
if [[ -z "$python_bin" ]]; then
    if command -v python >/dev/null 2>&1; then
        python_bin="$(command -v python)"
    elif command -v python3 >/dev/null 2>&1; then
        python_bin="$(command -v python3)"
    else
        echo "No project Python found. Activate the project environment or set PYTHON_BIN." >&2
        exit 1
    fi
fi
if [[ ! -x "$python_bin" ]]; then
    echo "Project Python is not executable: $python_bin" >&2
    exit 1
fi
if [[ "$#" -gt 0 ]]; then
    MYPY_PYTHON="$python_bin" "$SCRIPT_DIR/mypy.sh" "$@"
    exit
fi
exec "$python_bin" "$SCRIPT_DIR/ci/ci_mypy_guard.py"
