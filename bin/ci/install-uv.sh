#!/usr/bin/env bash
set -euo pipefail

# Install the pinned uv version from repo-root .uv-version.
# Usage: ./bin/ci/install-uv.sh [python-executable]

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
UV_VERSION="$(tr -d '[:space:]' < "${REPO_ROOT}/.uv-version")"

if [[ ! "${UV_VERSION}" =~ ^[0-9]+\.[0-9]+\.[0-9]+([a-zA-Z0-9._-]*)?$ ]]; then
  echo "Invalid .uv-version: ${UV_VERSION}" >&2
  exit 1
fi

PY_BIN="${1:-python}"
exec "${PY_BIN}" -m pip install --disable-pip-version-check --no-cache-dir --no-deps "uv==${UV_VERSION}"
