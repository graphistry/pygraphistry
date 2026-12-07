#!/bin/bash
set -euo pipefail

# Refresh the committed lockfiles under requirements/ with one shared cooldown cutoff.
# Used by .github/workflows/refresh-lockfiles.yml (monthly) and runnable locally.
#
# Usage:
#   ./bin/refresh-lockfiles.sh                  # bump spark .in pins, regenerate spark + rtd lockfiles (6-day cooldown)
#   BUMP_PINS=0 ./bin/refresh-lockfiles.sh      # keep requirements/spark-py3.14.in pins, regenerate lockfiles only
#   COOLDOWN_DAYS=10 ./bin/refresh-lockfiles.sh # stricter cooldown
#   EXCLUDE_NEWER=2026-11-30T00:00:00Z ./bin/refresh-lockfiles.sh  # explicit cutoff
#
# Requires: uv (CI installs the hashed pin in requirements/uv.lock, the same uv as check-spark-lockfile / check-rtd-lockfile), python3, git

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_ROOT"

for cmd in git uv python3; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo "Required command not found in PATH: ${cmd}" >&2
        exit 1
    fi
done

COOLDOWN_DAYS="${COOLDOWN_DAYS:-6}"
BUMP_PINS="${BUMP_PINS:-1}"
EXCLUDE_NEWER="${EXCLUDE_NEWER:-}"
SPARK_IN="requirements/spark-py3.14.in"

if ! [[ "$COOLDOWN_DAYS" =~ ^[0-9]+$ ]]; then
    echo "COOLDOWN_DAYS must be a non-negative integer, got: ${COOLDOWN_DAYS}" >&2
    exit 1
fi
if [[ "$BUMP_PINS" != "0" && "$BUMP_PINS" != "1" ]]; then
    echo "BUMP_PINS must be 0 or 1, got: ${BUMP_PINS}" >&2
    exit 1
fi
if [ -n "$EXCLUDE_NEWER" ]; then
    if ! [[ "$EXCLUDE_NEWER" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$ ]] \
        || ! python3 -c 'from datetime import datetime; import sys; datetime.strptime(sys.argv[1], "%Y-%m-%dT%H:%M:%SZ")' "$EXCLUDE_NEWER" 2>/dev/null; then
        echo "EXCLUDE_NEWER must be a valid ISO-8601 UTC timestamp like 2026-11-30T00:00:00Z, got: ${EXCLUDE_NEWER}" >&2
        exit 1
    fi
fi

# Always pin an explicit cutoff: check-*-lockfile jobs read --exclude-newer back from the lockfile header.
if [ -z "$EXCLUDE_NEWER" ]; then
    if date -v -1d >/dev/null 2>&1; then
        EXCLUDE_NEWER=$(date -u -v "-${COOLDOWN_DAYS}d" +%Y-%m-%dT%H:%M:%SZ)
    else
        EXCLUDE_NEWER=$(date -u -d "${COOLDOWN_DAYS} days ago" +%Y-%m-%dT%H:%M:%SZ)
    fi
fi
echo "Refreshing lockfiles with --exclude-newer ${EXCLUDE_NEWER}"

if [ "$BUMP_PINS" = "1" ]; then
    tmp_dir=$(mktemp -d)
    trap 'rm -rf -- "${tmp_dir:-}"' EXIT

    # Resolve direct pins unpinned while honoring setup.py core_requires bounds (e.g., lark >= 1.1, < 2).
    sed -E 's/^([A-Za-z0-9._-]+)==[^[:space:]#;]+/\1/' "$SPARK_IN" > "${tmp_dir}/spark-unpinned.in"
    uv pip compile "${tmp_dir}/spark-unpinned.in" setup.py \
        --python-version 3.14 \
        --exclude-newer "$EXCLUDE_NEWER" \
        --no-header \
        --no-annotate \
        --quiet \
        -o "${tmp_dir}/spark-resolved.txt"

    python3 - "$SPARK_IN" "${tmp_dir}/spark-resolved.txt" <<'PY'
import re
import sys

in_path, resolved_path = sys.argv[1], sys.argv[2]
pin_re = re.compile(r"^([A-Za-z0-9._-]+)==([^\s#;]+)(.*)$")


def canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


resolved = {}
with open(resolved_path, encoding="utf-8") as f:
    for line in f:
        m = pin_re.match(line.strip())
        if m:
            resolved[canonical(m.group(1))] = m.group(2)

out_lines = []
changes = []
with open(in_path, encoding="utf-8") as f:
    for line in f:
        stripped = line.rstrip("\r\n")
        m = pin_re.match(stripped)
        if m:
            name, old, rest = m.groups()
            new = resolved.get(canonical(name))
            if new is None:
                sys.exit(f"{name} is pinned in {in_path} but missing from the resolved set")
            if new != old:
                changes.append(f"{name}: {old} -> {new}")
                stripped = f"{name}=={new}{rest}"
        out_lines.append(stripped + "\n")

with open(in_path, "w", encoding="utf-8", newline="\n") as f:
    f.writelines(out_lines)

print("Direct pin updates in " + in_path + ":")
print("\n".join("  " + c for c in changes) if changes else "  (none)")
PY
fi

EXCLUDE_NEWER="$EXCLUDE_NEWER" PROFILES=spark VERSIONS=3.14 ./bin/generate-lockfiles.sh
EXCLUDE_NEWER="$EXCLUDE_NEWER" PROFILES=rtd VERSIONS=3.12 ./bin/generate-lockfiles.sh

# A new cutoff alone rewrites the header line; keep the committed lockfile when nothing else changed.
for lock in requirements/spark-py3.14.lock requirements/rtd-py3.12.lock; do
    if git diff --quiet -- "$lock"; then
        continue
    fi
    dependency_changes=$(git diff -U0 -- "$lock" | grep -E '^[+-]' | grep -vE '^(\+\+\+|---) ' | grep -vE '^[+-]#    uv pip compile ' || true)
    if [ -z "$dependency_changes" ]; then
        echo "No dependency changes in ${lock} (only the --exclude-newer header); keeping the committed file"
        git checkout -- "$lock"
    fi
done

git --no-pager diff --stat -- requirements/ || true
