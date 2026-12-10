#!/usr/bin/env bash
set -euo pipefail

# Generate hashed, cooldown-enforced lockfiles for all CI profiles × Python versions.
#
# Usage:
#   ./bin/generate-lockfiles.sh                    # 6-day cooldown (default)
#   COOLDOWN_DAYS=0 ./bin/generate-lockfiles.sh    # no cooldown (urgent patches)
#   PROFILES=test VERSIONS=3.12 ./bin/generate-lockfiles.sh
#   PROFILES=rtd VERSIONS=3.12 ./bin/generate-lockfiles.sh
#   PROFILES=spark VERSIONS=3.14 ./bin/generate-lockfiles.sh
#   FRESH=1 EXCLUDE_NEWER=2026-05-14T20:50:04Z PROFILES=rtd VERSIONS=3.12 ./bin/generate-lockfiles.sh
#
# Requires: uv >= 0.11

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_ROOT"

COOLDOWN_DAYS="${COOLDOWN_DAYS:-6}"
EXCLUDE_NEWER="${EXCLUDE_NEWER:-}"
OUTPUT_DIR="${OUTPUT_DIR:-requirements}"
FRESH="${FRESH:-0}"
[[ "$COOLDOWN_DAYS" =~ ^[0-9]+$ ]] || { echo "COOLDOWN_DAYS must be a non-negative integer" >&2; exit 2; }
[[ "$FRESH" == 0 || "$FRESH" == 1 ]] || { echo "FRESH must be 0 or 1" >&2; exit 2; }
if (( 10#$COOLDOWN_DAYS == 0 )); then unset UV_EXCLUDE_NEWER || true; fi
if [[ -n "$EXCLUDE_NEWER" ]]; then
    python3 - "$EXCLUDE_NEWER" <<'PY'
import datetime
import re
import sys

value = sys.argv[1]
if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z", value):
    raise SystemExit("EXCLUDE_NEWER must be YYYY-MM-DDTHH:MM:SSZ")
try:
    datetime.datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
except ValueError as exc:
    raise SystemExit(f"EXCLUDE_NEWER is not a valid UTC calendar timestamp: {exc}")
PY
fi
mkdir -p "$OUTPUT_DIR"

TMP_DIR="$(mktemp -d)"
ACTIVE_LOCK_BACKUP=""
ACTIVE_LOCK_TARGET=""
cleanup() {
    status=$?
    if [[ -n "$ACTIVE_LOCK_BACKUP" && -e "$ACTIVE_LOCK_BACKUP" ]]; then
        mv -f -- "$ACTIVE_LOCK_BACKUP" "$ACTIVE_LOCK_TARGET"
    fi
    rm -rf -- "$TMP_DIR"
    return "$status"
}
trap cleanup EXIT

# Python versions matching the CI matrix.
ALL_VERSIONS=(3.8 3.9 3.10 3.11 3.12 3.13 3.14)
if [[ -n "${VERSIONS:-}" ]]; then
    read -r -a VERSIONS <<< "$VERSIONS"
else
    VERSIONS=("${ALL_VERSIONS[@]}")
fi
((${#VERSIONS[@]} > 0)) || { echo "VERSIONS must contain at least one Python version" >&2; exit 2; }
for version in "${VERSIONS[@]}"; do
    [[ "$version" =~ ^[0-9]+\.[0-9]+$ ]] || {
        echo "VERSIONS entries must be numeric major.minor values: $version" >&2
        exit 2
    }
done

# Inline compatibility constraints live only in this private temporary directory.
printf '%s\n' 'pandas==2.2.3' > "$TMP_DIR/pandas-legacy.txt"
printf '%s\n' 'pandas==2.3.3' > "$TMP_DIR/pandas-rapids-aligned.txt"
printf '%s\n' 'pandas>=3.0.0' > "$TMP_DIR/pandas-latest.txt"
printf '%s\n' 'networkx==2.5' 'scipy==1.5.4' > "$TMP_DIR/networkx-lower.txt"
printf '%s\n' 'networkx<4' 'scipy<2' > "$TMP_DIR/networkx-upper.txt"
printf '%s\n' 'sentence-transformers<5.4.0' > "$TMP_DIR/sentence-transformers-compat.txt"
POLARS_FLOOR="$(python3 "$SCRIPT_DIR/ci/read_polars_floor.py" "$REPO_ROOT/setup.py")" || {
    echo "failed to read the declared Polars floor from setup.py" >&2
    exit 2
}
printf 'polars==%s\n' "$POLARS_FLOOR" > "$TMP_DIR/polars-floor.txt"

# Profile format: name:extras:min_python:max_python:extra_flags:source
PROFILE_DEFS=(
    "test:test:3.8:::"
    "test-core:test,build,bolt,igraph,networkx,gremlin,nodexl,jupyter:3.8:::"
    "test-compat:test,bolt,nodexl:3.8:::"
    "test-compat-legacy:test,bolt,nodexl:3.9:3.9:pandas-legacy:"
    "test-compat-rapids-aligned:test,bolt,nodexl:3.13:3.13:pandas-rapids:"
    "test-compat-latest:test,bolt,nodexl:3.14:3.14:pandas-latest:"
    "test-compat-gfql-legacy:test:3.9:3.9:pandas-legacy:"
    "test-compat-gfql-latest:test:3.14:3.14:pandas-latest:"
    "test-networkx-policy-lower-no-scipy:test,networkx:3.8:3.8:networkx-lower:"
    "test-networkx-policy-lower-scipy:test,networkx-scipy:3.8:3.8:networkx-lower:"
    "test-networkx-policy-upper-scipy:test,networkx-scipy:3.12:3.12:networkx-upper:"
    "test-polars:test,polars,igraph:3.9:::"
    "test-polars-floor:test,polars,igraph:3.12:3.12:polars-floor:"
    "test-cpu-graph-plugins::3.12:3.12::requirements/test-cpu-graph-plugins-py3.12.in"
    "test-graphviz:test,pygraphviz:3.8:::"
    "test-umap:test,testai,umap-learn:3.9::no-emit-torch:"
    "test-ai:test,testai,ai:3.9::no-emit-torch sentence-transformers-compat:"
    "docs:docs:3.10:::"
    "rtd:docs,pygraphviz:3.12:3.12::"
    "spark::3.14:3.14::requirements/spark-py3.14.in"
    "build:build:3.8:::"
    "tck:test,networkx:3.8:::"
)
if [[ -n "${PROFILES:-}" ]]; then
    read -r -a PROFILES <<< "$PROFILES"
else
    PROFILES=()
    for profile_def in "${PROFILE_DEFS[@]}"; do
        PROFILES+=("${profile_def%%:*}")
    done
fi
((${#PROFILES[@]} > 0)) || { echo "PROFILES must contain at least one profile" >&2; exit 2; }

EXCLUDE_ARGS=()
if [[ -n "$EXCLUDE_NEWER" ]]; then
    EXCLUDE_ARGS=(--exclude-newer "$EXCLUDE_NEWER")
    echo "Cooldown: PINNED (exclude after ${EXCLUDE_NEWER})"
elif (( 10#$COOLDOWN_DAYS > 0 )); then
    if date -v -1d >/dev/null 2>&1; then
        EXCLUDE_DATE="$(date -u -v "-${COOLDOWN_DAYS}d" +%Y-%m-%dT%H:%M:%SZ)"
    else
        EXCLUDE_DATE="$(date -u -d "${COOLDOWN_DAYS} days ago" +%Y-%m-%dT%H:%M:%SZ)"
    fi
    EXCLUDE_ARGS=(--exclude-newer "$EXCLUDE_DATE")
    echo "Cooldown: ${COOLDOWN_DAYS}d (exclude after ${EXCLUDE_DATE})"
else
    unset UV_EXCLUDE_NEWER || true
    echo "Cooldown: DISABLED"
fi

echo "Versions: ${VERSIONS[*]}"
echo "Profiles: ${PROFILES[*]}"
echo "=== Generating lockfiles ==="

for profile_def in "${PROFILE_DEFS[@]}"; do
    IFS=: read -r name extras min_python max_python extra_flags source <<< "$profile_def"
    source="${source:-setup.py}"
    selected=false
    for requested_profile in "${PROFILES[@]}"; do
        if [[ "$requested_profile" == "$name" ]]; then selected=true; break; fi
    done
    [[ "$selected" == true ]] || continue

    EXTRAS_ARGS=()
    if [[ "$source" == setup.py && -n "$extras" ]]; then
        IFS=, read -r -a extra_list <<< "$extras"
        for extra in "${extra_list[@]}"; do EXTRAS_ARGS+=(--extra "$extra"); done
    fi
    EXTRA_FLAGS=()
    if [[ -n "$extra_flags" ]]; then
        read -r -a flag_codes <<< "$extra_flags"
        for flag_code in "${flag_codes[@]}"; do
            case "$flag_code" in
                pandas-legacy) EXTRA_FLAGS+=(--constraint "$TMP_DIR/pandas-legacy.txt") ;;
                pandas-rapids) EXTRA_FLAGS+=(--constraint "$TMP_DIR/pandas-rapids-aligned.txt") ;;
                pandas-latest) EXTRA_FLAGS+=(--constraint "$TMP_DIR/pandas-latest.txt") ;;
                networkx-lower) EXTRA_FLAGS+=(--constraint "$TMP_DIR/networkx-lower.txt") ;;
                networkx-upper) EXTRA_FLAGS+=(--constraint "$TMP_DIR/networkx-upper.txt") ;;
                sentence-transformers-compat) EXTRA_FLAGS+=(--constraint "$TMP_DIR/sentence-transformers-compat.txt") ;;
                polars-floor) EXTRA_FLAGS+=(--override "$TMP_DIR/polars-floor.txt") ;;
                no-emit-torch) EXTRA_FLAGS+=(--no-emit-package torch) ;;
                *) echo "unknown extra flag code for ${name}: ${flag_code}" >&2; exit 2 ;;
            esac
        done
    fi

    for ver in "${VERSIONS[@]}"; do
        if [[ -n "$min_python" ]] && ! python3 - "$ver" "$min_python" <<'PY'
import sys
version = tuple(map(int, sys.argv[1].split('.')))
minimum = tuple(map(int, sys.argv[2].split('.')))
raise SystemExit(0 if version >= minimum else 1)
PY
        then
            echo "--- SKIP ${name}-py${ver} (requires >=${min_python}) ---"
            continue
        fi
        if [[ -n "$max_python" ]] && ! python3 - "$ver" "$max_python" <<'PY'
import sys
version = tuple(map(int, sys.argv[1].split('.')))
maximum = tuple(map(int, sys.argv[2].split('.')))
raise SystemExit(0 if version <= maximum else 1)
PY
        then
            echo "--- SKIP ${name}-py${ver} (requires <=${max_python}) ---"
            continue
        fi

        output_lock="${OUTPUT_DIR}/${name}-py${ver}.lock"
        echo "--- ${name}-py${ver}.lock ---"
        if [[ "$FRESH" == 1 && -f "$output_lock" ]]; then
            backup_path="$(mktemp "${TMP_DIR}/lock-backup.XXXXXX")"
            rm -f -- "$backup_path"
            if ! cp -p -- "$output_lock" "$backup_path"; then
                rm -f -- "$backup_path"
                echo "failed to back up $output_lock" >&2
                exit 1
            fi
            ACTIVE_LOCK_BACKUP="$backup_path"
            ACTIVE_LOCK_TARGET="$output_lock"
            rm -f -- "$output_lock"
        fi
        if uv pip compile "$source" ${EXTRAS_ARGS[@]+"${EXTRAS_ARGS[@]}"} \
            --python-version "$ver" \
            --generate-hashes \
            ${EXCLUDE_ARGS[@]+"${EXCLUDE_ARGS[@]}"} \
            ${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"} \
            -o "$output_lock"; then
            if [[ -n "$ACTIVE_LOCK_BACKUP" ]]; then
                rm -f -- "$ACTIVE_LOCK_BACKUP"
                ACTIVE_LOCK_BACKUP=""
                ACTIVE_LOCK_TARGET=""
            fi
        else
            status=$?
            if [[ -n "$ACTIVE_LOCK_BACKUP" && -e "$ACTIVE_LOCK_BACKUP" ]]; then
                mv -f -- "$ACTIVE_LOCK_BACKUP" "$ACTIVE_LOCK_TARGET"
                ACTIVE_LOCK_BACKUP=""
                ACTIVE_LOCK_TARGET=""
            fi
            exit "$status"
        fi
    done
done

echo "=== Done ==="
find "$OUTPUT_DIR" -maxdepth 1 -type f -name '*.lock' -print | wc -l
echo "lockfiles generated"
