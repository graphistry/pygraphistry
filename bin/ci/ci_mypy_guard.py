#!/usr/bin/env python3
"""CI ratchet for mypy, run against the interpreter CI installed the lockfile into.

`bin/typecheck.sh` deliberately prefers `uvx mypy` so a developer with no project
venv gets a zero-install check. That convenience is wrong for CI: `uvx` runs mypy
in an isolated ephemeral environment, so the venv's NumPy, pandas and
`pandas-stubs` are invisible, `ignore_missing_imports` in `mypy.ini` turns every
external symbol into `Any`, and the gate passes vacuously (issue #2495).

This guard is the CI counterpart. It runs `sys.executable -m mypy`, i.e. the mypy
from the activated project environment, and holds the result to a per-file,
per-Python-version ratchet in `bin/ci/ci_mypy_baseline.json`. Existing errors are
grandfathered; a file may not gain errors relative to its budget, and a file
absent from the baseline must have none. The baseline covers every cell in the
`python-lint-types` matrix because the lockfile pins a different mypy and stub
set per Python version.

  ./bin/ci/ci_mypy_guard.py                    # check (this is what CI runs)
  ./bin/ci/ci_mypy_guard.py --report           # current totals, always exit 0
  ./bin/ci/ci_mypy_guard.py --update-baseline  # relock after a dependency or
                                               # intentional-debt change; explain
                                               # the delta in the PR description

The ratchet is per file on purpose: moved code is new code. A count that carries
across files would let a refactor hide a fresh error behind debt it deleted
elsewhere.

This gate reads installed stubs, so it is CI-only and keyed by Python version.
Use `./bin/typecheck.sh` for the fast local feedback loop.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_BASELINE = os.path.join(REPO_ROOT, "bin", "ci", "ci_mypy_baseline.json")
MYPY_TARGET = "graphistry"
CONFIG_FILE = "mypy.ini"

#: Fraction of the baseline's checked-file count a run may drop to before it is
#: treated as a collapsed gate rather than a smaller tree. Deleting a tenth of
#: the package in one PR is rare enough to warrant an explicit baseline update.
SCOPE_FLOOR = 0.9

Counts = Dict[str, int]


def rel(path: str) -> str:
    return os.path.relpath(path, REPO_ROOT).replace(os.sep, "/")


def python_key() -> str:
    return "%d.%d" % sys.version_info[:2]


def mypy_version() -> str:
    proc = subprocess.run(
        [sys.executable, "-m", "mypy", "--version"],
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
    )
    text = (proc.stdout or "").strip()
    if proc.returncode != 0 or not text:
        raise SystemExit("ci_mypy_guard: could not read mypy version (exit %d)" % proc.returncode)
    match = re.search(r"\bmypy ([0-9][^ ]*)", text)
    return match.group(1) if match else text.splitlines()[0]


def source_scope() -> int:
    """Count the files mypy.ini asks mypy to check.

    `mypy --output json` drops the "checked N source files" summary, so the
    scope is measured from the tree with the same exclusions mypy.ini declares.
    Recording it stops a widened `exclude` from reading as a clean improvement.
    """
    root = os.path.join(REPO_ROOT, "graphistry")
    tests = os.path.join(root, "tests")
    count = 0
    for dirpath, dirnames, filenames in os.walk(root):
        if dirpath == tests or dirpath.startswith(tests + os.sep):
            dirnames[:] = []
            continue
        for filename in filenames:
            if not filename.endswith(".py"):
                continue
            if any(part in filename for part in ("graph_vector_pb2", "versioneer", "_version")):
                continue
            count += 1
    return count


def run_mypy() -> Counts:
    """Run the project-environment mypy and return errors per source file."""
    proc = subprocess.run(
        [
            sys.executable,
            "-m", "mypy",
            "--config-file", CONFIG_FILE,
            "--no-incremental",
            "--output", "json",
            MYPY_TARGET,
        ],
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
    )
    # mypy exits 1 whenever it reports anything, which is the normal state of a
    # ratcheted tree. Exit 2 is a usage/config/internal error and must not be
    # mistaken for "no errors".
    if proc.returncode not in (0, 1):
        raise SystemExit(
            "ci_mypy_guard: mypy failed to run (exit %d):\n%s"
            % (proc.returncode, (proc.stderr or "").strip())
        )

    counts: Counts = {}
    for line in (proc.stdout or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            diagnostic = json.loads(line)
        except ValueError:
            continue
        # `--output json` also emits notes ("... defined here"). Only errors are
        # debt; counting notes would double the baseline and hide the real total.
        if diagnostic.get("severity") != "error":
            continue
        path = rel(diagnostic["file"])
        counts[path] = counts.get(path, 0) + 1

    return counts


def load_baseline(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def baseline_versions(path: str) -> dict:
    return dict(load_baseline(path).get("versions", {}))


def write_baseline(
    path: str,
    version: str,
    counts: Counts,
    files_checked: int,
    version_of_mypy: str,
) -> None:
    payload = load_baseline(path)
    payload.setdefault(
        "_comment",
        (
            "Per-file mypy ratchet for bin/ci/ci_mypy_guard.py, one entry per Python "
            "version in the python-lint-types matrix. Generated from the `test` "
            "lockfile profile produced by bin/generate-lockfiles.sh. Counts may "
            "shrink, never grow; a file absent here must have zero findings. "
            "Regenerate the entry for one Python version with "
            "`python bin/ci/ci_mypy_guard.py --update-baseline` from its CI "
            "environment and explain the delta in the PR description."
        ),
    )
    payload.setdefault("versions", {})[version] = {
        "mypy_version": version_of_mypy,
        "files_checked": files_checked,
        "errors": dict(sorted(counts.items())),
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=False)
        handle.write("\n")


def print_summary(version: str, current: Counts, allowed: Counts) -> None:
    print("mypy ratchet, Python %s" % version)
    print("  current:  %4d error(s) in %2d file(s)" % (sum(current.values()), len(current)))
    print("  baseline: %4d error(s) in %2d file(s)" % (sum(allowed.values()), len(allowed)))
    for path in sorted(set(current) | set(allowed), key=lambda p: (-current.get(p, 0), p)):
        delta = current.get(path, 0) - allowed.get(path, 0)
        if delta:
            print("    %+4d %s" % (delta, path))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--baseline", default=DEFAULT_BASELINE)
    parser.add_argument("--update-baseline", action="store_true")
    parser.add_argument("--report", action="store_true", help="print totals, always exit 0")
    parser.add_argument("--strict", action="store_true",
                        help="also fail when the baseline is looser than reality")
    parser.add_argument("--from-json", dest="from_json", default=None,
                        help="read saved `mypy --output json` lines instead of running mypy")
    parser.add_argument("--python-version", default=None,
                        help="baseline key to use (default: the running interpreter)")
    parser.add_argument("--files-checked", type=int, default=0,
                        help="checked-file count to pair with --from-json")
    parser.add_argument("--mypy-version", default=None,
                        help="mypy version to record with --update-baseline")
    args = parser.parse_args(argv)

    version = args.python_version or python_key()
    if args.from_json:
        with open(args.from_json, "r", encoding="utf-8") as handle:
            diagnostics = [json.loads(line) for line in handle if line.strip()]
        counts: Counts = {}
        for diagnostic in diagnostics:
            if diagnostic.get("severity") != "error":
                continue
            path = rel(diagnostic["file"])
            counts[path] = counts.get(path, 0) + 1
        files_checked = args.files_checked
        version_of_mypy = args.mypy_version or "unknown"
    else:
        counts = run_mypy()
        files_checked = args.files_checked or source_scope()
        version_of_mypy = args.mypy_version or mypy_version()

    if args.update_baseline:
        write_baseline(args.baseline, version, counts, files_checked, version_of_mypy)
        print("wrote %s: Python %s, mypy %s, %d error(s) in %d file(s), %d file(s) checked"
              % (rel(args.baseline), version, version_of_mypy, sum(counts.values()),
                 len(counts), files_checked))
        return 0

    versions = baseline_versions(args.baseline)
    entry = versions.get(version)

    if args.report:
        allowed = dict((entry or {}).get("errors", {}))
        print_summary(version, counts, allowed)
        if entry is None:
            print("  (no baseline for this Python version)")
        return 0

    if entry is None:
        print("mypy ratchet FAILED - no baseline for Python %s in %s."
              % (version, rel(args.baseline)))
        print("Run the guard from that Python's CI environment with --update-baseline,")
        print("then explain the added baseline in the PR description.")
        return 1

    allowed = dict(entry.get("errors", {}))
    expected_scope = int(entry.get("files_checked", 0))
    if expected_scope and files_checked < expected_scope * SCOPE_FLOOR:
        print("mypy ratchet FAILED - mypy checked %d source file(s); the Python %s "
              "baseline was built over %d." % (files_checked, version, expected_scope))
        print("That is a collapsed gate, not an improvement: check mypy.ini's exclude")
        print("and the graphistry/ tree. If the scope change is intended, rerun")
        print("--update-baseline and say why in the PR description.")
        return 1

    regressions: List[str] = []
    slack: List[str] = []
    for path in sorted(set(counts) | set(allowed)):
        current = counts.get(path, 0)
        budget = allowed.get(path, 0)
        if current > budget:
            regressions.append("%s: %d error(s), baseline %d (+%d)"
                               % (path, current, budget, current - budget))
        elif current < budget:
            slack.append("%s: %d error(s), baseline %d (-%d)"
                         % (path, current, budget, budget - current))

    if regressions:
        print("mypy ratchet FAILED - Python %s grew %d new error(s):"
              % (version, sum((counts.get(p, 0) - allowed.get(p, 0)) for p in counts)))
        for line in regressions:
            print("  " + line)
        print("Fix the typing, or if the debt is accepted, rerun --update-baseline")
        print("and explain why in the PR description.")
        return 1

    if args.strict and slack:
        print("mypy ratchet FAILED (--strict) - the baseline is looser than reality:")
        for line in slack:
            print("  " + line)
        print("Rerun --update-baseline so the ratchet can only shrink.")
        return 1

    print("mypy ratchet passed: Python %s, %d error(s) in %d file(s) within the baseline"
          % (version, sum(counts.values()), len(counts)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
