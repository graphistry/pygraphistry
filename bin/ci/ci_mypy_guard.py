#!/usr/bin/env python3
"""CI ratchet for mypy, run through the same project-environment entrypoint as local checks.

`bin/typecheck.sh` (and the `bin/mypy.sh` runner it delegates to) prefers the
mypy from the active project virtualenv and only falls back to `uvx` in a bare
shell with no project mypy. `uvx` runs mypy in an isolated ephemeral environment,
so the venv's NumPy, pandas and `pandas-stubs` are invisible,
`ignore_missing_imports` in `mypy.ini` turns every external symbol into `Any`,
and a plain type check passes vacuously (issue #2495). Running the same runner
here keeps CI and local results identical.

This guard wraps that runner with a per-file, per-Python-version ratchet in
`bin/ci/ci_mypy_baseline.json`. Existing errors are grandfathered; a file may not
gain errors relative to its budget, and a file absent from the baseline must have
none. The baseline covers every cell in the `python-lint-types` matrix because the
lockfile pins a different mypy and stub set per Python version.

The gate fails closed. A mypy crash, non-JSON or truncated output, exit 1 with no
parsed errors, a baseline with invalid/falsey scope, or a run that sees materially
fewer source files than the baseline is a failure, never a clean improvement. On a
regression the actual `file:line: message` diagnostics are printed, along with the
running and baseline mypy versions (the `test-py*.lock` files refresh weekly).

  ./bin/ci/ci_mypy_guard.py                    # check (this is what CI runs)
  ./bin/ci/ci_mypy_guard.py --report           # current totals, always exit 0
  ./bin/ci/ci_mypy_guard.py --update-baseline  # relock after a dependency or
                                               # intentional-debt change; explain
                                               # the delta in the PR description

The ratchet is per file on purpose: moved code is new code. A count that carries
across files would let a refactor hide a fresh error behind debt it deleted
elsewhere.

This gate reads installed stubs, so it is CI-only and keyed by Python version.
Use `./bin/typecheck.sh` for the fast local feedback loop; it resolves mypy the
same way.
"""

from __future__ import annotations

import argparse
import configparser
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_BASELINE = os.path.join(REPO_ROOT, "bin", "ci", "ci_mypy_baseline.json")
DEFAULT_CONFIG = os.path.join(REPO_ROOT, "mypy.ini")
DEFAULT_TARGET = "graphistry"
TYPECHECK_SH = os.path.join(REPO_ROOT, "bin", "typecheck.sh")

#: Fraction of the baseline's checked-file count a run may drop to before it is
#: treated as a collapsed gate rather than a smaller tree. Deleting a tenth of
#: the package in one PR is rare enough to warrant an explicit baseline update.
SCOPE_FLOOR = 0.9

#: mypy's own source walker counts these extensions and skips these directory
#: names plus dot-prefixed entries. Keep the scope count aligned with it.
PY_EXTENSIONS = (".py", ".pyi")
SKIPPED_DIRS = ("__pycache__", "site-packages", "node_modules")

Counts = Dict[str, int]


class GuardError(Exception):
    """A condition that must fail the gate rather than read as a clean result."""


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    message: str


def rel(path: str) -> str:
    """Report paths relative to the repository root, with forward slashes.

    mypy runs with `cwd=REPO_ROOT`, so its JSON `file` field is usually already
    relative; an absolute target (used by the end-to-end test) is made relative
    too. Either way the diagnostic stays clickable from the repo root.
    """
    if not os.path.isabs(path):
        path = os.path.join(REPO_ROOT, path)
    return os.path.relpath(path, REPO_ROOT).replace(os.sep, "/")


def repo_path(path: str) -> str:
    """Resolve a user-supplied path against the repository root, not the caller's cwd."""
    if os.path.isabs(path):
        return os.path.normpath(path)
    return os.path.normpath(os.path.join(REPO_ROOT, path))


def python_key() -> str:
    return "%d.%d" % sys.version_info[:2]


def runner_env() -> Dict[str, str]:
    """Environment for the shell runner.

    When the guard itself runs from a virtualenv (CI activates one; a developer
    may call `.venv/bin/python bin/ci/ci_mypy_guard.py` directly), tell
    `bin/mypy.sh` about it so the same project mypy is used even without an
    activated shell. The runner still owns resolution.
    """
    env = dict(os.environ)
    if sys.prefix != getattr(sys, "base_prefix", sys.prefix):
        env.setdefault("VIRTUAL_ENV", sys.prefix)
    return env


def run_typecheck(args: Sequence[str], env: Optional[Dict[str, str]] = None) -> subprocess.CompletedProcess:
    """Run the shared local/CI mypy entrypoint and capture its streams.

    `bin/typecheck.sh` is deliberately the only path to mypy: it delegates to
    `bin/mypy.sh`, which resolves the active project venv before falling back to
    `uvx`. Calling `sys.executable -m mypy` here instead would recreate the
    parallel runner this guard exists to avoid.
    """
    try:
        return subprocess.run(
            [TYPECHECK_SH] + list(args),
            cwd=REPO_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
        )
    except OSError as exc:
        raise GuardError("could not execute %s: %s" % (rel(TYPECHECK_SH), exc))


def mypy_version() -> str:
    proc = run_typecheck(["--version"], env=runner_env())
    text = (proc.stdout or "").strip()
    if proc.returncode != 0 or not text:
        raise GuardError(
            "could not read the project mypy version (exit %d):\n%s"
            % (proc.returncode, (proc.stderr or "").strip())
        )
    match = re.search(r"\bmypy ([0-9][^ ]*)", text)
    return match.group(1) if match else text.splitlines()[0]


def parse_diagnostics(
    text: str,
    returncode: Optional[int] = None,
    stderr: str = "",
) -> Tuple[Counts, List[Finding]]:
    """Parse `mypy --output json` output, failing closed on anything unexpected.

    Empty output with exit 0 is the only clean zero-error result. Exit 1 with no
    parsed errors means the diagnostics were swallowed (bad `--output`, a
    truncated stream, a wrapper that failed); treating that as "no errors" is the
    silent pass this gate exists to prevent.
    """
    counts: Counts = {}
    findings: List[Finding] = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        try:
            diagnostic = json.loads(line)
        except ValueError as exc:
            raise GuardError(
                "mypy produced a non-JSON line %d (%s); output is not "
                "`mypy --output json` or was truncated:\n%s"
                % (lineno, exc, line)
            )
        if not isinstance(diagnostic, dict):
            raise GuardError(
                "mypy line %d is valid JSON but not a diagnostic object: %r" % (lineno, diagnostic)
            )
        severity = diagnostic.get("severity")
        if severity not in ("error", "note"):
            raise GuardError(
                "mypy line %d has an unexpected severity %r; refusing to ignore it"
                % (lineno, severity)
            )
        # `--output json` also emits notes ("... defined here"). Only errors are
        # debt; counting notes would double the baseline and hide the real total.
        if severity != "error":
            continue
        path = diagnostic.get("file")
        line_no = diagnostic.get("line")
        message = diagnostic.get("message")
        if not isinstance(path, str) or not path:
            raise GuardError("mypy error on line %d has no file path: %r" % (lineno, diagnostic))
        if isinstance(line_no, bool) or not isinstance(line_no, int) or line_no < 0:
            raise GuardError("mypy error in %s has invalid line %r" % (path, line_no))
        if not isinstance(message, str):
            raise GuardError("mypy error in %s has invalid message %r" % (path, message))

        finding_path = rel(path)
        counts[finding_path] = counts.get(finding_path, 0) + 1
        findings.append(Finding(finding_path, line_no, message))

    if returncode is not None:
        if "Traceback (most recent call last)" in stderr or "INTERNAL ERROR" in stderr:
            raise GuardError(
                "mypy crashed (exit %d) despite returning diagnostics:\n%s"
                % (returncode, stderr.strip())
            )
        if returncode not in (0, 1):
            raise GuardError(
                "mypy failed to run (exit %d):\n%s"
                % (returncode, (stderr or "").strip())
            )
        if returncode == 1 and not findings:
            raise GuardError(
                "mypy exited 1 but no error diagnostics were parsed; refusing to "
                "read that as a clean tree.\nstdout:\n%s\nstderr:\n%s"
                % ((text or "").strip(), (stderr or "").strip())
            )
        if returncode == 0 and findings:
            raise GuardError(
                "mypy exited 0 but %d error diagnostic(s) were parsed; that is an "
                "inconsistent result, not a pass" % len(findings)
            )

    return counts, findings


def run_mypy(config_path: str, target: str) -> Tuple[Counts, List[Finding]]:
    """Run the project-environment mypy and return its errors and diagnostics."""
    env = runner_env()
    # The ratchet controls the output format and target; a developer's
    # MYPY_EXTRA_ARGS must not change what CI measures.
    env.pop("MYPY_EXTRA_ARGS", None)
    env["MYPY_CONFIG_FILE"] = repo_path(config_path)
    proc = run_typecheck(
        ["--no-incremental", "--output", "json", target],
        env=env,
    )
    return parse_diagnostics(proc.stdout or "", proc.returncode, proc.stderr or "")


def config_exclude(config_path: str) -> str:
    """Read `exclude` from the mypy config the runner will use.

    Deriving scope from mypy.ini rather than a second hardcoded exclusion list is
    what makes a widened `exclude` show up as a scope collapse.
    """
    parser = configparser.ConfigParser(interpolation=None)
    try:
        read = parser.read(repo_path(config_path))
    except configparser.Error as exc:
        raise GuardError("cannot parse mypy config %s: %s" % (rel(config_path), exc))
    if not read:
        raise GuardError("cannot read mypy config %s" % rel(config_path))
    if not parser.has_section("mypy"):
        raise GuardError("mypy config %s has no [mypy] section" % rel(config_path))
    return parser.get("mypy", "exclude", fallback="").strip()


def is_excluded(path: str, pattern: str) -> bool:
    """Match a path the way mypy's `matches_exclude` does.

    mypy searches the pattern against the cwd-relative POSIX path, appending `/`
    for directories. Relative paths are resolved from the repository root because
    `bin/mypy.sh` runs mypy there.
    """
    if not pattern:
        return False
    if not os.path.isabs(path):
        path = os.path.join(REPO_ROOT, path)
    relative = os.path.relpath(path, REPO_ROOT).replace(os.sep, "/")
    if os.path.isdir(path):
        relative += "/"
    try:
        return re.search(pattern, relative) is not None
    except re.error as exc:
        raise GuardError("mypy.ini exclude %r is not a valid regex: %s" % (pattern, exc))


def source_scope(config_path: str, targets: Sequence[str]) -> int:
    """Count the files mypy.ini asks mypy to check, excluding its own patterns.

    `mypy --output json` drops the "checked N source files" summary, so the scope
    is measured from the tree. The exclusion comes from mypy.ini, not a duplicate
    list in this file, so widening the config is what changes the count.
    """
    pattern = config_exclude(config_path)
    count = 0
    for target in targets:
        path = repo_path(target)
        # An explicitly named file is checked even when it matches `exclude`:
        # mypy only applies the pattern while walking directories.
        if os.path.isfile(path):
            if path.endswith(PY_EXTENSIONS):
                count += 1
            continue
        if not os.path.isdir(path):
            raise GuardError("mypy target %s does not exist" % rel(path))
        for dirpath, dirnames, filenames in os.walk(path):
            kept = []
            for dirname in sorted(dirnames):
                if dirname in SKIPPED_DIRS or dirname.startswith("."):
                    continue
                if is_excluded(os.path.join(dirpath, dirname), pattern):
                    continue
                kept.append(dirname)
            dirnames[:] = kept

            seen = set()
            for filename in sorted(filenames):
                if filename in SKIPPED_DIRS or filename.startswith("."):
                    continue
                stem, suffix = os.path.splitext(filename)
                if suffix not in PY_EXTENSIONS or stem in seen:
                    continue
                if is_excluded(os.path.join(dirpath, filename), pattern):
                    continue
                seen.add(stem)
                count += 1
    return count


def _validate_budget(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise GuardError("%s must be a non-negative integer, got %r" % (where, value))
    if value < 0:
        raise GuardError("%s must be a non-negative integer, got %r" % (where, value))
    return value


def _validate_files_checked(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise GuardError("%s must be a positive integer, got %r" % (where, value))
    if value <= 0:
        raise GuardError("%s must be a positive integer, got %r" % (where, value))
    return value


def validate_baseline(payload: object) -> dict:
    """Reject a baseline whose types could turn the ratchet into a no-op.

    Python's `True` is an `int`, so a JSON boolean budget must be rejected
    explicitly; otherwise `current > budget` compares against 1 and a negative or
    falsey `files_checked` would disable the scope floor.
    """
    if not isinstance(payload, dict):
        raise GuardError("baseline must be a JSON object, got %r" % type(payload).__name__)
    versions = payload.get("versions", {})
    if not isinstance(versions, dict):
        raise GuardError("baseline 'versions' must be an object, got %r" % type(versions).__name__)
    for version, entry in versions.items():
        if not isinstance(version, str) or not version:
            raise GuardError("baseline version keys must be non-empty strings, got %r" % (version,))
        where = "baseline versions[%r]" % version
        if not isinstance(entry, dict):
            raise GuardError("%s must be an object, got %r" % (where, type(entry).__name__))
        mypy = entry.get("mypy_version")
        if not isinstance(mypy, str) or not mypy.strip():
            raise GuardError("%s.mypy_version must be a non-empty string, got %r" % (where, mypy))
        _validate_files_checked(entry.get("files_checked"), "%s.files_checked" % where)
        errors = entry.get("errors", {})
        if not isinstance(errors, dict):
            raise GuardError("%s.errors must be an object, got %r" % (where, type(errors).__name__))
        for path, budget in errors.items():
            if not isinstance(path, str) or not path:
                raise GuardError("%s.errors keys must be non-empty strings, got %r" % (where, path))
            _validate_budget(budget, "%s.errors[%r]" % (where, path))
    return payload


def load_baseline(path: str) -> dict:
    if not os.path.exists(path):
        return {"versions": {}}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError) as exc:
        raise GuardError("cannot read baseline %s: %s" % (rel(path), exc))
    return validate_baseline(payload)


def baseline_versions(path: str) -> dict:
    return dict(load_baseline(path).get("versions", {}))


def write_baseline(
    path: str,
    version: str,
    counts: Counts,
    files_checked: int,
    version_of_mypy: str,
) -> None:
    _validate_files_checked(files_checked, "files_checked")
    clean_counts: Counts = {}
    for source_path, budget in counts.items():
        if not isinstance(source_path, str) or not source_path:
            raise GuardError("error counts must use non-empty string paths, got %r" % (source_path,))
        clean_counts[source_path] = _validate_budget(budget, "errors[%r]" % source_path)
    if not isinstance(version_of_mypy, str) or not version_of_mypy.strip():
        raise GuardError("mypy_version must be a non-empty string, got %r" % (version_of_mypy,))

    payload = load_baseline(path)
    payload.setdefault(
        "_comment",
        (
            "Per-file mypy ratchet for bin/ci/ci_mypy_guard.py, one entry per Python "
            "version in the python-lint-types matrix. Generated through "
            "bin/typecheck.sh / bin/mypy.sh from the active project environment. "
            "Counts may shrink, never grow; a file absent here must have zero "
            "findings. files_checked is derived from mypy.ini's exclude and is the "
            "scope floor. Regenerate the entry for one Python version with "
            "`python bin/ci/ci_mypy_guard.py --update-baseline` from its CI "
            "environment and explain the delta in the PR description."
        ),
    )
    payload.setdefault("versions", {})[version] = {
        "mypy_version": version_of_mypy,
        "files_checked": files_checked,
        "errors": dict(sorted(clean_counts.items())),
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=False)
        handle.write("\n")


def version_lines(running: str, baseline: str, version: str) -> List[str]:
    """Surface tool drift: test-py*.lock refreshes weekly, so versions can differ."""
    lines = ["  mypy: running %s, baseline %s" % (running, baseline)]
    if running != baseline:
        lines.append(
            "  warning: running mypy differs from the baseline; test-py%s.lock "
            "refreshes weekly, so a delta may be tool drift rather than new typing "
            "debt. Refresh this Python's baseline deliberately if the counts moved."
            % version
        )
    return lines


def print_report(
    version: str,
    current: Counts,
    allowed: Counts,
    files_checked: int,
    expected_scope: Optional[int],
    running: str,
    baseline: str,
) -> None:
    print("mypy ratchet report, Python %s" % version)
    for line in version_lines(running, baseline, version):
        print(line)
    print("  current:  %4d error(s) in %2d file(s)" % (sum(current.values()), len(current)))
    print("  baseline: %4d error(s) in %2d file(s)" % (sum(allowed.values()), len(allowed)))
    if expected_scope is None:
        print("  scope:    %4d file(s) checked (no baseline scope recorded)" % files_checked)
    else:
        print("  scope:    %4d file(s) checked; baseline was built over %d" % (files_checked, expected_scope))
        if expected_scope and files_checked < expected_scope * SCOPE_FLOOR:
            print("  warning: this run is below the scope floor and would fail the gate.")
    for path in sorted(set(current) | set(allowed), key=lambda p: (-current.get(p, 0), p)):
        delta = current.get(path, 0) - allowed.get(path, 0)
        if delta:
            print("    %+4d %s" % (delta, path))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--baseline", default=DEFAULT_BASELINE)
    parser.add_argument("--config-file", default=DEFAULT_CONFIG, help="mypy config (default: mypy.ini)")
    parser.add_argument("--target", default=DEFAULT_TARGET, help="mypy target (default: graphistry)")
    parser.add_argument("--update-baseline", action="store_true")
    parser.add_argument("--report", action="store_true", help="print totals, always exit 0")
    parser.add_argument("--strict", action="store_true",
                        help="also fail when the baseline is looser than reality")
    parser.add_argument("--from-json", dest="from_json", default=None,
                        help="read saved `mypy --output json` lines instead of running mypy")
    parser.add_argument("--python-version", default=None,
                        help="baseline key to use (default: the running interpreter)")
    parser.add_argument("--files-checked", type=int, default=None,
                        help="checked-file count to pair with --from-json, or override the derived count")
    parser.add_argument("--mypy-version", default=None,
                        help="mypy version to record with --update-baseline")
    args = parser.parse_args(argv)

    version = args.python_version or python_key()
    config_path = repo_path(args.config_file)
    try:
        if args.from_json:
            try:
                with open(args.from_json, "r", encoding="utf-8") as handle:
                    saved = handle.read()
            except OSError as exc:
                raise GuardError("cannot read --from-json %s: %s" % (args.from_json, exc))
            counts, findings = parse_diagnostics(saved)
            files_checked = args.files_checked
            if files_checked is None:
                raise GuardError("--files-checked is required with --from-json and must be positive")
            running_version = args.mypy_version or "unknown"
        else:
            running_version = args.mypy_version or mypy_version()
            counts, findings = run_mypy(config_path, args.target)
            files_checked = (
                args.files_checked
                if args.files_checked is not None
                else source_scope(config_path, [args.target])
            )
        _validate_files_checked(files_checked, "files_checked")
    except GuardError as exc:
        print("mypy ratchet FAILED - %s" % exc)
        return 1

    if args.update_baseline:
        try:
            write_baseline(args.baseline, version, counts, files_checked, running_version)
        except GuardError as exc:
            print("mypy ratchet FAILED - %s" % exc)
            return 1
        print("wrote %s: Python %s, mypy %s, %d error(s) in %d file(s), %d file(s) checked"
              % (rel(args.baseline), version, running_version, sum(counts.values()),
                 len(counts), files_checked))
        return 0

    try:
        versions = baseline_versions(args.baseline)
    except GuardError as exc:
        print("mypy ratchet FAILED - %s" % exc)
        return 1
    entry = versions.get(version)

    if args.report:
        allowed = dict((entry or {}).get("errors", {}))
        expected_scope = int(entry["files_checked"]) if entry else None
        baseline_version = entry["mypy_version"] if entry else "none"
        print_report(version, counts, allowed, files_checked, expected_scope,
                     running_version, baseline_version)
        if entry is None:
            print("  (no baseline for this Python version)")
        return 0

    if entry is None:
        print("mypy ratchet FAILED - no baseline for Python %s in %s."
              % (version, rel(args.baseline)))
        for line in version_lines(running_version, "none", version):
            print(line)
        print("Run the guard from that Python's CI environment with --update-baseline,")
        print("then explain the added baseline in the PR description.")
        return 1

    allowed = dict(entry.get("errors", {}))
    expected_scope = int(entry["files_checked"])
    baseline_version = entry["mypy_version"]

    if files_checked < expected_scope * SCOPE_FLOOR:
        print("mypy ratchet FAILED - mypy checked %d source file(s); the Python %s "
              "baseline was built over %d." % (files_checked, version, expected_scope))
        for line in version_lines(running_version, baseline_version, version):
            print(line)
        print("That is a collapsed gate, not an improvement: check `exclude` in %s"
              % rel(config_path))
        print("and the target tree. If the scope change is intended, rerun")
        print("--update-baseline and say why in the PR description.")
        return 1

    findings_by_path: Dict[str, List[Finding]] = {}
    for finding in findings:
        findings_by_path.setdefault(finding.path, []).append(finding)

    regressions: List[Tuple[str, int, int]] = []
    slack: List[str] = []
    regression_total = 0
    improvement_total = 0
    for path in sorted(set(counts) | set(allowed)):
        current = counts.get(path, 0)
        budget = allowed.get(path, 0)
        if current > budget:
            regression_total += current - budget
            regressions.append((path, current, budget))
        elif current < budget:
            improvement_total += budget - current
            slack.append("%s: %d error(s), baseline %d (-%d)"
                         % (path, current, budget, budget - current))

    if regressions:
        print("mypy ratchet FAILED - Python %s: %d new error(s) above the committed "
              "baseline in %d file(s)"
              % (version, regression_total, len(regressions)))
        for line in version_lines(running_version, baseline_version, version):
            print(line)
        if improvement_total:
            print("  %d grandfathered error(s) also improved elsewhere; that does not "
                  "offset an error in a file over its own budget."
                  % improvement_total)
        for path, current, budget in regressions:
            print("  %s: %d error(s); baseline allows %d (+%d)"
                  % (path, current, budget, current - budget))
            for finding in sorted(findings_by_path.get(path, []), key=lambda f: f.line):
                first_line = (finding.message.splitlines() or [""])[0]
                print("    %s:%d: %s" % (finding.path, finding.line, first_line))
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
    for line in version_lines(running_version, baseline_version, version):
        print(line)
    print("  scope: %d file(s) checked (baseline %d)"
          % (files_checked, expected_scope))
    if slack:
        print("  %d file(s) now below baseline; run --update-baseline to lock the improvement."
              % len(slack))
    return 0


if __name__ == "__main__":
    sys.exit(main())
