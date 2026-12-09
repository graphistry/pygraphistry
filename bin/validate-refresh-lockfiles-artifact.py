#!/usr/bin/env python3
"""Validate the untrusted lockfile-refresh artifact using only the stdlib."""

from __future__ import annotations

import ast
import concurrent.futures
import datetime as dt
import json
import re
import stat
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ALLOWED = {
    "rtd-py3.12.lock",
    "spark-py3.14.in",
    "spark-py3.14.lock",
}
MAX_FILE_BYTES = 5 * 1024 * 1024
PKG = re.compile(r"^([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)==([0-9][A-Za-z0-9._+!-]*) \\$")
IN_PKG = re.compile(r"^([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)==([0-9][A-Za-z0-9._+!-]*)$")
HASH = re.compile(r"^    --hash=sha256:([0-9a-f]{64})( \\)?$")
CUTOFF = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$")
REQUIREMENT = re.compile(
    r"^\s*(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)"
    r"(?:\s*\[[A-Za-z0-9._,-]+\])?\s*"
    r"(?P<spec>(?:(?:===|==|!=|~=|<=|>=|<|>)\s*[^,;\s<>=~]+"
    r"(?:\s*,\s*(?:===|==|!=|~=|<=|>=|<|>)\s*[^,;\s<>=~]+)*)?)"
    r"\s*(?:;\s*[^;]+)?$"
)
HEADER_TEMPLATES = {
    "rtd-py3.12.lock": re.compile(
        r"^#    uv pip compile setup\.py --extra docs --extra pygraphviz --python-version 3\.12"
        r" --generate-hashes --exclude-newer ([^ ]+) -o requirements/rtd-py3\.12\.lock\Z"
    ),
    "spark-py3.14.lock": re.compile(
        r"^#    uv pip compile requirements/spark-py3\.14\.in --python-version 3\.14"
        r" --generate-hashes --exclude-newer ([^ ]+) -o requirements/spark-py3\.14\.lock\Z"
    ),
}


def fail(message: str) -> None:
    raise SystemExit(f"artifact validation failed: {message}")


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_cutoff(value: str, label: str) -> dt.datetime:
    if not CUTOFF.fullmatch(value):
        fail(f"{label} is not canonical RFC3339 UTC")
    try:
        return dt.datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
    except ValueError:
        fail(f"{label} is not a calendar-valid timestamp")


def read_text(path: Path) -> list[str]:
    size = path.stat().st_size
    if size > MAX_FILE_BYTES:
        fail(f"{path.name} exceeds the {MAX_FILE_BYTES}-byte size limit")
    data = path.read_bytes()
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError:
        fail(f"{path.name} is not ASCII")
    if b"\r" in data:
        fail(f"{path.name} contains CR bytes")
    if not data.endswith(b"\n"):
        fail(f"{path.name} must end with LF")
    lines = text.split("\n")[:-1]
    for line in lines:
        if any(ord(char) < 32 or ord(char) > 126 for char in line):
            fail(f"{path.name} contains non-printable ASCII")
    return lines


def package_set(lines: list[str], label: str) -> dict[str, tuple[str, str]]:
    result: dict[str, tuple[str, str]] = {}
    for number, line in enumerate(lines, 1):
        if not line or line.startswith("#"):
            continue
        match = IN_PKG.fullmatch(line)
        if not match:
            fail(f"{label}:{number} is not an exact PEP 508 name==version pin")
        key = norm(match.group(1))
        if key in result:
            fail(f"{label}:{number} duplicates package {key}")
        result[key] = (match.group(1), match.group(2))
    return result


def parse_version(value: str) -> tuple[tuple[int, ...], int, int]:
    match = re.fullmatch(r"(\d+(?:\.\d+)*)(?:[._-]?(a|b|rc|dev|post)(\d*))?(?:\+[A-Za-z0-9.-]+)?", value, re.I)
    if not match:
        fail(f"unsupported version in trusted setup bounds: {value!r}")
    release = tuple(int(part) for part in match.group(1).split("."))
    while len(release) > 1 and release[-1] == 0:
        release = release[:-1]
    phase = {"dev": -4, "a": -3, "b": -2, "rc": -1, None: 0, "post": 1}[match.group(2).lower() if match.group(2) else None]
    return release, phase, int(match.group(3) or 0)


def version_satisfies(version: str, spec: str) -> bool:
    actual = parse_version(version)
    for item in re.finditer(r"(===|==|!=|~=|<=|>=|<|>)\s*([^,\s]+)", spec):
        op, expected = item.groups()
        if expected.endswith(".*"):
            prefix = expected[:-2]
            if op not in {"==", "!="}:
                fail(f"unsupported wildcard setup bound: {op}{expected}")
            matches = version == prefix or version.startswith(prefix + ".")
            if (op == "==" and not matches) or (op == "!=" and matches):
                return False
            continue
        bound = parse_version(expected)
        if op in {"==", "==="} and actual != bound:
            return False
        if op == "!=" and actual == bound:
            return False
        if op == ">=" and actual < bound:
            return False
        if op == "<=" and actual > bound:
            return False
        if op == ">" and actual <= bound:
            return False
        if op == "<" and actual >= bound:
            return False
        if op == "~=":
            parts = expected.split(".")
            upper = tuple(int(part) for part in parts[:-1])
            if len(parts) == 1:
                upper = (int(parts[0]) + 1,)
            else:
                upper = (upper[:-1] + (upper[-1] + 1,)) if len(upper) > 1 else (upper[0] + 1,)
            upper_key = (upper, 0, 0)
            if actual < bound or actual >= upper_key:
                return False
    return True


def setup_bounds(checkout: Path) -> dict[str, list[str]]:
    tree = ast.parse((checkout / "setup.py").read_text(encoding="utf-8"))
    assignments: dict[str, ast.expr] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in {"core_requires", "dev_extras", "base_extras_heavy"}:
                    assignments[target.id] = node.value
    try:
        core = ast.literal_eval(assignments["core_requires"])
    except (KeyError, ValueError, TypeError):
        fail("could not safely read setup.py core_requires")
    if not isinstance(core, list) or not all(isinstance(item, str) for item in core):
        fail("could not safely extract setup.py core_requires")

    def dict_list(name: str, key: str) -> list[str]:
        expression = assignments.get(name)
        if not isinstance(expression, ast.Dict):
            fail(f"could not safely extract setup.py {name}")
        for key_node, value_node in zip(expression.keys, expression.values):
            if isinstance(key_node, ast.Constant) and key_node.value == key:
                try:
                    value = ast.literal_eval(value_node)
                except (ValueError, TypeError):
                    fail(f"could not safely extract setup.py {name}[{key!r}]")
                if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
                    fail(f"could not safely extract setup.py {name}[{key!r}]")
                return value
        fail(f"setup.py {name} is missing {key!r}")

    requirements: list[str] = []
    requirements.extend(core)
    requirements.extend(dict_list("dev_extras", "docs"))
    requirements.extend(dict_list("base_extras_heavy", "pygraphviz"))
    result: dict[str, list[str]] = {}
    for raw in requirements:
        match = REQUIREMENT.fullmatch(raw)
        if not match:
            fail(f"unsupported setup.py direct requirement: {raw!r}")
        if match.group("spec"):
            result.setdefault(norm(match.group("name")), []).append(re.sub(r"\s+", "", match.group("spec")))
        else:
            result.setdefault(norm(match.group("name")), [])
    return result


def validate_pin_bound(name: str, version: str, bounds: dict[str, list[str]], source: str) -> None:
    key = norm(name)
    if key not in bounds:
        fail(f"{source} names {name}, which is not declared by trusted setup.py")
    for spec in bounds[key]:
        if spec and not version_satisfies(version, spec):
            fail(f"{source} pin {name}=={version} violates setup.py bound {spec}")


def fetch_pypi_release(name: str, version: str) -> dict[str, object]:
    project = urllib.parse.quote(norm(name), safe="")
    release = urllib.parse.quote(version, safe="")
    url = f"https://pypi.org/pypi/{project}/{release}/json"
    request = urllib.request.Request(url, headers={"User-Agent": "pygraphistry-lockfile-validator/1"})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            body = response.read(20 * 1024 * 1024 + 1)
    except (OSError, urllib.error.URLError, urllib.error.HTTPError) as exc:
        raise RuntimeError(f"PyPI request failed for {name}=={version}: {exc}") from exc
    if len(body) > 20 * 1024 * 1024:
        raise RuntimeError(f"PyPI response exceeded 20 MiB for {name}=={version}")
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"PyPI returned invalid JSON for {name}=={version}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"PyPI returned an invalid response for {name}=={version}")
    return payload


def validate_pypi_release(
    name: str,
    version: str,
    hashes: set[str],
    cutoff: dt.datetime,
    release_data: dict[str, object],
) -> None:
    info = release_data.get("info")
    urls = release_data.get("urls")
    if not isinstance(info, dict) or not isinstance(urls, list):
        fail(f"PyPI response is missing release metadata for {name}=={version}")
    if norm(str(info.get("name", ""))) != norm(name) or str(info.get("version", "")) != version:
        fail(f"PyPI response release identity mismatch for {name}=={version}")

    uploaded_by_hash: dict[str, list[dt.datetime]] = {}
    for file_info in urls:
        if not isinstance(file_info, dict):
            fail(f"PyPI response has a malformed file for {name}=={version}")
        digests = file_info.get("digests")
        if not isinstance(digests, dict):
            continue
        digest = digests.get("sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            continue
        uploaded = file_info.get("upload_time_iso_8601")
        if not isinstance(uploaded, str):
            continue
        try:
            uploaded_at = dt.datetime.fromisoformat(uploaded.replace("Z", "+00:00"))
        except ValueError:
            continue
        if uploaded_at.tzinfo is None or uploaded_at.utcoffset() is None:
            continue
        uploaded_by_hash.setdefault(digest, []).append(uploaded_at.astimezone(dt.timezone.utc))

    for digest in hashes:
        file_uploads = uploaded_by_hash.get(digest, [])
        if not file_uploads:
            fail(f"PyPI release {name}=={version} does not contain lock hash {digest}")
        if not any(uploaded_at <= cutoff for uploaded_at in file_uploads):
            fail(f"PyPI file for {name}=={version} hash {digest} was uploaded after the trusted cutoff")


def validate_pypi_records(
    records: dict[str, tuple[str, str, set[str]]],
    cutoff: dt.datetime,
    fetcher=fetch_pypi_release,
    response_cache: dict[tuple[str, str], dict[str, object]] | None = None,
) -> None:
    if response_cache is None:
        response_cache = {}
    pairs = {(name, version) for name, version, _ in records.values() if (norm(name), version) not in response_cache}
    futures: dict[tuple[str, str], concurrent.futures.Future[dict[str, object]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        for name, version in pairs:
            futures[(name, version)] = executor.submit(fetcher, name, version)
        for (name, version), future in futures.items():
            try:
                response_cache[(norm(name), version)] = future.result()
            except Exception as exc:
                fail(f"PyPI release lookup failed for {name}=={version}: {exc}")
    for name, version, hashes in records.values():
        payload = response_cache.get((norm(name), version))
        if payload is None:
            fail(f"PyPI release lookup failed for {name}=={version}")
        validate_pypi_release(name, version, hashes, cutoff, payload)


def validate_lock(
    path: Path,
    lines: list[str],
    canonical_cutoff: dt.datetime,
    bounds: dict[str, list[str]],
    spark_pins: dict[str, tuple[str, str]],
) -> tuple[str, dict[str, tuple[str, str, set[str]]]]:
    if len(lines) < 3 or lines[0] != "# This file was autogenerated by uv via the following command:":
        fail(f"{path.name} missing exact two-line uv compile header")
    header = HEADER_TEMPLATES[path.name].fullmatch(lines[1])
    if not header:
        fail(f"{path.name} has a malformed compile command header")
    cutoff = header.group(1)
    cutoff_dt = parse_cutoff(cutoff, f"{path.name} header cutoff")
    if not canonical_cutoff - dt.timedelta(hours=1) <= cutoff_dt <= canonical_cutoff:
        fail(f"{path.name} cutoff is outside the trusted one-hour window")

    state = "package"
    names: set[str] = set()
    current: tuple[str, str] | None = None
    versions: dict[str, tuple[str, str]] = {}
    hashes: dict[str, set[str]] = {}
    for number, line in enumerate(lines[2:], 3):
        if not line:
            if state == "hashes":
                fail(f"{path.name}:{number} blank line inside a continued stanza")
            continue
        if line.startswith("    #"):
            if not re.fullmatch(r"    # (?:via(?: .*)?|  \S.*)", line):
                fail(f"{path.name}:{number} contains an unexpected comment")
            if state == "hashes":
                fail(f"{path.name}:{number} comment interrupts a continued stanza")
            if not names:
                fail(f"{path.name}:{number} has a package comment before any stanza")
            state = "package"
            continue
        if line.startswith("#"):
            fail(f"{path.name}:{number} contains an unexpected comment")
        if state == "package":
            match = PKG.fullmatch(line)
            if not match:
                fail(f"{path.name}:{number} expected a package==version stanza")
            key = norm(match.group(1))
            if key in names:
                fail(f"{path.name}:{number} duplicates package {key}")
            current = (key, (match.group(1), match.group(2)))
            versions[key] = current[1]
            hashes[key] = set()
            names.add(key)
            state = "hashes"
        else:
            hash_match = HASH.fullmatch(line)
            if not hash_match:
                fail(f"{path.name}:{number} expected a sha256 hash line")
            if current is None:
                fail(f"{path.name}:{number} hash has no package stanza")
            hashes[current[0]].add(hash_match.group(1))
            if not line.endswith("\\"):
                state = "package"
    if state == "hashes":
        fail(f"{path.name} final package stanza is missing a terminating hash line")
    if not names:
        fail(f"{path.name} contains no package stanzas")
    for key, package_hashes in hashes.items():
        if not package_hashes:
            fail(f"{path.name} package {versions[key][0]} has no hashes")
    if path.name == "spark-py3.14.lock":
        for key, (name, version) in spark_pins.items():
            if versions.get(key, (None, None))[1] != version:
                fail(f"{path.name} direct pin {name}=={version} differs from Spark input")
            if key in bounds:
                validate_pin_bound(name, version, bounds, f"{path.name} direct")
    else:
        for key, specs in bounds.items():
            if key not in versions:
                fail(f"{path.name} is missing setup.py direct dependency {key}")
            name, version = versions[key]
            validate_pin_bound(name, version, bounds, f"{path.name} direct")
    return cutoff, {key: (name, version, hashes[key]) for key, (name, version) in versions.items()}


def validate_spark_input(
    lines: list[str], head_lines: list[str], allow_pin_updates: bool, bounds: dict[str, list[str]]
) -> dict[str, tuple[str, str]]:
    expected = package_set(head_lines, "HEAD spark input")
    actual = package_set(lines, "spark-py3.14.in")
    if set(actual) != set(expected):
        fail(
            f"spark input package set changed (missing={sorted(set(expected) - set(actual))}, added={sorted(set(actual) - set(expected))})"
        )
    if not allow_pin_updates and lines != head_lines:
        fail("spark input changed without bump_spark_in enabled")
    expected_comments = [line for line in head_lines if line.startswith("#")]
    actual_comments = [line for line in lines if line.startswith("#")]
    if actual_comments != expected_comments:
        fail("spark input comments differ from trusted develop")
    for key, (name, version) in actual.items():
        if key in bounds:
            validate_pin_bound(name, version, bounds, "spark-py3.14.in")
        if allow_pin_updates and key in {"pyspark", "pytest"}:
            head_version = expected[key][1]
            if parse_version(version) < parse_version(head_version):
                fail(f"spark-py3.14.in pin {name}=={version} may not be below the trusted HEAD pin {head_version}")
    return actual


def lock_versions(path: Path) -> dict[str, tuple[str, str]]:
    versions: dict[str, tuple[str, str]] = {}
    for line in read_text(path)[2:]:
        match = PKG.fullmatch(line)
        if match:
            key = norm(match.group(1))
            if key in versions:
                fail(f"{path.name} duplicates package {key}")
            versions[key] = (match.group(1), match.group(2))
    return versions


def render_package_diff(label: str, before: dict[str, tuple[str, str]], after: dict[str, tuple[str, str]]) -> list[str]:
    lines = [f"### {label}"]
    changes: list[str] = []
    for key in sorted(set(after) - set(before)):
        name, version = after[key]
        changes.append(f"- Added: {name}=={version}")
    for key in sorted(set(before) - set(after)):
        name, version = before[key]
        changes.append(f"- Removed: {name}=={version}")
    for key in sorted(set(before) & set(after)):
        _, old_version = before[key]
        new_name, new_version = after[key]
        if old_version != new_version:
            changes.append(f"- Changed: {new_name} {old_version} -> {new_version}")
    return lines + (changes or ["- No package changes."])


def validate_artifact(
    artifact: Path,
    checkout: Path,
    allow_pin_updates: bool,
    canonical_cutoff: dt.datetime,
    fetcher=fetch_pypi_release,
    diff_path: Path | None = None,
) -> list[str]:
    if artifact.is_symlink() or not artifact.is_dir():
        fail("artifact root must be a real directory")
    entries = list(artifact.iterdir())
    if not entries:
        fail("artifact is empty")
    for item in entries:
        mode = item.lstat().st_mode
        if stat.S_ISLNK(mode) or not stat.S_ISREG(mode) or item.name not in ALLOWED:
            fail(f"unexpected artifact entry: {item.name}")
        if item.stat().st_size > MAX_FILE_BYTES:
            fail(f"{item.name} exceeds the {MAX_FILE_BYTES}-byte size limit")
    entry_names = {item.name for item in entries}
    if "spark-py3.14.in" in entry_names and "spark-py3.14.lock" not in entry_names:
        fail("spark-py3.14.in cannot be submitted without spark-py3.14.lock")
    bounds = setup_bounds(checkout)
    spark_input_path = artifact / "spark-py3.14.in"
    if spark_input_path.exists():
        spark_lines = read_text(spark_input_path)
        head_lines = read_text(checkout / "requirements/spark-py3.14.in")
        spark_pins = validate_spark_input(spark_lines, head_lines, allow_pin_updates, bounds)
    else:
        spark_pins = package_set(read_text(checkout / "requirements/spark-py3.14.in"), "HEAD spark input")
        for name, version in spark_pins.values():
            key = norm(name)
            if key in bounds:
                validate_pin_bound(name, version, bounds, "HEAD spark input")
    seen_cutoff: str | None = None
    package_diffs: list[str] = []
    response_cache: dict[tuple[str, str], dict[str, object]] = {}
    for item in entries:
        if item.name.endswith(".lock"):
            cutoff, records = validate_lock(item, read_text(item), canonical_cutoff, bounds, spark_pins)
            if seen_cutoff is not None and cutoff != seen_cutoff:
                fail("lockfiles have mismatched cutoff timestamps")
            seen_cutoff = cutoff
            validate_pypi_records(records, canonical_cutoff, fetcher, response_cache)
            before = lock_versions(checkout / "requirements" / item.name)
            after = {key: (name, version) for key, (name, version, _) in records.items()}
            package_diffs.extend(render_package_diff(item.name, before, after))
    if "spark-py3.14.in" in entry_names:
        before = package_set(read_text(checkout / "requirements/spark-py3.14.in"), "HEAD spark input")
        package_diffs.extend(render_package_diff("spark-py3.14.in", before, spark_pins))
    if diff_path is not None:
        diff_path.write_text("\n".join(package_diffs) + "\n", encoding="utf-8")
    return sorted(item.name for item in entries)


def main() -> None:
    if len(sys.argv) != 6 or sys.argv[3] not in {"true", "false"}:
        fail(
            "usage: validate-refresh-lockfiles-artifact.py ARTIFACT_DIR CHECKOUT_DIR ALLOW_SPARK_INPUT_UPDATE CANONICAL_CUTOFF PACKAGE_DIFF_PATH"
        )
    artifact, checkout = Path(sys.argv[1]), Path(sys.argv[2])
    allow_pin_updates = sys.argv[3] == "true"
    canonical_cutoff = parse_cutoff(sys.argv[4], "trusted canonical cutoff")
    entries = validate_artifact(
        artifact,
        checkout,
        allow_pin_updates,
        canonical_cutoff,
        diff_path=Path(sys.argv[5]),
    )
    sys.stdout.write(f"validated artifact entries: {', '.join(entries)}\n")


if __name__ == "__main__":
    main()
