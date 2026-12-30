#!/usr/bin/env python3
"""Read-only validator for a paired PyGraphistry/GFQL distribution set."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from email.parser import Parser
import hashlib
import json
from pathlib import Path
import re
import sys
import tarfile
from typing import Dict, List, Optional, Sequence, Set, Tuple, TypeVar
from typing_extensions import TypedDict
import zipfile

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

SCHEMA = "pygraphistry-paired-distributions-verification-v1"
MANIFEST_SCHEMA = "pygraphistry-paired-distributions-manifest-v1"
PROJECTS = ("graphistry", "gfql")
KINDS = ("wheel", "sdist")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
FULL_REF_RE = re.compile(r"^[0-9a-f]{40}$")
POLARS_MARKER = 'extra == "polars"'
_T = TypeVar("_T")


class ErrorEntry(TypedDict):
    code: str
    detail: str


class ManifestSourceRefs(TypedDict):
    graphistry: Optional[str]
    gfql: Optional[str]


class ArtifactSummary(TypedDict):
    project: str
    kind: str
    filename: str
    sha256: str
    size: int
    version: Optional[str]
    typing_marker: Optional[bool]


class ValidationReport(TypedDict):
    schema: str
    valid: bool
    expected_version: str
    source_refs: ManifestSourceRefs
    build_provenance: str
    installed_tests: str
    artifacts: List[ArtifactSummary]
    errors: List[ErrorEntry]


@dataclass(frozen=True)
class ParsedMetadata:
    name: Optional[str]
    version: Optional[str]
    requires_python: Optional[str]
    license: Optional[str]
    license_expression: Optional[str]
    license_files: Tuple[str, ...]
    requires_dist: Tuple[str, ...]
    provides_extra: Tuple[str, ...]
    duplicate_singleton_headers: Tuple[str, ...]


@dataclass(frozen=True)
class ArtifactInspection:
    project: str
    kind: str
    filename: str
    sha256: str
    size: int
    metadata: Optional[ParsedMetadata]
    typing_marker: Optional[bool]


@dataclass(frozen=True)
class ManifestData:
    version: str
    source_refs: ManifestSourceRefs
    artifacts: Dict[str, str]


def _err(code: str, detail: str) -> ErrorEntry:
    return {"code": code, "detail": detail}


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _strict_version(raw: str, expected: str) -> Optional[ErrorEntry]:
    try:
        canonical = str(Version(raw))
    except InvalidVersion:
        return _err("invalid_version", f"invalid PEP 440 version {raw!r}")
    if canonical != raw:
        return _err("unnormalized_version", f"version {raw!r} is not normalized ({canonical!r})")
    if raw != expected:
        return _err("version_mismatch", f"version {raw!r} != expected {expected!r}")
    return None


def _parse_metadata(text: str) -> ParsedMetadata:
    message = Parser().parsestr(text)
    duplicates = tuple(name for name in ("Name", "Version") if len(message.get_all(name) or []) > 1)
    return ParsedMetadata(
        name=message.get("Name"),
        version=message.get("Version"),
        requires_python=message.get("Requires-Python"),
        license=message.get("License"),
        license_expression=message.get("License-Expression"),
        license_files=tuple(sorted(message.get_all("License-File") or [])),
        requires_dist=tuple(sorted(message.get_all("Requires-Dist") or [])),
        provides_extra=tuple(sorted(message.get_all("Provides-Extra") or [])),
        duplicate_singleton_headers=duplicates,
    )


def _exact_pin(req: Requirement) -> Tuple[Optional[str], Optional[ErrorEntry]]:
    specs = list(req.specifier)
    if len(specs) != 1 or specs[0].operator != "==" or "*" in specs[0].version:
        return None, _err("relaxed_pin", f"not an exact pin: {req}")
    version = specs[0].version
    try:
        normalized = str(Version(version))
    except InvalidVersion:
        return None, _err("invalid_pin_version", f"invalid pin: {req}")
    if normalized != version:
        return None, _err("unnormalized_pin_version", f"pin not normalized: {req}")
    return normalized, None


def _validate_gfql_pins(meta: ParsedMetadata, expected: str, label: str) -> List[ErrorEntry]:
    errors: List[ErrorEntry] = []
    base: List[Requirement] = []
    polars: List[Requirement] = []
    forwarded: Dict[str, List[Requirement]] = {}
    for text in meta.requires_dist:
        try:
            req = Requirement(text)
        except InvalidRequirement:
            errors.append(_err("invalid_requirement", f"{label}: invalid Requires-Dist {text!r}"))
            continue
        if canonicalize_name(req.name) != "graphistry":
            continue
        canonical_extras = {canonicalize_name(item) for item in req.extras}
        if canonical_extras == {"polars"}:
            polars.append(req)
        elif len(canonical_extras) == 1:
            extra_name = next(iter(canonical_extras))
            forwarded.setdefault(extra_name, []).append(req)
        elif canonical_extras:
            errors.append(_err("unexpected_graphistry_extra", f"{label}: unsupported graphistry extras: {req}"))
        elif req.marker is not None:
            errors.append(_err("conditional_base_pin", f"{label}: conditional base pin: {req}"))
        else:
            base.append(req)

    if len(base) != 1:
        errors.append(
            _err("missing_or_duplicate_base_pin", f"{label}: expected 1 base graphistry pin, got {len(base)}")
        )
    for req in base:
        version, error = _exact_pin(req)
        if error:
            errors.append(_err(error["code"], f"{label}: {error['detail']}"))
        elif version != expected:
            errors.append(_err("wrong_base_pin_version", f"{label}: {req} != {expected}"))

    if len(polars) != 1:
        errors.append(
            _err("missing_or_duplicate_polars_pin", f"{label}: expected 1 graphistry[polars] pin, got {len(polars)}")
        )
    for req in polars:
        version, error = _exact_pin(req)
        if error:
            errors.append(_err(error["code"], f"{label}: {error['detail']}"))
        elif version != expected:
            errors.append(_err("wrong_polars_pin_version", f"{label}: {req} != {expected}"))
        if req.marker is None or str(req.marker) != POLARS_MARKER:
            errors.append(_err("polars_marker_mismatch", f"{label}: polars pin must use {POLARS_MARKER}"))
        elif not req.marker.evaluate({"extra": "polars"}) or req.marker.evaluate({"extra": "other"}):
            errors.append(_err("polars_marker_scope", f"{label}: marker must select only polars"))

    provides = {canonicalize_name(item) for item in meta.provides_extra}
    if "polars" not in provides:
        errors.append(_err("missing_polars_provides_extra", f"{label}: missing Provides-Extra: polars"))

    for extra_name, reqs in sorted(forwarded.items()):
        if len(reqs) != 1:
            errors.append(
                _err(
                    "duplicate_forwarded_extra_pin",
                    f"{label}: expected 1 graphistry[{extra_name}] pin, got {len(reqs)}",
                )
            )
        expected_marker = f'extra == "{extra_name}"'
        for req in reqs:
            version, error = _exact_pin(req)
            if error:
                errors.append(_err(error["code"], f"{label}: {error['detail']}"))
            elif version != expected:
                errors.append(_err("wrong_forwarded_extra_pin_version", f"{label}: {req} != {expected}"))
            if req.marker is None or str(req.marker) != expected_marker:
                errors.append(
                    _err(
                        "forwarded_extra_marker_mismatch",
                        f"{label}: {extra_name} pin must use {expected_marker}",
                    )
                )
            elif not req.marker.evaluate({"extra": extra_name}) or req.marker.evaluate({"extra": "__other__"}):
                errors.append(
                    _err("forwarded_extra_marker_scope", f"{label}: marker must select only {extra_name}")
                )
        if extra_name not in provides:
            errors.append(
                _err("missing_forwarded_provides_extra", f"{label}: missing Provides-Extra: {extra_name}")
            )
    return errors


def _gfql_forwarded_extras(meta: ParsedMetadata) -> Set[str]:
    extras: Set[str] = set()
    for text in meta.requires_dist:
        try:
            req = Requirement(text)
        except InvalidRequirement:
            continue
        if canonicalize_name(req.name) != "graphistry":
            continue
        canonical = {canonicalize_name(item) for item in req.extras}
        if len(canonical) == 1:
            extras.update(canonical)
    return extras


def _validate_forwarded_extras_against_graphistry(
    graphistry_meta: ParsedMetadata, gfql_meta: ParsedMetadata, label: str
) -> List[ErrorEntry]:
    graphistry_provides = {canonicalize_name(item) for item in graphistry_meta.provides_extra}
    missing = sorted(_gfql_forwarded_extras(gfql_meta) - graphistry_provides)
    return [
        _err(
            "missing_graphistry_forwarded_extra",
            f"{label}: gfql forwards extra {extra_name!r} absent from graphistry Provides-Extra",
        )
        for extra_name in missing
    ]


def _validate_graphistry_polars(meta: ParsedMetadata, label: str) -> List[ErrorEntry]:
    errors: List[ErrorEntry] = []
    provides = {canonicalize_name(item) for item in meta.provides_extra}
    if "polars" not in provides:
        errors.append(_err("missing_graphistry_polars_provides_extra", f"{label}: missing Provides-Extra: polars"))
    matches: List[Requirement] = []
    for text in meta.requires_dist:
        try:
            req = Requirement(text)
        except InvalidRequirement:
            errors.append(_err("invalid_requirement", f"{label}: invalid Requires-Dist {text!r}"))
            continue
        if canonicalize_name(req.name) == "polars" and req.marker is not None and str(req.marker) == POLARS_MARKER:
            matches.append(req)
    if not matches:
        errors.append(_err("missing_graphistry_polars_requirement", f"{label}: missing polars requirement"))
    elif not any(len(list(req.specifier)) > 0 for req in matches):
        errors.append(_err("unbounded_graphistry_polars_requirement", f"{label}: polars requirement needs specifier"))
    return errors


def _validate_metadata(meta: ParsedMetadata, project: str, expected: str, label: str) -> List[ErrorEntry]:
    errors: List[ErrorEntry] = []
    if meta.duplicate_singleton_headers:
        errors.append(_err("duplicate_metadata_header", f"{label}: duplicate singleton headers"))
    if meta.name is None or canonicalize_name(meta.name) != project:
        errors.append(_err("project_name_mismatch", f"{label}: Name {meta.name!r} does not match {project!r}"))
    if meta.version is None:
        errors.append(_err("missing_version", f"{label}: missing Version"))
    else:
        ver_error = _strict_version(meta.version, expected)
        if ver_error:
            errors.append(_err(ver_error["code"], f"{label}: {ver_error['detail']}"))
    if not (meta.requires_python or "").strip():
        errors.append(_err("missing_requires_python", f"{label}: missing Requires-Python"))
    if not ((meta.license_expression or "").strip() or (meta.license or "").strip()):
        errors.append(_err("missing_license", f"{label}: missing license metadata"))
    if project == "gfql":
        if meta.license_expression != "BSD-3-Clause":
            errors.append(_err("gfql_license_mismatch", f"{label}: GFQL License-Expression must be BSD-3-Clause"))
        errors.extend(_validate_gfql_pins(meta, expected, label))
    else:
        errors.extend(_validate_graphistry_polars(meta, label))
    return errors


def _validate_licenses(
    meta: ParsedMetadata,
    members: Sequence[str],
    label: str,
    *,
    dist_dir: Optional[str] = None,
    top: Optional[str] = None,
) -> List[ErrorEntry]:
    errors: List[ErrorEntry] = []
    declared = [name for name in meta.license_files if name]
    if not declared:
        errors.append(_err("missing_license_declaration", f"{label}: missing License-File metadata"))
    member_set = set(members)
    for name in declared:
        candidates: Tuple[str, ...]
        if dist_dir is not None:
            candidates = (f"{dist_dir}/licenses/{name}", f"{dist_dir}/{name}")
        elif top is not None:
            candidates = (f"{top}/{name}",)
        else:
            candidates = ()
        if not any(candidate in member_set for candidate in candidates):
            errors.append(_err("missing_declared_license_file", f"{label}: declared license file {name!r} is absent"))
    return errors


def _inspect_wheel(
    path: Path, filename: str, project: str, version: str
) -> Tuple[ArtifactInspection, List[ErrorEntry]]:
    errors: List[ErrorEntry] = []
    sha256 = _file_sha256(path)
    size = path.stat().st_size
    metadata: Optional[ParsedMetadata] = None
    typing_marker: Optional[bool] = None
    expected_dist = f"{project}-{version}.dist-info"
    try:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)):
                errors.append(_err("duplicate_wheel_member", f"{filename}: duplicate zip members"))
            dist_dirs = sorted(
                {
                    name.split("/", 1)[0]
                    for name in names
                    if "/" in name and name.split("/", 1)[0].endswith(".dist-info")
                }
            )
            if len(dist_dirs) != 1:
                code = "normalized_name_collision" if len(dist_dirs) > 1 else "missing_dist_info"
                errors.append(_err(code, f"{filename}: dist-info dirs {dist_dirs}"))
                return ArtifactInspection(project, "wheel", filename, sha256, size, None, None), errors
            if dist_dirs[0] != expected_dist:
                errors.append(_err("dist_info_mismatch", f"{filename}: expected {expected_dist}, got {dist_dirs[0]}"))
            metadata_name = f"{dist_dirs[0]}/METADATA"
            wheel_name = f"{dist_dirs[0]}/WHEEL"
            if metadata_name not in names:
                errors.append(_err("missing_metadata", f"{filename}: missing METADATA"))
                return ArtifactInspection(project, "wheel", filename, sha256, size, None, None), errors
            if wheel_name not in names:
                errors.append(_err("missing_wheel_metadata", f"{filename}: missing WHEEL"))
            else:
                wheel_text = archive.read(wheel_name).decode("utf-8", "replace")
                tags = {line.split(":", 1)[1].strip() for line in wheel_text.splitlines() if line.startswith("Tag:")}
                if tags != {"py3-none-any"}:
                    errors.append(_err("wheel_tag_mismatch", f"{filename}: WHEEL tags {sorted(tags)} != py3-none-any"))
            metadata = _parse_metadata(archive.read(metadata_name).decode("utf-8", "replace"))
            errors.extend(_validate_metadata(metadata, project, version, f"{project} wheel metadata"))
            errors.extend(_validate_licenses(metadata, names, f"{project} wheel", dist_dir=dist_dirs[0]))
            if project == "gfql":
                typing_marker = "gfql/py.typed" in names
                if not typing_marker:
                    errors.append(_err("missing_typing_marker", f"{filename}: missing gfql/py.typed"))
    except (OSError, zipfile.BadZipFile) as exc:
        errors.append(_err("unreadable_wheel", f"{filename}: {exc}"))
    return ArtifactInspection(project, "wheel", filename, sha256, size, metadata, typing_marker), errors


def _read_tar_member_text(archive: tarfile.TarFile, member_name: str) -> Optional[str]:
    extracted = archive.extractfile(member_name)
    if extracted is None:
        return None
    return extracted.read().decode("utf-8", "replace")


def _inspect_sdist(
    path: Path, filename: str, project: str, version: str
) -> Tuple[ArtifactInspection, List[ErrorEntry]]:
    errors: List[ErrorEntry] = []
    sha256 = _file_sha256(path)
    size = path.stat().st_size
    metadata: Optional[ParsedMetadata] = None
    typing_marker: Optional[bool] = None
    expected_top = f"{project}-{version}"
    try:
        with tarfile.open(path) as archive:
            names = [member.name for member in archive.getmembers() if member.isfile()]
            if len(names) != len(set(names)):
                errors.append(_err("duplicate_sdist_member", f"{filename}: duplicate tar members"))
            tops = {name.split("/", 1)[0] for name in names if "/" in name}
            if tops != {expected_top}:
                errors.append(_err("sdist_version_or_top_mismatch", f"{filename}: top dirs {sorted(tops)}"))
                return ArtifactInspection(project, "sdist", filename, sha256, size, None, None), errors
            pkg_info = f"{expected_top}/PKG-INFO"
            if names.count(pkg_info) != 1:
                errors.append(_err("missing_pkg_info", f"{filename}: missing PKG-INFO"))
                return ArtifactInspection(project, "sdist", filename, sha256, size, None, None), errors
            pkg_text = _read_tar_member_text(archive, pkg_info)
            if pkg_text is None:
                errors.append(_err("missing_pkg_info", f"{filename}: unreadable PKG-INFO"))
                return ArtifactInspection(project, "sdist", filename, sha256, size, None, None), errors
            metadata = _parse_metadata(pkg_text)
            errors.extend(_validate_metadata(metadata, project, version, f"{project} sdist metadata"))
            errors.extend(_validate_licenses(metadata, names, f"{project} sdist", top=expected_top))
            if project == "gfql":
                version_member = f"{expected_top}/VERSION"
                if names.count(version_member) != 1:
                    errors.append(_err("missing_sdist_version_file", f"{filename}: missing VERSION"))
                else:
                    raw_version = _read_tar_member_text(archive, version_member)
                    if raw_version is None:
                        errors.append(_err("missing_sdist_version_file", f"{filename}: unreadable VERSION"))
                    else:
                        ver_error = _strict_version(raw_version.strip(), version)
                        if ver_error:
                            errors.append(_err("sdist_version_drift", f"{filename}: {ver_error['detail']}"))
                typing_marker = f"{expected_top}/src/gfql/py.typed" in names
                if not typing_marker:
                    errors.append(_err("missing_typing_marker", f"{filename}: missing src/gfql/py.typed"))
    except (OSError, tarfile.TarError) as exc:
        errors.append(_err("unreadable_sdist", f"{filename}: {exc}"))
    return ArtifactInspection(project, "sdist", filename, sha256, size, metadata, typing_marker), errors


def _expected_filenames(version: str) -> Dict[Tuple[str, str], str]:
    return {
        (project, kind): (
            f"{project}-{version}-py3-none-any.whl" if kind == "wheel" else f"{project}-{version}.tar.gz"
        )
        for project in PROJECTS
        for kind in KINDS
    }


def _reject_duplicate_keys(pairs: Sequence[Tuple[str, _T]]) -> Dict[str, _T]:
    result: Dict[str, _T] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _load_manifest(path: Path) -> Tuple[Optional[ManifestData], List[ErrorEntry]]:
    errors: List[ErrorEntry] = []
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_keys)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return None, [_err("malformed_manifest", f"cannot parse manifest {path}: {exc}")]
    if not isinstance(parsed, dict) or parsed.get("schema") != MANIFEST_SCHEMA:
        return None, [_err("malformed_manifest", f"manifest schema must be {MANIFEST_SCHEMA!r}")]
    version = parsed.get("version")
    if not isinstance(version, str):
        return None, [_err("malformed_manifest", "manifest version must be a string")]
    ver_error = _strict_version(version, version)
    if ver_error:
        return None, [_err(ver_error["code"], f"manifest: {ver_error['detail']}")]

    refs_raw = parsed.get("source_refs")
    graphistry_ref: Optional[str] = None
    gfql_ref: Optional[str] = None
    if not isinstance(refs_raw, dict):
        errors.append(_err("malformed_manifest", "manifest source_refs must be an object"))
    else:
        raw_g = refs_raw.get("graphistry")
        if isinstance(raw_g, str) and FULL_REF_RE.match(raw_g):
            graphistry_ref = raw_g
        else:
            errors.append(_err("invalid_ref", "source_refs.graphistry must be a 40-char lowercase SHA"))
        raw_q = refs_raw.get("gfql")
        if isinstance(raw_q, str) and FULL_REF_RE.match(raw_q):
            gfql_ref = raw_q
        else:
            errors.append(_err("invalid_ref", "source_refs.gfql must be a 40-char lowercase SHA"))
    source_refs: ManifestSourceRefs = {"graphistry": graphistry_ref, "gfql": gfql_ref}

    artifacts_raw = parsed.get("artifacts")
    expected_names = set(_expected_filenames(version).values())
    artifact_hashes: Dict[str, str] = {}
    if not isinstance(artifacts_raw, dict):
        errors.append(_err("malformed_manifest", "manifest artifacts must be an object"))
    else:
        actual_names = {str(key) for key in artifacts_raw}
        for name in sorted(expected_names - actual_names):
            errors.append(_err("missing_manifest_artifact", f"manifest missing hash for {name!r}"))
        for name in sorted(actual_names - expected_names):
            errors.append(_err("unexpected_manifest_artifact", f"manifest has unexpected artifact {name!r}"))
        for name, digest in artifacts_raw.items():
            if isinstance(name, str) and isinstance(digest, str) and SHA256_RE.match(digest):
                artifact_hashes[name] = digest
            else:
                errors.append(_err("invalid_expected_hash", f"manifest hash for {name!r} is not lowercase sha256"))

    return ManifestData(version=version, source_refs=source_refs, artifacts=artifact_hashes), errors


def _compare_wheel_and_sdist(project: str, wheel: ParsedMetadata, sdist: ParsedMetadata) -> List[ErrorEntry]:
    fields = (
        ("name", wheel.name, sdist.name),
        ("version", wheel.version, sdist.version),
        ("requires_python", wheel.requires_python, sdist.requires_python),
        ("license", wheel.license, sdist.license),
        ("license_expression", wheel.license_expression, sdist.license_expression),
        ("requires_dist", wheel.requires_dist, sdist.requires_dist),
        ("provides_extra", wheel.provides_extra, sdist.provides_extra),
    )
    return [
        _err("wheel_sdist_metadata_mismatch", f"{project}: {field_name} differs between wheel and sdist")
        for field_name, left, right in fields
        if left != right
    ]


def validate(manifest_path: Path, graphistry_dist: Path, gfql_dist: Path) -> ValidationReport:
    errors: List[ErrorEntry] = []
    manifest, manifest_errors = _load_manifest(manifest_path)
    errors.extend(manifest_errors)
    version = manifest.version if manifest is not None else ""
    source_refs: ManifestSourceRefs = (
        manifest.source_refs if manifest is not None else {"graphistry": None, "gfql": None}
    )
    expected = _expected_filenames(version) if version else {}
    artifact_map = manifest.artifacts if manifest is not None else {}
    inspections: List[ArtifactInspection] = []

    for directory, project in ((graphistry_dist, "graphistry"), (gfql_dist, "gfql")):
        if not directory.is_dir():
            errors.append(_err("missing_distribution_directory", f"{project} directory not found: {directory}"))
            continue
        entries = list(directory.iterdir())
        files = [entry for entry in entries if entry.is_file()]
        for entry in entries:
            if not entry.is_file():
                errors.append(_err("unexpected_file", f"{project} directory contains non-file {entry.name!r}"))
        wanted = {name for (proj, _), name in expected.items() if proj == project}
        found_names = {entry.name for entry in files}
        for name in sorted(wanted - found_names):
            errors.append(_err("missing_file", f"{project} directory missing {name!r}"))
        for entry in sorted(files, key=lambda item: item.name):
            if entry.name not in wanted:
                canonical = canonicalize_name(entry.name.split("-", 1)[0]) if "-" in entry.name else ""
                code = "normalized_name_collision" if canonical == project else "unexpected_file"
                errors.append(_err(code, f"{project} directory has unexpected file {entry.name!r}"))
                continue
            info, item_errors = (
                _inspect_wheel(entry, entry.name, project, version)
                if entry.name.endswith(".whl")
                else _inspect_sdist(entry, entry.name, project, version)
            )
            inspections.append(info)
            errors.extend(item_errors)
            if artifact_map.get(entry.name) != info.sha256:
                errors.append(
                    _err("artifact_hash_mismatch", f"{entry.name}: {info.sha256} != {artifact_map.get(entry.name)!r}")
                )

    by_project: Dict[str, Dict[str, ArtifactInspection]] = {
        project: {item.kind: item for item in inspections if item.project == project} for project in PROJECTS
    }
    for project in PROJECTS:
        wheel = by_project[project].get("wheel")
        sdist = by_project[project].get("sdist")
        if wheel is not None and sdist is not None and wheel.metadata is not None and sdist.metadata is not None:
            errors.extend(_compare_wheel_and_sdist(project, wheel.metadata, sdist.metadata))

    for kind in ("wheel", "sdist"):
        g_item = by_project["graphistry"].get(kind)
        q_item = by_project["gfql"].get(kind)
        if g_item is not None and q_item is not None and g_item.metadata is not None and q_item.metadata is not None:
            errors.extend(
                _validate_forwarded_extras_against_graphistry(g_item.metadata, q_item.metadata, q_item.filename)
            )

    summaries: List[ArtifactSummary] = [
        {
            "project": item.project,
            "kind": item.kind,
            "filename": item.filename,
            "sha256": item.sha256,
            "size": item.size,
            "version": item.metadata.version if item.metadata is not None else None,
            "typing_marker": item.typing_marker,
        }
        for item in inspections
    ]
    return {
        "schema": SCHEMA,
        "valid": not errors,
        "expected_version": version,
        "source_refs": source_refs,
        "build_provenance": "not_verified",
        "installed_tests": "not_evaluated",
        "artifacts": summaries,
        "errors": errors,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--graphistry-dist", type=Path, required=True)
    parser.add_argument("--gfql-dist", type=Path, required=True)
    args = parser.parse_args(argv)
    record = validate(args.manifest, args.graphistry_dist, args.gfql_dist)
    sys.stdout.write(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return 0 if record["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
