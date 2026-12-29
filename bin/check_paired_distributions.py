#!/usr/bin/env python3
"""Read-only validator for a paired PyGraphistry/GFQL distribution set."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tarfile
import zipfile
from email.parser import Parser
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

SCHEMA = "pygraphistry-paired-distributions-verification-v1"
MANIFEST_SCHEMA = "pygraphistry-paired-distributions-manifest-v1"
PROJECTS = ("graphistry", "gfql")
KINDS = ("wheel", "sdist")
SHA256_RE = "^[0-9a-f]{64}$"
FULL_REF_RE = "^[0-9a-f]{40}$"
POLARS_MARKER = 'extra == "polars"'


def _err(code: str, detail: str) -> Dict[str, str]:
    return {"code": code, "detail": detail}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _strict_version(raw: str, expected: str) -> Optional[Dict[str, str]]:
    try:
        canonical = str(Version(raw))
    except InvalidVersion:
        return _err("invalid_version", f"invalid PEP 440 version {raw!r}")
    if canonical != raw:
        return _err("unnormalized_version", f"version {raw!r} is not normalized ({canonical!r})")
    if raw != expected:
        return _err("version_mismatch", f"version {raw!r} != expected {expected!r}")
    return None


def _parse_metadata(text: str) -> Dict[str, Any]:
    message = Parser().parsestr(text)
    duplicates = [name for name in ("Name", "Version") if len(message.get_all(name) or []) > 1]
    return {
        "name": message.get("Name"),
        "version": message.get("Version"),
        "requires_python": message.get("Requires-Python"),
        "license": message.get("License"),
        "license_expression": message.get("License-Expression"),
        "license_files": sorted(message.get_all("License-File") or []),
        "requires_dist": sorted(message.get_all("Requires-Dist") or []),
        "provides_extra": sorted(message.get_all("Provides-Extra") or []),
        "duplicate_singleton_headers": duplicates,
    }


def _validate_metadata(meta: Dict[str, Any], project: str, expected: str, label: str) -> List[Dict[str, str]]:
    errors: List[Dict[str, str]] = []
    if meta["duplicate_singleton_headers"]:
        errors.append(_err("duplicate_metadata_header", f"{label}: duplicate singleton headers"))
    name = meta.get("name")
    if not isinstance(name, str) or canonicalize_name(name) != project:
        errors.append(_err("project_name_mismatch", f"{label}: Name {name!r} does not match {project!r}"))
    version = meta.get("version")
    if not isinstance(version, str):
        errors.append(_err("missing_version", f"{label}: missing Version"))
    else:
        ver_error = _strict_version(version, expected)
        if ver_error:
            errors.append(_err(ver_error["code"], f"{label}: {ver_error['detail']}"))
    if not (meta.get("requires_python") or "").strip():
        errors.append(_err("missing_requires_python", f"{label}: missing Requires-Python"))
    if not ((meta.get("license_expression") or "").strip() or (meta.get("license") or "").strip()):
        errors.append(_err("missing_license", f"{label}: missing license metadata"))
    if project == "gfql":
        if meta.get("license_expression") != "BSD-3-Clause":
            errors.append(_err("gfql_license_mismatch", f"{label}: GFQL License-Expression must be BSD-3-Clause"))
        errors.extend(_validate_gfql_pins(meta, expected, label))
    else:
        errors.extend(_validate_graphistry_polars(meta, label))
    return errors


def _exact_pin(req: Requirement) -> Tuple[Optional[str], Optional[Dict[str, str]]]:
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


def _validate_gfql_pins(meta: Dict[str, Any], expected: str, label: str) -> List[Dict[str, str]]:
    errors: List[Dict[str, str]] = []
    base: List[Requirement] = []
    polars: List[Requirement] = []
    for text in meta.get("requires_dist") or []:
        try:
            req = Requirement(text)
        except InvalidRequirement:
            errors.append(_err("invalid_requirement", f"{label}: invalid Requires-Dist {text!r}"))
            continue
        if canonicalize_name(req.name) != "graphistry":
            continue
        if req.extras == {"polars"}:
            polars.append(req)
        elif req.extras:
            errors.append(_err("unexpected_graphistry_extra", f"{label}: unsupported graphistry extras: {req}"))
        elif req.marker is not None:
            errors.append(_err("conditional_base_pin", f"{label}: conditional base pin: {req}"))
        else:
            base.append(req)
    if len(base) != 1:
        errors.append(_err("missing_or_duplicate_base_pin", f"{label}: expected one base graphistry pin, got {len(base)}"))
    for req in base:
        version, error = _exact_pin(req)
        if error:
            errors.append(_err(error["code"], f"{label}: {error['detail']}"))
        elif version != expected:
            errors.append(_err("wrong_base_pin_version", f"{label}: {req} != {expected}"))
    if len(polars) != 1:
        errors.append(_err("missing_or_duplicate_polars_pin", f"{label}: expected one graphistry[polars] pin, got {len(polars)}"))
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
    provides = {canonicalize_name(item) for item in meta.get("provides_extra") or []}
    if "polars" not in provides:
        errors.append(_err("missing_polars_provides_extra", f"{label}: missing Provides-Extra: polars"))
    return errors


def _validate_graphistry_polars(meta: Dict[str, Any], label: str) -> List[Dict[str, str]]:
    errors: List[Dict[str, str]] = []
    provides = {canonicalize_name(item) for item in meta.get("provides_extra") or []}
    if "polars" not in provides:
        errors.append(_err("missing_graphistry_polars_provides_extra", f"{label}: missing Provides-Extra: polars"))
    matches: List[Requirement] = []
    for text in meta.get("requires_dist") or []:
        try:
            req = Requirement(text)
        except InvalidRequirement:
            errors.append(_err("invalid_requirement", f"{label}: invalid Requires-Dist {text!r}"))
            continue
        if canonicalize_name(req.name) == "polars" and req.marker is not None and str(req.marker) == POLARS_MARKER:
            matches.append(req)
    if not matches:
        errors.append(_err("missing_graphistry_polars_requirement", f"{label}: missing polars requirement for polars extra"))
    elif not any(len(list(req.specifier)) > 0 for req in matches):
        errors.append(_err("unbounded_graphistry_polars_requirement", f"{label}: polars requirement needs a specifier"))
    return errors


def _validate_licenses(
    meta: Dict[str, Any], members: Sequence[str], project: str, label: str,
    *, dist_dir: Optional[str] = None, top: Optional[str] = None,
) -> List[Dict[str, str]]:
    errors: List[Dict[str, str]] = []
    declared = [name for name in meta.get("license_files") or [] if isinstance(name, str) and name]
    if not declared:
        errors.append(_err("missing_license_declaration", f"{label}: missing License-File metadata"))
    member_set = set(members)
    for name in declared:
        if dist_dir is not None:
            candidates = [f"{dist_dir}/licenses/{name}", f"{dist_dir}/{name}"]
        elif top is not None:
            candidates = [f"{top}/{name}"]
        else:
            candidates = []
        if not any(candidate in member_set for candidate in candidates):
            errors.append(_err("missing_declared_license_file", f"{label}: declared license file {name!r} is absent"))
    return errors


def _inspect_wheel(path: Path, filename: str, project: str, version: str) -> Tuple[Dict[str, Any], List[Dict[str, str]]]:
    errors: List[Dict[str, str]] = []
    info: Dict[str, Any] = {"project": project, "kind": "wheel", "filename": filename, "sha256": _file_sha256(path), "size": path.stat().st_size, "metadata": None, "typing_marker": None}
    expected_dist = f"{project}-{version}.dist-info"
    try:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)):
                errors.append(_err("duplicate_wheel_member", f"{filename}: duplicate zip members"))
            dist_dirs = sorted({name.split("/", 1)[0] for name in names if "/" in name and name.split("/", 1)[0].endswith(".dist-info")})
            if len(dist_dirs) != 1:
                errors.append(_err("normalized_name_collision" if len(dist_dirs) > 1 else "missing_dist_info", f"{filename}: dist-info dirs {dist_dirs}"))
                return info, errors
            if dist_dirs[0] != expected_dist:
                errors.append(_err("dist_info_mismatch", f"{filename}: expected {expected_dist}, got {dist_dirs[0]}"))
            metadata_name = f"{dist_dirs[0]}/METADATA"
            wheel_name = f"{dist_dirs[0]}/WHEEL"
            if metadata_name not in names:
                errors.append(_err("missing_metadata", f"{filename}: missing METADATA"))
                return info, errors
            if wheel_name not in names:
                errors.append(_err("missing_wheel_metadata", f"{filename}: missing WHEEL"))
            else:
                wheel_text = archive.read(wheel_name).decode("utf-8", "replace")
                tags = {line.split(":", 1)[1].strip() for line in wheel_text.splitlines() if line.startswith("Tag:")}
                if tags != {"py3-none-any"}:
                    errors.append(_err("wheel_tag_mismatch", f"{filename}: WHEEL tags {sorted(tags)} != py3-none-any"))
            meta = _parse_metadata(archive.read(metadata_name).decode("utf-8", "replace"))
            info["metadata"] = meta
            errors.extend(_validate_metadata(meta, project, version, f"{project} wheel metadata"))
            errors.extend(_validate_licenses(meta, names, project, f"{project} wheel", dist_dir=dist_dirs[0]))
            if project == "gfql":
                info["typing_marker"] = "gfql/py.typed" in names
                if not info["typing_marker"]:
                    errors.append(_err("missing_typing_marker", f"{filename}: missing gfql/py.typed"))
    except (OSError, zipfile.BadZipFile) as exc:
        errors.append(_err("unreadable_wheel", f"{filename}: {exc}"))
    return info, errors


def _inspect_sdist(path: Path, filename: str, project: str, version: str) -> Tuple[Dict[str, Any], List[Dict[str, str]]]:
    errors: List[Dict[str, str]] = []
    info: Dict[str, Any] = {"project": project, "kind": "sdist", "filename": filename, "sha256": _file_sha256(path), "size": path.stat().st_size, "metadata": None, "typing_marker": None}
    expected_top = f"{project}-{version}"
    try:
        with tarfile.open(path) as archive:
            members = archive.getmembers()
            names = [member.name for member in members if member.isfile()]
            if len(names) != len(set(names)):
                errors.append(_err("duplicate_sdist_member", f"{filename}: duplicate tar members"))
            tops = {name.split("/", 1)[0] for name in names if "/" in name}
            if tops != {expected_top}:
                errors.append(_err("sdist_version_or_top_mismatch", f"{filename}: top dirs {sorted(tops)} != {[expected_top]}"))
                return info, errors
            pkg_info = f"{expected_top}/PKG-INFO"
            if names.count(pkg_info) != 1:
                errors.append(_err("missing_pkg_info", f"{filename}: missing PKG-INFO"))
                return info, errors
            raw = archive.extractfile(pkg_info)
            assert raw is not None
            meta = _parse_metadata(raw.read().decode("utf-8", "replace"))
            info["metadata"] = meta
            errors.extend(_validate_metadata(meta, project, version, f"{project} sdist metadata"))
            errors.extend(_validate_licenses(meta, names, project, f"{project} sdist", top=expected_top))
            if project == "gfql":
                version_member = f"{expected_top}/VERSION"
                if names.count(version_member) != 1:
                    errors.append(_err("missing_sdist_version_file", f"{filename}: missing VERSION"))
                else:
                    raw_version = archive.extractfile(version_member)
                    assert raw_version is not None
                    ver_error = _strict_version(raw_version.read().decode("utf-8", "replace").strip(), version)
                    if ver_error:
                        errors.append(_err("sdist_version_drift", f"{filename}: {ver_error['detail']}"))
                info["typing_marker"] = f"{expected_top}/src/gfql/py.typed" in names
                if not info["typing_marker"]:
                    errors.append(_err("missing_typing_marker", f"{filename}: missing src/gfql/py.typed"))
    except (OSError, tarfile.TarError) as exc:
        errors.append(_err("unreadable_sdist", f"{filename}: {exc}"))
    return info, errors


def _expected_filenames(version: str) -> Dict[Tuple[str, str], str]:
    return {
        (project, kind): (f"{project}-{version}-py3-none-any.whl" if kind == "wheel" else f"{project}-{version}.tar.gz")
        for project in PROJECTS for kind in KINDS
    }


def _load_manifest(path: Path) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, str]]]:
    errors: List[Dict[str, str]] = []

    def no_dupes(pairs: Sequence[Tuple[str, Any]]) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key {key!r}")
            result[key] = value
        return result

    try:
        manifest = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=no_dupes)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return None, [_err("malformed_manifest", f"cannot parse manifest {path}: {exc}")]
    if not isinstance(manifest, dict) or manifest.get("schema") != MANIFEST_SCHEMA:
        return None, [_err("malformed_manifest", f"manifest schema must be {MANIFEST_SCHEMA!r}")]
    version = manifest.get("version")
    if not isinstance(version, str):
        return None, [_err("malformed_manifest", "manifest version must be a string")]
    ver_error = _strict_version(version, version)
    if ver_error:
        return None, [_err(ver_error["code"], f"manifest: {ver_error['detail']}")]
    refs = manifest.get("source_refs")
    if not isinstance(refs, dict):
        fields = {"graphistry": None, "gfql": None}
        errors.append(_err("malformed_manifest", "manifest source_refs must be an object"))
    else:
        fields = refs
        for project in PROJECTS:
            ref = fields.get(project)
            if not isinstance(ref, str) or not re.match(FULL_REF_RE, ref):
                errors.append(_err("invalid_ref", f"source_refs.{project} must be a full 40-character lowercase SHA"))
    artifacts = manifest.get("artifacts")
    expected = _expected_filenames(version)
    if not isinstance(artifacts, dict):
        errors.append(_err("malformed_manifest", "manifest artifacts must be an object"))
    else:
        expected_names = set(expected.values())
        actual_names = set(artifacts)
        for name in sorted(expected_names - actual_names):
            errors.append(_err("missing_manifest_artifact", f"manifest missing hash for {name!r}"))
        for name in sorted(actual_names - expected_names):
            errors.append(_err("unexpected_manifest_artifact", f"manifest has unexpected artifact {name!r}"))
        for name, digest in artifacts.items():
            if not isinstance(digest, str) or not re.match(SHA256_RE, digest):
                errors.append(_err("invalid_expected_hash", f"manifest hash for {name!r} is not a lowercase sha256"))
    return manifest, errors


def validate(manifest_path: Path, graphistry_dist: Path, gfql_dist: Path) -> Dict[str, Any]:
    errors: List[Dict[str, str]] = []
    manifest, manifest_errors = _load_manifest(manifest_path)
    errors.extend(manifest_errors)
    manifest_data: Dict[str, Any] = manifest if isinstance(manifest, dict) else {}
    version_value = manifest_data.get("version")
    version = version_value if isinstance(version_value, str) else ""
    refs_value = manifest_data.get("source_refs")
    refs: Dict[str, Any] = refs_value if isinstance(refs_value, dict) else {"graphistry": None, "gfql": None}
    expected = _expected_filenames(version) if version else {}
    artifacts_value = manifest_data.get("artifacts")
    artifact_map: Dict[str, Any] = artifacts_value if isinstance(artifacts_value, dict) else {}
    artifacts: List[Dict[str, Any]] = []
    for directory, project in ((graphistry_dist, "graphistry"), (gfql_dist, "gfql")):
        if not directory.is_dir():
            errors.append(_err("missing_distribution_directory", f"{project} directory not found: {directory}"))
            continue
        files = [entry for entry in directory.iterdir() if entry.is_file()]
        for entry in directory.iterdir():
            if not entry.is_file():
                errors.append(_err("unexpected_file", f"{project} directory contains non-file {entry.name!r}"))
        wanted = {name for (p, _), name in expected.items() if p == project}
        found_names = {entry.name for entry in files}
        for name in sorted(wanted - found_names):
            errors.append(_err("missing_file", f"{project} directory missing {name!r}"))
        for entry in files:
            if entry.name not in wanted:
                canonical = canonicalize_name(entry.name.split("-", 1)[0]) if "-" in entry.name else ""
                code = "normalized_name_collision" if canonical == project else "unexpected_file"
                errors.append(_err(code, f"{project} directory has unexpected file {entry.name!r}"))
                continue
            kind = "wheel" if entry.name.endswith(".whl") else "sdist"
            info, item_errors = (
                _inspect_wheel(entry, entry.name, project, version)
                if kind == "wheel" else _inspect_sdist(entry, entry.name, project, version)
            )
            artifacts.append(info)
            errors.extend(item_errors)
            if artifact_map.get(entry.name) != info["sha256"]:
                errors.append(_err("artifact_hash_mismatch", f"{entry.name}: {info['sha256']} != {artifact_map.get(entry.name)!r}"))
    by_project = {project: {a["kind"]: a for a in artifacts if a["project"] == project} for project in PROJECTS}
    for project in PROJECTS:
        wheel = by_project.get(project, {}).get("wheel")
        sdist = by_project.get(project, {}).get("sdist")
        if wheel is None or sdist is None:
            continue
        if wheel.get("metadata") and sdist.get("metadata"):
            for field in ("name", "version", "requires_python", "license", "license_expression", "requires_dist", "provides_extra"):
                if wheel["metadata"].get(field) != sdist["metadata"].get(field):
                    errors.append(_err("wheel_sdist_metadata_mismatch", f"{project}: {field} differs between wheel and sdist"))
    return {
        "schema": SCHEMA,
        "valid": not errors,
        "expected_version": version,
        "source_refs": {"graphistry": refs.get("graphistry"), "gfql": refs.get("gfql")},
        "build_provenance": "not_verified",
        "installed_tests": "not_evaluated",
        "artifacts": [
            {
                "project": item["project"],
                "kind": item["kind"],
                "filename": item["filename"],
                "sha256": item["sha256"],
                "size": item["size"],
                "version": (item.get("metadata") or {}).get("version"),
                "typing_marker": item.get("typing_marker"),
            }
            for item in artifacts
        ],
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
