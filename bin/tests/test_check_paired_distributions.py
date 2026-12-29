from __future__ import annotations

import hashlib
import io
import shutil
import json
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPT = Path(__file__).resolve().parents[1] / "check_paired_distributions.py"
REPO_ROOT = SCRIPT.parent.parent
VERSION = "0.63.2"
GRAPHISTRY_REF = "2f1ec38303c5b42434ee87acc734236644d2fdce"
GFQL_REF = "c60d1d65e4b91f92705eefa3d01176ba774f7ac5"


def _metadata(project: str, version: str, requires: Optional[Sequence[str]] = None, provides: Optional[Sequence[str]] = None) -> str:
    if project == "graphistry":
        lines = [
            "Metadata-Version: 2.4",
            "Name: graphistry",
            f"Version: {version}",
            "License: BSD",
            "Requires-Python: >=3.8",
            "License-File: LICENSE.txt",
            "Requires-Dist: numpy",
            "Requires-Dist: palettable>=3.0",
            "Requires-Dist: pandas",
            "Requires-Dist: lark<2,>=1.1",
            "Requires-Dist: pyarrow>=0.15.0",
            "Requires-Dist: requests",
            "Requires-Dist: typing-extensions",
            "Requires-Dist: packaging>=20.1",
            "Requires-Dist: setuptools",
            "Provides-Extra: polars",
            'Requires-Dist: polars>=1.29; extra == "polars"',
            "Provides-Extra: all",
            'Requires-Dist: polars>=1.29; extra == "all"',
            "Provides-Extra: dev",
            'Requires-Dist: polars>=1.29; extra == "dev"',
        ]
    else:
        lines = [
            "Metadata-Version: 2.4",
            "Name: gfql",
            f"Version: {version}",
            "License-Expression: BSD-3-Clause",
            "Requires-Python: >=3.8",
            "License-File: LICENSE",
            "Provides-Extra: polars",
            f"Requires-Dist: graphistry=={version}",
            f'Requires-Dist: graphistry[polars]=={version}; extra == "polars"',
            "Provides-Extra: test",
            'Requires-Dist: mypy; extra == "test"',
            'Requires-Dist: pytest; extra == "test"',
            'Requires-Dist: ruff; extra == "test"',
        ]
        if requires is not None:
            lines = [line for line in lines if not line.startswith("Requires-Dist: graphistry")]
            lines.extend(f"Requires-Dist: {requirement}" for requirement in requires)
        if provides is not None:
            lines = [line for line in lines if not line.startswith("Provides-Extra:")]
            lines.extend(f"Provides-Extra: {extra}" for extra in provides)
    return "\n".join(lines) + "\n\n"


def _wheel_bytes(
    project: str,
    version: str = VERSION,
    *,
    metadata_text: Optional[str] = None,
    wheel_text: Optional[str] = None,
    license_entry: Optional[str] = None,
    include_wheel: bool = True,
) -> bytes:
    if metadata_text is None:
        metadata_text = _metadata(project, version)
    if wheel_text is None:
        wheel_text = "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    dist = f"{project}-{version}.dist-info"
    if license_entry is None:
        license_entry = f"{dist}/licenses/LICENSE.txt" if project == "graphistry" else f"{dist}/licenses/LICENSE"
    files: Dict[str, bytes] = {f"{dist}/METADATA": metadata_text.encode("utf-8")}
    if include_wheel:
        files[f"{dist}/WHEEL"] = wheel_text.encode("utf-8")
    if project == "graphistry":
        files["graphistry/__init__.py"] = b"raise RuntimeError('validator must not import artifacts')\n"
    else:
        files["gfql/__init__.py"] = b"raise RuntimeError('validator must not import artifacts')\n"
        files["gfql/py.typed"] = b""
    if license_entry:
        files[license_entry] = b"BSD\n"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(files):
            archive.writestr(name, files[name])
    return buffer.getvalue()


def _sdist_bytes(
    project: str,
    version: str = VERSION,
    *,
    metadata_text: Optional[str] = None,
    version_file_text: Optional[str] = None,
    top_name: Optional[str] = None,
    drop_license: bool = False,
    license_entry: Optional[str] = None,
) -> bytes:
    if metadata_text is None:
        metadata_text = _metadata(project, version)
    top = top_name or f"{project}-{version}"
    files: Dict[str, bytes] = {f"{top}/PKG-INFO": metadata_text.encode("utf-8")}
    if license_entry is None:
        license_entry = f"{top}/LICENSE.txt" if project == "graphistry" else f"{top}/LICENSE"
    if project == "graphistry":
        files[f"{top}/graphistry/__init__.py"] = b"raise RuntimeError('validator must not import artifacts')\n"
    else:
        files[f"{top}/src/gfql/__init__.py"] = b"raise RuntimeError('validator must not import artifacts')\n"
        files[f"{top}/src/gfql/py.typed"] = b""
        files[f"{top}/VERSION"] = (version_file_text if version_file_text is not None else f"{version}\n").encode("utf-8")
    if not drop_license and license_entry:
        files[license_entry] = b"BSD\n"
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name in sorted(files):
            data = files[name]
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _snapshot(directory: Path) -> Dict[str, Tuple[int, str]]:
    result: Dict[str, Tuple[int, str]] = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            data = path.read_bytes()
            result[path.relative_to(directory).as_posix()] = (len(data), _sha(data))
    return result


def _input_map(files: Dict[str, bytes]) -> Dict[str, Tuple[int, str]]:
    return {name: (len(data), _sha(data)) for name, data in sorted(files.items())}


class PairedDistributionValidatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.graphistry_dir = self.root / "graphistry-dist"
        self.gfql_dir = self.root / "gfql-dist"
        self.graphistry_dir.mkdir()
        self.gfql_dir.mkdir()
        self.manifest_path = self.root / "manifest.json"

    def _base_fixtures(self, version: str = VERSION) -> Dict[str, bytes]:
        return {
            f"graphistry-{version}-py3-none-any.whl": _wheel_bytes("graphistry", version),
            f"graphistry-{version}.tar.gz": _sdist_bytes("graphistry", version),
            f"gfql-{version}-py3-none-any.whl": _wheel_bytes("gfql", version),
            f"gfql-{version}.tar.gz": _sdist_bytes("gfql", version),
        }

    def _write_fixture(self, files: Dict[str, bytes]) -> Dict[str, Tuple[int, str]]:
        for target in (self.graphistry_dir, self.gfql_dir):
            for existing in target.iterdir():
                if existing.is_file():
                    existing.unlink()
        for name, data in files.items():
            target = self.graphistry_dir if name.startswith("graphistry-") else self.gfql_dir
            (target / name).write_bytes(data)
        return _input_map(files)

    def _write_manifest(self, files: Dict[str, bytes], **overrides: Any) -> Path:
        manifest: Dict[str, Any] = {
            "schema": "pygraphistry-paired-distributions-manifest-v1",
            "version": VERSION,
            "source_refs": {"graphistry": GRAPHISTRY_REF, "gfql": GFQL_REF},
            "artifacts": {name: _sha(data) for name, data in sorted(files.items())},
        }
        manifest.update(overrides)
        self.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        return self.manifest_path

    def _run(self, files: Dict[str, bytes], **manifest_overrides: Any) -> Tuple[subprocess.CompletedProcess[str], Dict[str, Any], Dict[str, Tuple[int, str]], Dict[str, Tuple[int, str]]]:
        expected = self._write_fixture(files)
        self._write_manifest(files, **manifest_overrides)
        before = _snapshot(self.graphistry_dir)
        before.update(_snapshot(self.gfql_dir))
        proc = subprocess.run(
            [sys.executable, str(SCRIPT), str(self.manifest_path), "--graphistry-dist", str(self.graphistry_dir), "--gfql-dist", str(self.gfql_dir)],
            cwd=REPO_ROOT,
            text=True,
            capture_output=True,
            timeout=300,
            check=False,
        )
        after = _snapshot(self.graphistry_dir)
        after.update(_snapshot(self.gfql_dir))
        self.assertEqual(before, expected)
        self.assertEqual(after, expected)
        try:
            record = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            self.fail(f"CLI did not emit JSON (rc={proc.returncode}): {exc}\nstdout={proc.stdout}\nstderr={proc.stderr}")
        return proc, record, before, after

    def _codes(self, record: Dict[str, Any]) -> set[str]:
        return {item["code"] for item in record.get("errors", [])}

    def test_positive_pair_and_no_test_or_provenance_claim(self) -> None:
        files = self._base_fixtures()
        proc, record, before, after = self._run(files)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertTrue(record["valid"])
        self.assertEqual(record["build_provenance"], "not_verified")
        self.assertEqual(record["installed_tests"], "not_evaluated")
        self.assertNotIn("pair_tested", record)
        self.assertNotIn("test_receipts", record)
        self.assertEqual(before, after)
        self.assertEqual(len(record["artifacts"]), 4)

    def test_malformed_manifest_and_hash_contract(self) -> None:
        files = self._base_fixtures()
        for text, code in (
            ("not json", "malformed_manifest"),
            ('{"schema":"pygraphistry-paired-distributions-manifest-v1","schema":"pygraphistry-paired-distributions-manifest-v1"}', "malformed_manifest"),
        ):
            self._write_fixture(files)
            self.manifest_path.write_text(text, encoding="utf-8")
            proc = subprocess.run([sys.executable, str(SCRIPT), str(self.manifest_path), "--graphistry-dist", str(self.graphistry_dir), "--gfql-dist", str(self.gfql_dir)], cwd=REPO_ROOT, text=True, capture_output=True, timeout=300, check=False)
            record = json.loads(proc.stdout)
            self.assertEqual(proc.returncode, 1)
            self.assertIn(code, self._codes(record), msg=f"{text!r}: {record['errors']}")
        proc, record, _, _ = self._run(files, source_refs={"graphistry": "2f1ec38", "gfql": GFQL_REF})
        self.assertEqual(proc.returncode, 1)
        self.assertIn("invalid_ref", self._codes(record))
        manifest = json.loads(self.manifest_path.read_text())
        manifest["artifacts"].pop(next(iter(manifest["artifacts"])))
        self.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        self._write_fixture(files)
        proc = subprocess.run([sys.executable, str(SCRIPT), str(self.manifest_path), "--graphistry-dist", str(self.graphistry_dir), "--gfql-dist", str(self.gfql_dir)], cwd=REPO_ROOT, text=True, capture_output=True, timeout=300, check=False)
        record = json.loads(proc.stdout)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("missing_manifest_artifact", self._codes(record))
        proc, record, _, _ = self._run(files, artifacts={**{name: _sha(data) for name, data in files.items()}, "fake-1.0.tar.gz": "0" * 64})
        self.assertEqual(proc.returncode, 1)
        self.assertIn("unexpected_manifest_artifact", self._codes(record))

    def test_extra_missing_and_normalized_collision(self) -> None:
        files = self._base_fixtures()
        self._write_fixture(files)
        self._write_manifest(files)
        (self.gfql_dir / "README.txt").write_text("extra", encoding="utf-8")
        proc = subprocess.run([sys.executable, str(SCRIPT), str(self.manifest_path), "--graphistry-dist", str(self.graphistry_dir), "--gfql-dist", str(self.gfql_dir)], cwd=REPO_ROOT, text=True, capture_output=True, timeout=300, check=False)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("unexpected_file", self._codes(json.loads(proc.stdout)))
        (self.gfql_dir / "README.txt").unlink()
        (self.graphistry_dir / "Graphistry-0.63.2-py3-none-any.whl").write_bytes(_wheel_bytes("graphistry"))
        self._write_manifest(files)
        proc = subprocess.run([sys.executable, str(SCRIPT), str(self.manifest_path), "--graphistry-dist", str(self.graphistry_dir), "--gfql-dist", str(self.gfql_dir)], cwd=REPO_ROOT, text=True, capture_output=True, timeout=300, check=False)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("normalized_name_collision", self._codes(json.loads(proc.stdout)))
        (self.graphistry_dir / "Graphistry-0.63.2-py3-none-any.whl").unlink()
        (self.gfql_dir / f"gfql-{VERSION}.tar.gz").unlink()
        proc = subprocess.run([sys.executable, str(SCRIPT), str(self.manifest_path), "--graphistry-dist", str(self.graphistry_dir), "--gfql-dist", str(self.gfql_dir)], cwd=REPO_ROOT, text=True, capture_output=True, timeout=300, check=False)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("missing_file", self._codes(json.loads(proc.stdout)))

    def test_wrong_metadata_with_matching_updated_hashes(self) -> None:
        files = self._base_fixtures()
        invalid_meta = _metadata("gfql", VERSION).replace("Version: 0.63.2", "Version: 0.63.3")
        files[f"gfql-{VERSION}-py3-none-any.whl"] = _wheel_bytes("gfql", VERSION, metadata_text=invalid_meta)
        files[f"gfql-{VERSION}.tar.gz"] = _sdist_bytes("gfql", VERSION, metadata_text=invalid_meta)
        proc, record, _, _ = self._run(files)
        self.assertEqual(proc.returncode, 1)
        codes = self._codes(record)
        self.assertIn("version_mismatch", codes)
        self.assertNotIn("artifact_hash_mismatch", codes)

    def test_replaced_file_under_old_manifest(self) -> None:
        files = self._base_fixtures()
        self._write_fixture(files)
        self._write_manifest(files)
        replacement = _wheel_bytes("gfql", VERSION)
        (self.gfql_dir / f"gfql-{VERSION}-py3-none-any.whl").write_bytes(replacement + b"replaced")
        proc = subprocess.run([sys.executable, str(SCRIPT), str(self.manifest_path), "--graphistry-dist", str(self.graphistry_dir), "--gfql-dist", str(self.gfql_dir)], cwd=REPO_ROOT, text=True, capture_output=True, timeout=300, check=False)
        record = json.loads(proc.stdout)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("artifact_hash_mismatch", self._codes(record))

    def test_version_patch_local_and_normalization(self) -> None:
        files = self._base_fixtures()
        proc, record, _, _ = self._run(files, version="0.63.3")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("missing_manifest_artifact", self._codes(record))
        proc, record, _, _ = self._run(files, version="0.63.2+local.1")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("missing_manifest_artifact", self._codes(record))
        proc, record, _, _ = self._run(files, version="0.63.02")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("unnormalized_version", self._codes(record))

    def test_sdist_only_version_drift(self) -> None:
        files = self._base_fixtures()
        files[f"gfql-{VERSION}.tar.gz"] = _sdist_bytes("gfql", VERSION, version_file_text="0.63.3\n")
        proc, record, _, _ = self._run(files)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("sdist_version_drift", self._codes(record))

    def test_missing_typing_marker_license_and_declared_file(self) -> None:
        files = self._base_fixtures()
        buf = io.BytesIO()
        dist = f"gfql-{VERSION}.dist-info"
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(f"{dist}/METADATA", _metadata("gfql", VERSION).encode())
            archive.writestr(f"{dist}/WHEEL", b"Wheel-Version: 1.0\nTag: py3-none-any\n")
            archive.writestr("gfql/__init__.py", b"raise RuntimeError('no import')\n")
            archive.writestr(f"{dist}/licenses/LICENSE", b"BSD\n")
        files[f"gfql-{VERSION}-py3-none-any.whl"] = buf.getvalue()
        proc, record, _, _ = self._run(files)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("missing_typing_marker", self._codes(record))
        files = self._base_fixtures()
        files[f"gfql-{VERSION}.tar.gz"] = _sdist_bytes("gfql", VERSION, drop_license=True)
        proc, record, _, _ = self._run(files)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("missing_declared_license_file", self._codes(record))
        files = self._base_fixtures()
        files[f"gfql-{VERSION}-py3-none-any.whl"] = _wheel_bytes("gfql", VERSION, license_entry=f"{dist}/licenses/NOTICE")
        proc, record, _, _ = self._run(files)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("missing_declared_license_file", self._codes(record))

    def test_gfql_pin_refusals(self) -> None:
        cases = [
            ("missing_base", [f'graphistry[polars]=={VERSION}; extra == "polars"'], "missing_or_duplicate_base_pin"),
            ("relaxed_base", [f"graphistry>={VERSION}", f'graphistry[polars]=={VERSION}; extra == "polars"'], "relaxed_pin"),
            ("conditional_base", [f'graphistry=={VERSION}; python_version >= "3.8"', f'graphistry[polars]=={VERSION}; extra == "polars"'], "conditional_base_pin"),
            ("missing_polars", [f"graphistry=={VERSION}"], "missing_or_duplicate_polars_pin"),
            ("unconditional_polars", [f"graphistry=={VERSION}", f"graphistry[polars]=={VERSION}"], "polars_marker_mismatch"),
            ("wrong_polars_version", [f"graphistry=={VERSION}", 'graphistry[polars]==0.63.3; extra == "polars"'], "wrong_polars_pin_version"),
            ("duplicate_base", [f"graphistry=={VERSION}", f"graphistry=={VERSION}", f'graphistry[polars]=={VERSION}; extra == "polars"'], "missing_or_duplicate_base_pin"),
        ]
        for name, requires, expected_code in cases:
            with self.subTest(case=name):
                files = self._base_fixtures()
                meta = _metadata("gfql", VERSION, requires=requires, provides=["polars", "test"])
                files[f"gfql-{VERSION}-py3-none-any.whl"] = _wheel_bytes("gfql", VERSION, metadata_text=meta)
                files[f"gfql-{VERSION}.tar.gz"] = _sdist_bytes("gfql", VERSION, metadata_text=meta)
                proc, record, _, _ = self._run(files)
                self.assertEqual(proc.returncode, 1, msg=name)
                self.assertIn(expected_code, self._codes(record), msg=f"{name}: {record['errors']}")

    def test_graphistry_polars_extra_and_gfql_license(self) -> None:
        files = self._base_fixtures()
        missing_req = _metadata("graphistry", VERSION).replace('Requires-Dist: polars>=1.29; extra == "polars"\n', "").replace('Requires-Dist: polars>=1.29; extra == "all"\n', "").replace('Requires-Dist: polars>=1.29; extra == "dev"\n', "")
        files[f"graphistry-{VERSION}-py3-none-any.whl"] = _wheel_bytes("graphistry", VERSION, metadata_text=missing_req)
        files[f"graphistry-{VERSION}.tar.gz"] = _sdist_bytes("graphistry", VERSION, metadata_text=missing_req)
        proc, record, _, _ = self._run(files)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("missing_graphistry_polars_requirement", self._codes(record))
        files = self._base_fixtures()
        missing_extra = _metadata("graphistry", VERSION).replace("Provides-Extra: polars\n", "")
        files[f"graphistry-{VERSION}-py3-none-any.whl"] = _wheel_bytes("graphistry", VERSION, metadata_text=missing_extra)
        files[f"graphistry-{VERSION}.tar.gz"] = _sdist_bytes("graphistry", VERSION, metadata_text=missing_extra)
        proc, record, _, _ = self._run(files)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("missing_graphistry_polars_provides_extra", self._codes(record))
        files = self._base_fixtures()
        wrong_license = _metadata("gfql", VERSION).replace("License-Expression: BSD-3-Clause", "License-Expression: MIT")
        files[f"gfql-{VERSION}-py3-none-any.whl"] = _wheel_bytes("gfql", VERSION, metadata_text=wrong_license)
        files[f"gfql-{VERSION}.tar.gz"] = _sdist_bytes("gfql", VERSION, metadata_text=wrong_license)
        proc, record, _, _ = self._run(files)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("gfql_license_mismatch", self._codes(record))

    def test_duplicate_singleton_headers_and_duplicate_wheel_member(self) -> None:
        files = self._base_fixtures()
        dup_name = _metadata("gfql", VERSION).replace("Name: gfql\n", "Name: gfql\nName: gfql\n", 1)
        files[f"gfql-{VERSION}-py3-none-any.whl"] = _wheel_bytes("gfql", VERSION, metadata_text=dup_name)
        proc, record, _, _ = self._run(files)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("duplicate_metadata_header", self._codes(record))
        files = self._base_fixtures()
        buf = io.BytesIO()
        dist = f"gfql-{VERSION}.dist-info"
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(f"{dist}/METADATA", _metadata("gfql", VERSION).encode())
            archive.writestr(f"{dist}/WHEEL", b"Wheel-Version: 1.0\nTag: py3-none-any\n")
            archive.writestr("gfql/__init__.py", b"raise RuntimeError('no import')\n")
            archive.writestr("gfql/py.typed", b"")
            archive.writestr(f"{dist}/licenses/LICENSE", b"BSD\n")
            archive.writestr("gfql/dup.py", b"one")
            archive.writestr("gfql/dup.py", b"two")
        files[f"gfql-{VERSION}-py3-none-any.whl"] = buf.getvalue()
        proc, record, _, _ = self._run(files)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("duplicate_wheel_member", self._codes(record))

    def test_wrong_package_and_unchanged_inputs_on_failure(self) -> None:
        files = self._base_fixtures()
        self._write_fixture(files)
        self._write_manifest(files)
        shutil.move(str(self.graphistry_dir / f"graphistry-{VERSION}-py3-none-any.whl"), str(self.gfql_dir / f"graphistry-{VERSION}-py3-none-any.whl"))
        before = _snapshot(self.graphistry_dir)
        before.update(_snapshot(self.gfql_dir))
        proc = subprocess.run([sys.executable, str(SCRIPT), str(self.manifest_path), "--graphistry-dist", str(self.graphistry_dir), "--gfql-dist", str(self.gfql_dir)], cwd=REPO_ROOT, text=True, capture_output=True, timeout=300, check=False)
        after = _snapshot(self.graphistry_dir)
        after.update(_snapshot(self.gfql_dir))
        self.assertEqual(proc.returncode, 1)
        codes = self._codes(json.loads(proc.stdout))
        self.assertIn("unexpected_file", codes)
        self.assertIn("missing_file", codes)
        self.assertEqual(before, after)


    def test_wheel_metadata_and_license_path_scoping(self) -> None:
        files = self._base_fixtures()
        files[f"gfql-{VERSION}-py3-none-any.whl"] = _wheel_bytes(
            "gfql", VERSION, wheel_text="Wheel-Version: 1.0\nTag: py2-none-any\n"
        )
        proc, record, _, _ = self._run(files)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("wheel_tag_mismatch", self._codes(record))
        files = self._base_fixtures()
        files[f"gfql-{VERSION}-py3-none-any.whl"] = _wheel_bytes("gfql", VERSION, include_wheel=False)
        proc, record, _, _ = self._run(files)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("missing_wheel_metadata", self._codes(record))
        files = self._base_fixtures()
        files[f"gfql-{VERSION}-py3-none-any.whl"] = _wheel_bytes("gfql", VERSION, license_entry="gfql/LICENSE")
        proc, record, _, _ = self._run(files)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("missing_declared_license_file", self._codes(record))
        files = self._base_fixtures()
        files[f"gfql-{VERSION}.tar.gz"] = _sdist_bytes(
            "gfql", VERSION, license_entry=f"gfql-{VERSION}/src/gfql/LICENSE"
        )
        proc, record, _, _ = self._run(files)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("missing_declared_license_file", self._codes(record))


if __name__ == "__main__":
    unittest.main()
