from __future__ import annotations

import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
from types import ModuleType
from typing import Dict, Optional, Sequence, Set, Tuple
import unittest
from unittest.mock import patch
import warnings
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "bin" / "check_paired_distributions.py"
VERSION = "0.63.2"
GRAPHISTRY_REF = "2f1ec38303c5b42434ee87acc734236644d2fdce"
GFQL_REF = "c60d1d65e4b91f92705eefa3d01176ba774f7ac5"


def _load_validator_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_paired_distributions", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


VALIDATOR = _load_validator_module()


def _metadata(
    project: str,
    version: str,
    requires: Optional[Sequence[str]] = None,
    provides: Optional[Sequence[str]] = None,
) -> str:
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
        ]
        if requires is not None:
            lines = [line for line in lines if not line.startswith('Requires-Dist: polars>=1.29; extra == "polars"')]
            lines.extend(f"Requires-Dist: {req}" for req in requires)
        if provides is not None:
            lines = [line for line in lines if not line.startswith("Provides-Extra:")]
            lines.extend(f"Provides-Extra: {extra}" for extra in provides)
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
        ]
        if requires is not None:
            lines = [line for line in lines if not line.startswith("Requires-Dist: graphistry")]
            lines.extend(f"Requires-Dist: {req}" for req in requires)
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
    include_typing_marker: bool = True,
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
        if include_typing_marker:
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
    return {
        path.relative_to(directory).as_posix(): (len(data), _sha(data))
        for path in sorted(directory.rglob("*"))
        if path.is_file()
        for data in (path.read_bytes(),)
    }


def _codes(record: Dict[str, object]) -> Set[str]:
    errors = record.get("errors", [])
    assert isinstance(errors, list)
    return {str(item["code"]) for item in errors if isinstance(item, dict) and "code" in item}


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
        return {name: (len(data), _sha(data)) for name, data in sorted(files.items())}

    def _write_manifest(
        self,
        files: Dict[str, bytes],
        *,
        version: str = VERSION,
        source_refs: Optional[Dict[str, str]] = None,
        artifacts: Optional[Dict[str, str]] = None,
    ) -> Path:
        manifest = {
            "schema": "pygraphistry-paired-distributions-manifest-v1",
            "version": version,
            "source_refs": source_refs or {"graphistry": GRAPHISTRY_REF, "gfql": GFQL_REF},
            "artifacts": artifacts if artifacts is not None else {k: _sha(v) for k, v in sorted(files.items())},
        }
        self.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        return self.manifest_path

    def _validate(
        self,
        files: Dict[str, bytes],
        *,
        version: str = VERSION,
        source_refs: Optional[Dict[str, str]] = None,
        artifacts: Optional[Dict[str, str]] = None,
    ) -> Dict[str, object]:
        expected = self._write_fixture(files)
        self._write_manifest(files, version=version, source_refs=source_refs, artifacts=artifacts)
        before = {**_snapshot(self.graphistry_dir), **_snapshot(self.gfql_dir)}
        record = VALIDATOR.validate(self.manifest_path, self.graphistry_dir, self.gfql_dir)
        after = {**_snapshot(self.graphistry_dir), **_snapshot(self.gfql_dir)}
        self.assertEqual(before, expected)
        self.assertEqual(after, expected)
        self.assertIsInstance(record, dict)
        return dict(record)

    def test_positive_pair_and_no_test_or_provenance_claim(self) -> None:
        record = self._validate(self._base_fixtures())
        self.assertTrue(record["valid"])
        self.assertEqual(record["build_provenance"], "not_verified")
        self.assertEqual(record["installed_tests"], "not_evaluated")
        self.assertNotIn("pair_tested", record)
        self.assertNotIn("test_receipts", record)
        self.assertEqual(len(record["artifacts"]), 4)  # type: ignore[arg-type]

    def test_cli_stdout_and_exit_status(self) -> None:
        files = self._base_fixtures()
        self._write_fixture(files)
        self._write_manifest(files)
        ok_proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                str(self.manifest_path),
                "--graphistry-dist",
                str(self.graphistry_dir),
                "--gfql-dist",
                str(self.gfql_dir),
            ],
            cwd=REPO_ROOT,
            text=True,
            capture_output=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(ok_proc.returncode, 0, msg=ok_proc.stderr)
        self.assertTrue(json.loads(ok_proc.stdout)["valid"])

        (self.gfql_dir / f"gfql-{VERSION}-py3-none-any.whl").write_bytes(
            files[f"gfql-{VERSION}-py3-none-any.whl"] + b"tampered"
        )
        bad_proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                str(self.manifest_path),
                "--graphistry-dist",
                str(self.graphistry_dir),
                "--gfql-dist",
                str(self.gfql_dir),
            ],
            cwd=REPO_ROOT,
            text=True,
            capture_output=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(bad_proc.returncode, 1)
        self.assertIn("artifact_hash_mismatch", _codes(json.loads(bad_proc.stdout)))

    def test_malformed_manifest_and_hash_contract(self) -> None:
        files = self._base_fixtures()
        self._write_fixture(files)
        for text in (
            "not json",
            '{"schema":"pygraphistry-paired-distributions-manifest-v1",'
            '"schema":"pygraphistry-paired-distributions-manifest-v1"}',
        ):
            self.manifest_path.write_text(text, encoding="utf-8")
            record = VALIDATOR.validate(self.manifest_path, self.graphistry_dir, self.gfql_dir)
            self.assertFalse(record["valid"])
            self.assertIn("malformed_manifest", _codes(record))

        record = self._validate(files, source_refs={"graphistry": "2f1ec38", "gfql": GFQL_REF})
        self.assertIn("invalid_ref", _codes(record))

        trimmed = {k: _sha(v) for k, v in sorted(files.items())}
        trimmed.pop(next(iter(trimmed)))
        record = self._validate(files, artifacts=trimmed)
        self.assertIn("missing_manifest_artifact", _codes(record))

        extra = {**{k: _sha(v) for k, v in files.items()}, "fake-1.0.tar.gz": "0" * 64}
        record = self._validate(files, artifacts=extra)
        self.assertIn("unexpected_manifest_artifact", _codes(record))

    def test_extra_missing_and_normalized_collision(self) -> None:
        files = self._base_fixtures()
        self._write_fixture(files)
        self._write_manifest(files)
        (self.gfql_dir / "README.txt").write_text("extra", encoding="utf-8")
        self.assertIn("unexpected_file", _codes(VALIDATOR.validate(self.manifest_path, self.graphistry_dir, self.gfql_dir)))
        (self.gfql_dir / "README.txt").unlink()

        (self.graphistry_dir / "Graphistry-0.63.2-py3-none-any.whl").write_bytes(_wheel_bytes("graphistry"))
        self.assertIn(
            "normalized_name_collision",
            _codes(VALIDATOR.validate(self.manifest_path, self.graphistry_dir, self.gfql_dir)),
        )
        (self.graphistry_dir / "Graphistry-0.63.2-py3-none-any.whl").unlink()

        (self.gfql_dir / f"gfql-{VERSION}.tar.gz").unlink()
        self.assertIn("missing_file", _codes(VALIDATOR.validate(self.manifest_path, self.graphistry_dir, self.gfql_dir)))

    def test_wrong_metadata_with_matching_updated_hashes(self) -> None:
        files = self._base_fixtures()
        invalid_meta = _metadata("gfql", VERSION).replace("Version: 0.63.2", "Version: 0.63.3")
        files[f"gfql-{VERSION}-py3-none-any.whl"] = _wheel_bytes("gfql", VERSION, metadata_text=invalid_meta)
        files[f"gfql-{VERSION}.tar.gz"] = _sdist_bytes("gfql", VERSION, metadata_text=invalid_meta)
        codes = _codes(self._validate(files))
        self.assertIn("version_mismatch", codes)
        self.assertNotIn("artifact_hash_mismatch", codes)

    def test_version_patch_local_and_normalization(self) -> None:
        files = self._base_fixtures()
        self.assertIn("missing_manifest_artifact", _codes(self._validate(files, version="0.63.3")))
        self.assertIn("missing_manifest_artifact", _codes(self._validate(files, version="0.63.2+local.1")))
        self.assertIn("unnormalized_version", _codes(self._validate(files, version="0.63.02")))

    def test_sdist_only_version_drift(self) -> None:
        files = self._base_fixtures()
        files[f"gfql-{VERSION}.tar.gz"] = _sdist_bytes("gfql", VERSION, version_file_text="0.63.3\n")
        self.assertIn("sdist_version_drift", _codes(self._validate(files)))

    def test_different_declared_license_files(self) -> None:
        files = self._base_fixtures()
        files[f"gfql-{VERSION}.tar.gz"] = _sdist_bytes(
            "gfql",
            metadata_text=_metadata("gfql", VERSION).replace("License-File: LICENSE", "License-File: COPYING"),
            license_entry=f"gfql-{VERSION}/COPYING",
        )
        self.assertEqual(_codes(self._validate(files)), {"wheel_sdist_metadata_mismatch"})

    def test_unsupported_wheel_compression(self) -> None:
        files = self._base_fixtures()
        with patch.object(zipfile.ZipFile, "read", side_effect=NotImplementedError("unsupported compression")):
            result = self._validate(files)
        self.assertFalse(result["valid"])
        self.assertIn("unreadable_wheel", _codes(result))

    def test_missing_typing_marker_license_and_declared_file(self) -> None:
        files = self._base_fixtures()
        files[f"gfql-{VERSION}-py3-none-any.whl"] = _wheel_bytes("gfql", VERSION, include_typing_marker=False)
        self.assertIn("missing_typing_marker", _codes(self._validate(files)))

        files = self._base_fixtures()
        files[f"gfql-{VERSION}.tar.gz"] = _sdist_bytes("gfql", VERSION, drop_license=True)
        self.assertIn("missing_declared_license_file", _codes(self._validate(files)))

        files = self._base_fixtures()
        dist = f"gfql-{VERSION}.dist-info"
        files[f"gfql-{VERSION}-py3-none-any.whl"] = _wheel_bytes(
            "gfql", VERSION, license_entry=f"{dist}/licenses/NOTICE"
        )
        self.assertIn("missing_declared_license_file", _codes(self._validate(files)))

    def test_gfql_pin_refusals(self) -> None:
        cases = (
            ("missing_base", [f'graphistry[polars]=={VERSION}; extra == "polars"'], "missing_or_duplicate_base_pin"),
            ("relaxed_base", [f"graphistry>={VERSION}", f'graphistry[polars]=={VERSION}; extra == "polars"'], "relaxed_pin"),
            (
                "conditional_base",
                [f'graphistry=={VERSION}; python_version >= "3.8"', f'graphistry[polars]=={VERSION}; extra == "polars"'],
                "conditional_base_pin",
            ),
            ("missing_polars", [f"graphistry=={VERSION}"], "missing_or_duplicate_polars_pin"),
            ("unconditional_polars", [f"graphistry=={VERSION}", f"graphistry[polars]=={VERSION}"], "polars_marker_mismatch"),
            ("wrong_polars_version", [f"graphistry=={VERSION}", 'graphistry[polars]==0.63.3; extra == "polars"'], "wrong_polars_pin_version"),
            (
                "duplicate_base",
                [f"graphistry=={VERSION}", f"graphistry=={VERSION}", f'graphistry[polars]=={VERSION}; extra == "polars"'],
                "missing_or_duplicate_base_pin",
            ),
        )
        for name, requires, expected_code in cases:
            with self.subTest(case=name):
                files = self._base_fixtures()
                meta = _metadata("gfql", VERSION, requires=requires, provides=["polars", "test"])
                files[f"gfql-{VERSION}-py3-none-any.whl"] = _wheel_bytes("gfql", VERSION, metadata_text=meta)
                files[f"gfql-{VERSION}.tar.gz"] = _sdist_bytes("gfql", VERSION, metadata_text=meta)
                self.assertIn(expected_code, _codes(self._validate(files)))

    def test_graphistry_polars_extra_and_gfql_license(self) -> None:
        files = self._base_fixtures()
        missing_req = _metadata("graphistry", VERSION).replace('Requires-Dist: polars>=1.29; extra == "polars"\n', "")
        files[f"graphistry-{VERSION}-py3-none-any.whl"] = _wheel_bytes("graphistry", VERSION, metadata_text=missing_req)
        files[f"graphistry-{VERSION}.tar.gz"] = _sdist_bytes("graphistry", VERSION, metadata_text=missing_req)
        self.assertIn("missing_graphistry_polars_requirement", _codes(self._validate(files)))

        files = self._base_fixtures()
        missing_extra = _metadata("graphistry", VERSION).replace("Provides-Extra: polars\n", "")
        files[f"graphistry-{VERSION}-py3-none-any.whl"] = _wheel_bytes("graphistry", VERSION, metadata_text=missing_extra)
        files[f"graphistry-{VERSION}.tar.gz"] = _sdist_bytes("graphistry", VERSION, metadata_text=missing_extra)
        self.assertIn("missing_graphistry_polars_provides_extra", _codes(self._validate(files)))

        files = self._base_fixtures()
        wrong_license = _metadata("gfql", VERSION).replace("License-Expression: BSD-3-Clause", "License-Expression: MIT")
        files[f"gfql-{VERSION}-py3-none-any.whl"] = _wheel_bytes("gfql", VERSION, metadata_text=wrong_license)
        files[f"gfql-{VERSION}.tar.gz"] = _sdist_bytes("gfql", VERSION, metadata_text=wrong_license)
        self.assertIn("gfql_license_mismatch", _codes(self._validate(files)))

    def test_duplicate_singleton_headers_and_duplicate_wheel_member(self) -> None:
        files = self._base_fixtures()
        dup_name = _metadata("gfql", VERSION).replace("Name: gfql\n", "Name: gfql\nName: gfql\n", 1)
        files[f"gfql-{VERSION}-py3-none-any.whl"] = _wheel_bytes("gfql", VERSION, metadata_text=dup_name)
        self.assertIn("duplicate_metadata_header", _codes(self._validate(files)))

        files = self._base_fixtures()
        buf = io.BytesIO()
        dist = f"gfql-{VERSION}.dist-info"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
                archive.writestr(f"{dist}/METADATA", _metadata("gfql", VERSION).encode())
                archive.writestr(f"{dist}/WHEEL", b"Wheel-Version: 1.0\nTag: py3-none-any\n")
                archive.writestr("gfql/__init__.py", b"raise RuntimeError('no import')\n")
                archive.writestr("gfql/py.typed", b"")
                archive.writestr(f"{dist}/licenses/LICENSE", b"BSD\n")
                archive.writestr("gfql/dup.py", b"one")
                archive.writestr("gfql/dup.py", b"two")
        files[f"gfql-{VERSION}-py3-none-any.whl"] = buf.getvalue()
        self.assertIn("duplicate_wheel_member", _codes(self._validate(files)))

    def test_wrong_package_and_unchanged_inputs_on_failure(self) -> None:
        files = self._base_fixtures()
        self._write_fixture(files)
        self._write_manifest(files)
        shutil.move(
            str(self.graphistry_dir / f"graphistry-{VERSION}-py3-none-any.whl"),
            str(self.gfql_dir / f"graphistry-{VERSION}-py3-none-any.whl"),
        )
        before = {**_snapshot(self.graphistry_dir), **_snapshot(self.gfql_dir)}
        codes = _codes(VALIDATOR.validate(self.manifest_path, self.graphistry_dir, self.gfql_dir))
        after = {**_snapshot(self.graphistry_dir), **_snapshot(self.gfql_dir)}
        self.assertIn("unexpected_file", codes)
        self.assertIn("missing_file", codes)
        self.assertEqual(before, after)

    def test_wheel_metadata_and_license_path_scoping(self) -> None:
        files = self._base_fixtures()
        files[f"gfql-{VERSION}-py3-none-any.whl"] = _wheel_bytes(
            "gfql", VERSION, wheel_text="Wheel-Version: 1.0\nTag: py2-none-any\n"
        )
        self.assertIn("wheel_tag_mismatch", _codes(self._validate(files)))

        files = self._base_fixtures()
        files[f"gfql-{VERSION}-py3-none-any.whl"] = _wheel_bytes("gfql", VERSION, include_wheel=False)
        self.assertIn("missing_wheel_metadata", _codes(self._validate(files)))

        files = self._base_fixtures()
        files[f"gfql-{VERSION}-py3-none-any.whl"] = _wheel_bytes("gfql", VERSION, license_entry="gfql/LICENSE")
        self.assertIn("missing_declared_license_file", _codes(self._validate(files)))

        files = self._base_fixtures()
        files[f"gfql-{VERSION}.tar.gz"] = _sdist_bytes(
            "gfql", VERSION, license_entry=f"gfql-{VERSION}/src/gfql/LICENSE"
        )
        self.assertIn("missing_declared_license_file", _codes(self._validate(files)))

    def test_forwarded_plugin_extras_validated_against_graphistry(self) -> None:
        extras = ("polars", "graphblas", "igraph", "networkx", "networkit")
        graphistry_requires = (
            'polars>=1.29; extra == "polars"',
            'python-graphblas>=2022.12; extra == "graphblas"',
            'graphblas-algorithms>=2023.10.0,<2024; python_version >= "3.9" and extra == "graphblas"',
            'igraph; extra == "igraph"',
            'networkx>=2.5,<4; extra == "networkx"',
            'networkit>=11.0; extra == "networkit"',
        )
        g_meta = _metadata("graphistry", VERSION, requires=graphistry_requires, provides=extras)
        q_meta = _metadata(
            "gfql",
            VERSION,
            requires=[
                f"graphistry=={VERSION}",
                *(f'graphistry[{name}]=={VERSION}; extra == "{name}"' for name in extras),
            ],
            provides=(*extras, "test"),
        )
        files = {
            f"graphistry-{VERSION}-py3-none-any.whl": _wheel_bytes("graphistry", VERSION, metadata_text=g_meta),
            f"graphistry-{VERSION}.tar.gz": _sdist_bytes("graphistry", VERSION, metadata_text=g_meta),
            f"gfql-{VERSION}-py3-none-any.whl": _wheel_bytes("gfql", VERSION, metadata_text=q_meta),
            f"gfql-{VERSION}.tar.gz": _sdist_bytes("gfql", VERSION, metadata_text=q_meta),
        }
        record = self._validate(files)
        self.assertTrue(record["valid"], record["errors"])

        g_missing = _metadata(
            "graphistry",
            VERSION,
            requires=('polars>=1.29; extra == "polars"', 'igraph; extra == "igraph"'),
            provides=("polars", "igraph"),
        )
        files[f"graphistry-{VERSION}-py3-none-any.whl"] = _wheel_bytes("graphistry", VERSION, metadata_text=g_missing)
        files[f"graphistry-{VERSION}.tar.gz"] = _sdist_bytes("graphistry", VERSION, metadata_text=g_missing)
        self.assertEqual(_codes(self._validate(files)), {"missing_graphistry_forwarded_extra"})

        g_empty = _metadata(
            "graphistry",
            VERSION,
            requires=('polars>=1.29; extra == "polars"',),
            provides=extras,
        )
        files[f"graphistry-{VERSION}-py3-none-any.whl"] = _wheel_bytes("graphistry", VERSION, metadata_text=g_empty)
        files[f"graphistry-{VERSION}.tar.gz"] = _sdist_bytes("graphistry", VERSION, metadata_text=g_empty)
        self.assertEqual(_codes(self._validate(files)), {"empty_graphistry_forwarded_extra"})

        g_full = _metadata(
            "graphistry",
            VERSION,
            requires=(*graphistry_requires, 'pytest; extra == "dev"'),
            provides=(*extras, "dev"),
        )
        boundary_cases: Tuple[Tuple[str, Sequence[str], Sequence[str], str], ...] = (
            (
                "duplicate_forwarded_extra",
                [
                    f"graphistry=={VERSION}",
                    f'graphistry[polars]=={VERSION}; extra == "polars"',
                    f'graphistry[igraph]=={VERSION}; extra == "igraph"',
                    f'graphistry[igraph]=={VERSION}; extra == "igraph"',
                ],
                ("polars", "igraph", "test"),
                "duplicate_forwarded_extra_pin",
            ),
            (
                "wrong_forwarded_version",
                [
                    f"graphistry=={VERSION}",
                    f'graphistry[polars]=={VERSION}; extra == "polars"',
                    'graphistry[igraph]==0.63.3; extra == "igraph"',
                ],
                ("polars", "igraph", "test"),
                "wrong_forwarded_extra_pin_version",
            ),
            (
                "relaxed_forwarded_pin",
                [
                    f"graphistry=={VERSION}",
                    f'graphistry[polars]=={VERSION}; extra == "polars"',
                    f'graphistry[igraph]>={VERSION}; extra == "igraph"',
                ],
                ("polars", "igraph", "test"),
                "relaxed_pin",
            ),
            (
                "marker_mismatch_compound",
                [
                    f"graphistry=={VERSION}",
                    f'graphistry[polars]=={VERSION}; extra == "polars"',
                    f'graphistry[igraph]=={VERSION}; extra == "igraph" or extra == "polars"',
                ],
                ("polars", "igraph", "test"),
                "forwarded_extra_marker_mismatch",
            ),
            (
                "marker_missing",
                [
                    f"graphistry=={VERSION}",
                    f'graphistry[polars]=={VERSION}; extra == "polars"',
                    f"graphistry[igraph]=={VERSION}",
                ],
                ("polars", "igraph", "test"),
                "forwarded_extra_marker_mismatch",
            ),
            (
                "marker_noncanonical_case",
                [
                    f"graphistry=={VERSION}",
                    f'graphistry[polars]=={VERSION}; extra == "POLARS"',
                ],
                ("polars", "test"),
                "polars_marker_mismatch",
            ),
            (
                "missing_gfql_polars_provides_extra",
                [
                    f"graphistry=={VERSION}",
                    f'graphistry[polars]=={VERSION}; extra == "polars"',
                ],
                ("test",),
                "missing_polars_provides_extra",
            ),
            (
                "missing_gfql_provides_extra",
                [
                    f"graphistry=={VERSION}",
                    f'graphistry[polars]=={VERSION}; extra == "polars"',
                    f'graphistry[igraph]=={VERSION}; extra == "igraph"',
                ],
                ("polars", "test"),
                "missing_forwarded_provides_extra",
            ),
            (
                "orphan_gfql_provides_extra",
                [
                    f"graphistry=={VERSION}",
                    f'graphistry[polars]=={VERSION}; extra == "polars"',
                ],
                ("polars", "igraph", "test"),
                "orphan_gfql_provides_extra",
            ),
            (
                "noncanonical_provides_extra",
                [
                    f"graphistry=={VERSION}",
                    f'graphistry[polars]=={VERSION}; extra == "polars"',
                ],
                ("POLARS", "test"),
                "noncanonical_provides_extra",
            ),
            (
                "disallowed_internal_extra",
                [
                    f"graphistry=={VERSION}",
                    f'graphistry[polars]=={VERSION}; extra == "polars"',
                    f'graphistry[dev]=={VERSION}; extra == "dev"',
                ],
                ("polars", "dev", "test"),
                "disallowed_forwarded_extra",
            ),
            (
                "noncanonical_extra_case",
                [
                    f"graphistry=={VERSION}",
                    f'graphistry[polars]=={VERSION}; extra == "polars"',
                    f'graphistry[GraphBLAS]=={VERSION}; extra == "graphblas"',
                ],
                ("polars", "graphblas", "test"),
                "noncanonical_graphistry_extra",
            ),
            (
                "multi_extra_rejected",
                [
                    f"graphistry=={VERSION}",
                    f'graphistry[polars]=={VERSION}; extra == "polars"',
                    f'graphistry[igraph,networkx]=={VERSION}; extra == "igraph"',
                ],
                ("polars", "igraph", "test"),
                "unexpected_graphistry_extra",
            ),
            (
                "unexpected_unconditional_dep",
                [
                    f"graphistry=={VERSION}",
                    f'graphistry[polars]=={VERSION}; extra == "polars"',
                    "evil-pkg>=0",
                ],
                ("polars", "test"),
                "unexpected_gfql_dependency",
            ),
            (
                "unexpected_forwarded_extra_dep",
                [
                    f"graphistry=={VERSION}",
                    f'graphistry[polars]=={VERSION}; extra == "polars"',
                    f'graphistry[igraph]=={VERSION}; extra == "igraph"',
                    'evil-pkg>=0; extra == "igraph"',
                ],
                ("polars", "igraph", "test"),
                "unexpected_gfql_dependency",
            ),
            (
                "unexpected_or_test_dep",
                [
                    f"graphistry=={VERSION}",
                    f'graphistry[polars]=={VERSION}; extra == "polars"',
                    'evil-pkg>=0; extra == "polars" or extra == "test"',
                ],
                ("polars", "test"),
                "unexpected_gfql_dependency",
            ),
            (
                "unexpected_uppercase_test_dep",
                [
                    f"graphistry=={VERSION}",
                    f'graphistry[polars]=={VERSION}; extra == "polars"',
                    'evil-pkg>=0; extra == "TEST"',
                ],
                ("polars", "test"),
                "unexpected_gfql_dependency",
            ),
            (
                "unicode_escape_polars_marker",
                [
                    f"graphistry=={VERSION}",
                    rf'graphistry[polars]=={VERSION}; extra == "p\u006flars"',
                ],
                ("polars", "test"),
                "polars_marker_mismatch",
            ),
            (
                "unicode_escape_test_dep",
                [
                    f"graphistry=={VERSION}",
                    f'graphistry[polars]=={VERSION}; extra == "polars"',
                    r'evil-pkg>=0; extra == "t\u0065st"',
                ],
                ("polars", "test"),
                "unexpected_gfql_dependency",
            ),
            (
                "invalid_gfql_requirement",
                [
                    f"graphistry=={VERSION}",
                    f'graphistry[polars]=={VERSION}; extra == "polars"',
                    "not a valid === requirement !!!",
                ],
                ("polars", "test"),
                "invalid_requirement",
            ),
        )
        for name, q_reqs, q_provides, expected_code in boundary_cases:
            with self.subTest(case=name):
                case_q = _metadata("gfql", VERSION, requires=q_reqs, provides=q_provides)
                case_files = {
                    f"graphistry-{VERSION}-py3-none-any.whl": _wheel_bytes(
                        "graphistry", VERSION, metadata_text=g_full
                    ),
                    f"graphistry-{VERSION}.tar.gz": _sdist_bytes("graphistry", VERSION, metadata_text=g_full),
                    f"gfql-{VERSION}-py3-none-any.whl": _wheel_bytes("gfql", VERSION, metadata_text=case_q),
                    f"gfql-{VERSION}.tar.gz": _sdist_bytes("gfql", VERSION, metadata_text=case_q),
                }
                self.assertIn(expected_code, _codes(self._validate(case_files)))

    def test_graphistry_marker_ast_is_host_independent_and_rejects_bypasses(self) -> None:
        host_env_extras = ("polars", "wincolor", "cfg", "grp", "alt", "narrow", "mem", "foo-bar")
        g_meta = _metadata(
            "graphistry",
            VERSION,
            requires=(
                'polars>=1.29; extra == "polars" ',
                'colorama>=0.4; sys_platform == "win32" and extra == "wincolor"\t',
                'tomli>=2; python_version < "3.11" and extra == "cfg"',
                'pkg; "dev" in dependency_groups and extra == "grp"',
                'pkg2; ("linux" not in sys_platform and "alt" == extra) or extra == "alt"',
                'pkg3; extra == "narrow" and extra != "polars"',
                'pkg4; extra == "mem" and extra in "MEM polars"',
                'pkg5; extra == "foo_bar" and extra in "foo_bar"',
            ),
            provides=host_env_extras,
        )
        q_meta = _metadata(
            "gfql",
            VERSION,
            requires=[
                f"graphistry=={VERSION}",
                *(f'graphistry[{name}]=={VERSION}; extra == "{name}"' for name in host_env_extras),
            ],
            provides=(*host_env_extras, "test"),
        )
        files = {
            f"graphistry-{VERSION}-py3-none-any.whl": _wheel_bytes("graphistry", VERSION, metadata_text=g_meta),
            f"graphistry-{VERSION}.tar.gz": _sdist_bytes("graphistry", VERSION, metadata_text=g_meta),
            f"gfql-{VERSION}-py3-none-any.whl": _wheel_bytes("gfql", VERSION, metadata_text=q_meta),
            f"gfql-{VERSION}.tar.gz": _sdist_bytes("gfql", VERSION, metadata_text=q_meta),
        }
        record = self._validate(files)
        self.assertTrue(record["valid"], record["errors"])

        depth_ok = "(" * 64 + 'extra == "ghost"' + ' or extra == "b")' * 64
        depth_over = "(" * 65 + 'extra == "ghost"' + ' or extra == "b")' * 65
        self.assertEqual(VALIDATOR._marker_positive_extras(depth_ok), frozenset({"ghost", "b"}))
        self.assertEqual(VALIDATOR._marker_positive_extras(depth_over), frozenset())

        for expr, expected_extras in (
            ('extra == "other-sentinel"', frozenset({"other-sentinel"})),
            ('extra == "ghost" and extra <= "ghost" and extra >= "ghost"', frozenset({"ghost"})),
            ('extra == "ghost" and extra > "aaa"', frozenset({"ghost"})),
            ('extra == "ghost" and extra < "aaa"', frozenset()),
            ('extra == "ghost" and extra < "Z"', frozenset({"ghost"})),
            ('extra == "v2" and extra < "v10"', frozenset()),
            ('extra == "v10" and extra < "v2"', frozenset()),
            ('extra == "v1" and extra != "1"', frozenset()),
            ('extra == "a  b" and extra == "a b"', frozenset()),
        ):
            with self.subTest(expr=expr):
                self.assertEqual(VALIDATOR._marker_positive_extras(expr), expected_extras)

        for malformed in (
            '(extra == "ghost"',
            '((extra == "ghost"',
            'extra == "ghost" and ()',
            'extra == "ghost" and extra',
            'extra == "ghost" extra == "b"',
        ):
            with self.subTest(malformed=malformed):
                self.assertEqual(VALIDATOR._marker_positive_extras(malformed), frozenset())

        deep_nested = "(" * 350 + 'extra == "ghost"' + ' or extra == "b")' * 350
        self.assertEqual(VALIDATOR._marker_positive_extras(deep_nested), frozenset())

        class _RecursiveMarker:
            def __str__(self) -> str:
                raise RecursionError("simulated marker format recursion")

        fake_req = VALIDATOR.Requirement("decoy")
        fake_req.marker = _RecursiveMarker()
        self.assertIsNone(VALIDATOR._marker_text(fake_req))

        bypass_cases = (
            ("neq_sentinel", 'decoy; extra != "__none__"'),
            ("or_unconditional", 'decoy; extra == "ghost" or python_version >= "3.0"'),
            ("or_neq_sentinel", 'decoy; extra == "ghost" or extra != "__none__"'),
            ("or_tautology", 'decoy; extra == "ghost" or extra != "ghost"'),
            ("or_lt_broad", 'decoy; extra == "ghost" or extra < "zzzz"'),
            ("or_gt_broad", 'decoy; extra == "ghost" or extra > "zzzz"'),
            ("or_not_in", 'decoy; extra == "ghost" or "___" not in extra'),
            ("or_in_list", 'decoy; extra == "ghost" or extra in "ghost polars"'),
            ("or_neq_with_and_env", 'decoy; (extra == "ghost" or extra != "polars") and python_version >= "3.0"'),
            ("or_arbitrary_eq", 'decoy; extra == "ghost" or extra === "polars"'),
            ("or_empty_extra", 'decoy; extra == "ghost" or extra == ""'),
            ("and_contradictory_neq_bare", 'decoy; extra == "ghost" or (extra != "ghost" and extra != "")'),
            ("contradictory_and", 'decoy; extra == "ghost" and extra == "polars"'),
            ("self_contradictory_neq", 'decoy; extra == "ghost" and extra != "ghost"'),
            ("dead_or_branch", 'decoy; (extra == "ghost" and extra != "ghost") or extra == "polars"'),
            ("mixed_ordering_op", 'decoy; extra == "ghost" and extra < "ghost"'),
            ("mixed_in_contradiction", 'decoy; extra == "ghost" and "g" not in extra'),
            ("mixed_case_gt_contradiction", 'decoy; extra == "ghost" and extra > "Z"'),
            ("mixed_case_not_in_contradiction", 'decoy; extra == "ghost" and "GHOST" not in extra'),
            ("mixed_underscore_lt_contradiction", 'decoy; extra == "foo-bar" and extra < "foo_bar"'),
            ("unicode_escape_neq_contradiction", r'decoy; extra == "ghost" and extra != "gh\u006fst"'),
            ("hex_escape_neq_contradiction", r'decoy; extra == "ghost" and extra != "gh\x6fst"'),
            ("mixed_arbitrary_eq", 'decoy; extra == "ghost" and extra === "ghost"'),
            ("self_extra_op", 'decoy; extra == "ghost" or extra == extra'),
        )
        q_ghost = _metadata(
            "gfql",
            VERSION,
            requires=[
                f"graphistry=={VERSION}",
                f'graphistry[polars]=={VERSION}; extra == "polars"',
                f'graphistry[ghost]=={VERSION}; extra == "ghost"',
            ],
            provides=("polars", "ghost", "test"),
        )
        for name, bad_req in bypass_cases:
            with self.subTest(case=name):
                g_bypass = _metadata(
                    "graphistry",
                    VERSION,
                    requires=('polars>=1.29; extra == "polars"', bad_req),
                    provides=("polars", "ghost"),
                )
                case_files = {
                    f"graphistry-{VERSION}-py3-none-any.whl": _wheel_bytes(
                        "graphistry", VERSION, metadata_text=g_bypass
                    ),
                    f"graphistry-{VERSION}.tar.gz": _sdist_bytes("graphistry", VERSION, metadata_text=g_bypass),
                    f"gfql-{VERSION}-py3-none-any.whl": _wheel_bytes("gfql", VERSION, metadata_text=q_ghost),
                    f"gfql-{VERSION}.tar.gz": _sdist_bytes("gfql", VERSION, metadata_text=q_ghost),
                }
                self.assertEqual(_codes(self._validate(case_files)), {"empty_graphistry_forwarded_extra"})

        g_deep = _metadata(
            "graphistry",
            VERSION,
            requires=('polars>=1.29; extra == "polars"', f"decoy; {deep_nested}"),
            provides=("polars", "ghost"),
        )
        deep_files = {
            f"graphistry-{VERSION}-py3-none-any.whl": _wheel_bytes("graphistry", VERSION, metadata_text=g_deep),
            f"graphistry-{VERSION}.tar.gz": _sdist_bytes("graphistry", VERSION, metadata_text=g_deep),
            f"gfql-{VERSION}-py3-none-any.whl": _wheel_bytes("gfql", VERSION, metadata_text=q_ghost),
            f"gfql-{VERSION}.tar.gz": _sdist_bytes("gfql", VERSION, metadata_text=q_ghost),
        }
        deep_codes = _codes(self._validate(deep_files))
        self.assertIn("empty_graphistry_forwarded_extra", deep_codes)
        self.assertTrue(deep_codes <= {"empty_graphistry_forwarded_extra", "invalid_requirement"})


if __name__ == "__main__":
    unittest.main()
