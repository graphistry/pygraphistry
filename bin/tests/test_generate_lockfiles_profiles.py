from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "generate-lockfiles.sh"
REPO_ROOT = SCRIPT.parent.parent
PROFILE_DEFS = re.findall(r'^\s+"([^:]+):[^"\n]*"$', SCRIPT.read_text(encoding="utf-8"), re.MULTILINE)


class GenerateLockfilesProfileTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        stub_bin = self.root / "stub-bin"
        stub_bin.mkdir()
        uv = stub_bin / "uv"
        uv.write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            '[[ "${1:-}" == pip && "${2:-}" == compile ]] || exit 64\n'
            "shift 2\n"
            'output=""\n'
            "while (($#)); do\n"
            '  if [[ "$1" == -o ]]; then output="$2"; shift 2; else shift; fi\n'
            "done\n"
            '[[ -n "$output" ]] || exit 65\n'
            'mkdir -p "$(dirname "$output")"\n'
            "printf '# stub lock\\n' > \"$output\"\n",
            encoding="utf-8",
        )
        uv.chmod(0o755)
        self.env = os.environ.copy()
        self.env["PATH"] = f"{stub_bin}{os.pathsep}{self.env['PATH']}"
        self.env["COOLDOWN_DAYS"] = "0"
        self.env.pop("UV_EXCLUDE_NEWER", None)
        self.env.pop("EXCLUDE_NEWER", None)

    def run_generator(self, output_dir: Path, profile: str | None) -> subprocess.CompletedProcess[str]:
        env = self.env.copy()
        env["OUTPUT_DIR"] = str(output_dir)
        env.pop("PROFILES", None)
        if profile is not None:
            env["PROFILES"] = profile
        return subprocess.run(
            ["bash", str(SCRIPT)],
            cwd=REPO_ROOT,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )

    def assert_profile_succeeds(self, profile: str, suffix: str) -> None:
        output_dir = self.root / suffix
        result = self.run_generator(output_dir, profile)
        self.assertEqual(result.returncode, 0, msg=f"{profile} failed:\n{result.stdout}")
        self.assertTrue(
            list(output_dir.glob(f"{profile}-py*.lock")),
            msg=f"{profile} did not invoke the stub uv compiler:\n{result.stdout}",
        )

    def test_each_declared_profile_and_default_profile_set_succeeds(self) -> None:
        self.assertEqual(len(PROFILE_DEFS), 21, "update expected profile count when PROFILE_DEFS changes")
        self.assertIn("test-cpu-graph-plugins", PROFILE_DEFS)
        self.assertIn("test-umap", PROFILE_DEFS)
        for profile in PROFILE_DEFS:
            with self.subTest(profile=profile):
                self.assert_profile_succeeds(profile, f"single-{profile}")

        default_output = self.root / "default-all"
        result = self.run_generator(default_output, None)
        self.assertEqual(result.returncode, 0, msg=f"default all-profile run failed:\n{result.stdout}")
        for profile in PROFILE_DEFS:
            self.assertTrue(
                list(default_output.glob(f"{profile}-py*.lock")),
                msg=f"default profile run skipped {profile}:\n{result.stdout}",
            )


if __name__ == "__main__":
    unittest.main()
