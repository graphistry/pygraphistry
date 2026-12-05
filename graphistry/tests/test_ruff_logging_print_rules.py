import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import List

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("ruff") is None, reason="ruff is not installed"
)

SNIPPET = '''import logging

logger = logging.getLogger(__name__)


def report(rows: list) -> None:
    logger.debug(" - Batch has", len(rows), "nodes")
    logger.info("%s of %s", len(rows))
    print("done")
'''


def ruff_codes(as_path: str) -> List[str]:
    proc = subprocess.run(
        [
            sys.executable, "-m", "ruff", "check", "--no-fix", "--quiet",
            "--output-format=json", "--stdin-filename", as_path, "-",
        ],
        input=SNIPPET,
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        check=False,
    )
    assert proc.returncode in (0, 1), proc.stderr
    return sorted(d["code"] for d in json.loads(proc.stdout or "[]"))


def test_library_code_flags_bad_logger_args_and_print() -> None:
    assert ruff_codes("graphistry/_ruff_probe.py") == ["PLE1205", "PLE1206", "T201"]


def test_tests_may_print_but_logger_args_are_still_checked() -> None:
    assert ruff_codes("graphistry/tests/_ruff_probe.py") == ["PLE1205", "PLE1206"]


def test_cli_entry_point_may_print() -> None:
    assert ruff_codes("graphistry/devschemas/export.py") == ["PLE1205", "PLE1206"]
