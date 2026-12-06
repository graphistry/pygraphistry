import importlib.util
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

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


# The modules exempt from T201 in pyproject.toml, with their print() counts when the rule was added.
PRINT_BASELINE: Dict[str, int] = {
    "graphistry/PlotterBase.py": 1,
    "graphistry/ai_utils.py": 2,
    "graphistry/arrow_uploader.py": 4,
    "graphistry/compute/cluster.py": 2,
    "graphistry/feature_utils.py": 2,
    "graphistry/features.py": 3,
    "graphistry/hyper_dask.py": 3,
    "graphistry/layout/circle.py": 1,
    "graphistry/layout/graph/graph.py": 1,
    "graphistry/networks.py": 3,
    "graphistry/nodexlistry.py": 2,
    "graphistry/plugins/kusto.py": 1,
    "graphistry/pygraphistry.py": 13,
    "graphistry/tigeristry.py": 1,
}


def test_print_baseline_does_not_grow() -> None:
    proc = subprocess.run(
        [
            sys.executable, "-m", "ruff", "check", "--isolated", "--select", "T201",
            "--no-fix", "--quiet", "--output-format=json", *PRINT_BASELINE,
        ],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        check=False,
    )
    assert proc.returncode in (0, 1), proc.stderr
    found = Counter(
        Path(d["filename"]).resolve().relative_to(REPO_ROOT).as_posix()
        for d in json.loads(proc.stdout or "[]")
    )
    grown = {
        path: f"{found[path]} > {cap}" for path, cap in PRINT_BASELINE.items() if found[path] > cap
    }
    assert not grown, f"new print() in grandfathered modules, use logging instead: {grown}"
