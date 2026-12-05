import importlib.util
from pathlib import Path

GUARD_PATH = Path(__file__).resolve().parents[2] / "bin/ci/ci_print_guard.py"
SPEC = importlib.util.spec_from_file_location("ci_print_guard", GUARD_PATH)
assert SPEC is not None and SPEC.loader is not None
GUARD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GUARD)


def test_collect_print_counts_only_counts_bare_calls(tmp_path: Path) -> None:
    library = tmp_path / "graphistry"
    (library / "tests").mkdir(parents=True)
    (library / "module.py").write_text(
        'print("stdout")\nobj.print("method")\ntext = "print(\\\"not a call\\\")"\n',
        encoding="utf-8",
    )
    (library / "tests" / "test_module.py").write_text("print('test')\n", encoding="utf-8")

    counts = GUARD.collect_print_counts(library)

    assert counts == {"graphistry/module.py": 1}


def test_check_counts_fails_only_on_per_file_growth() -> None:
    current = {"graphistry/old.py": 2, "graphistry/new.py": 1}
    baseline = {"graphistry/old.py": 2}

    assert GUARD.check_counts(current, baseline) == [
        "graphistry/new.py: 1 bare print() calls (baseline 0)"
    ]


def test_logger_format_rules_are_selected() -> None:
    config_path = Path(__file__).resolve().parents[2] / "pyproject.toml"
    config = config_path.read_text(encoding="utf-8")
    assert '"PLE1205"' in config
    assert '"PLE1206"' in config
