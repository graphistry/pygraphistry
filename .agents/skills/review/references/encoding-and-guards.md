# Encoding, Typing, Comments & Static Guards (Reference)

Loaded on demand from `.agents/skills/review/SKILL.md` when reviewing Python diffs, comments, typing hygiene, or lint guards.

- **Names, tests, structure — not prose (`bin/ci/ci_comment_density_guard.py`):** delete block narration (extract a named helper), why-this-fix or standalone issue-number rationales (the pin's test name carries it; an issue ref may stay as a trailing tag on a code line), perf/complexity/benchmark claims (belong in `pyg-bench`), and signature restatements. A comment run is **one line** (`bin/lint.sh` flags multi-line runs); a keep must state a constraint no name or test can express (*defensible* is not the bar; doubtful keeps delete).
- **Type hygiene (`bin/ci/ci_type_hygiene_guard.py`):** replace `Any` over a known domain with the real alias; restructure instead of adding `# type: ignore` or `# hygiene-ok` (grandfathered debt only); replace `cast()` with `isinstance` narrowing. Every added line containing `hasattr`/`getattr`/`setattr`, `__module__`/`__dict__`/`type(x).__name__` sniffing (when the name is tested), `except AttributeError`, `vars()`, bare `# type: ignore` (no error code), `object` annotation (except `TypeGuard`-returning functions), `Any`, `cast()`, or `# hygiene-ok` is a finding. "No growth" is not enough—touched files should go down.
- **Explicit exceptions over `assert`:** Python strips `assert` under `-O`. Keep `assert` in tests; flag new production `assert` statements enforcing runtime contracts, performing required work, or hiding invalid user input (distinguish optional debug invariants from required checks; verify validation errors under `-O` when changing checks).
- **Structured control-flow signals:** runtime code, tests, and prompt-routing logic must check structured signals (`code`, context keys like `field`/`value`, AST/symbol kinds, stable binding metadata) — never hardcoded message-substring matching.
- **Logging, not `print()`:** under `graphistry/`, ruff rejects bare `print()` (`T201`) and print-style `logger.*` args (`PLE1205`/`PLE1206`); `PRINT_BASELINE` in `graphistry/tests/test_ruff_logging_print_rules.py` caps legacy prints (raising the cap requires a reason).
- **Self-review before push & comment anchors:** run this diff scan on `<base>..HEAD` and pass these rules in subagent briefs; re-fetch review comments before marking threads addressed (anchors are per-commit `commit_id`/`original_line`, and remediation commits get reviewed too):

```bash
git diff <base>..HEAD -- 'graphistry/**/*.py' ':!graphistry/tests/**' \
  | grep -nE '^\+\s*#|^\+.*(\bAny\b|type: ignore|hygiene-ok|cast\()' | grep -v 'from typing import'
```
