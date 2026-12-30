# Common First-Review Pitfalls & CI Triage (Reference)

Loaded on demand from `.agents/skills/contribute/SKILL.md` before every first push (Python 3.9/3.10, core/layout minimal-python optional deps, >=80% changed-line coverage, Polars/GFQL/caching/fast-routes, new public parameters, file conversions, non-Bash lint commands, and CI triage).

## Non-Bash / Windows lint commands

Run from the repository root when Bash is unavailable:

```bash
ruff check graphistry
python bin/ci/ci_type_hygiene_guard.py
python bin/ci/ci_comment_density_guard.py
python bin/ci/ci_gpu_gate_audit.py
python bin/ci/ci_cypher_surface_guard.py
```

## Common first-review pitfalls (check before pushing)

- **Base branch:** always target `develop` (targeting `master` fails lint/mypy on older errors already fixed on `develop`).
- **Polars test registration:** any new or moved test file that imports or parametrizes `polars` must be listed in `POLARS_TEST_FILES` in `bin/test-polars.sh` (`pytest graphistry/tests/compute/gfql/test_polars_lane_completeness.py`).
- **New GFQL fast routes:** register the helper in `graphistry/tests/compute/gfql/routes/switch.py`, add a `ROUTES` entry with its admission predicate in `routes/test_route_harness.py`, and register the shape table your tests use through `routes/registry.py`, so the shared corpus and the routes-off replay both reach it.
- **Python 3.9/3.10 & Polars <1.29 compatibility:** avoid Python 3.11+ `re` syntax (possessive quantifiers `a*+`, atomic groups `(?>...)`) without a `sys.version_info >= (3, 11)` guard, and keep Polars calls compatible with Polars 1.21+ (no unconditional `engine='streaming'` or `round(mode=...)`).
- **Minimal-python & coverage baselines:** tests in core/layout suites must not require optional packages (`igraph`, `scipy`, `sklearn`) without `pytest.importorskip(...)` or a pure-Python fallback; cover every new branch so `changed-line-coverage` (>= 80%) passes, and keep `bin/ci/ci_cypher_surface_guard.py` and `bin/ci/ci_type_hygiene_guard.py` green.
- **Polars `LazyFrame`, null/`NaN`, and cache safety:** treat `pl.LazyFrame` as a first-class input datatype (do not call `len()` or eagerly `.collect()` full scans where lazy plans work); test null IDs and float `NaN` predicates/group keys across engines; use `endpoint_isin(...)` instead of raw `.isin(...)` on node/edge IDs; and follow the 4-tier GFQL caching contract:
  - `ContextVar` is strictly for single-query / lowering scope (always token-reset), never cross-query graph stats.
  - Per-query `cache_store` (or query-scoped `ContextVar`) deduplicates repeated scans within one `gfql()` call.
  - `Plottable._gfql_index_registry` (`get_registry(g)`) is the canonical home for cross-query data-dependent graph/column stats (`ColStatsFact`, `NodeIdIndex`, `DegreeFact`, etc.); never `setattr` ad-hoc caches onto `Plottable`.
  - Process-global memos (registered in `cache_registry.py`) must not cache cross-query data-value properties of mutable frames (pandas/cuDF) keyed only by `id(df)` + `(height, dtype)` because in-place edits silently break `g.drop_index()` and `graphistry.nodes(df)` recovery (`test_documented_recovery_from_in_place_mutation`). Add stateful positive/negative mutation and reset tests for any caching or index-fact change.

## New public parameters

Show a minimal call and short example result. State which local and remote forms support it, what happens when omitted, and any extra execution cost or sensitive output. Identify unavailable environments so maintainers can pick up those checks.

## File conversions

Compare values, types, column names, and row order after serialization. Include an empty result, a limit inside one partition, and a limit crossing partitions. If a device is unavailable, submit only the independently testable CPU preparation.

## When CI reports several failures

- When syncing with `develop`, check the base branch and compare changed files again (a previous green run covers only the earlier commit). If a job was cancelled, look for a replacement run on the latest commit before changing code.
- Start with the earliest failing prerequisite on your latest commit; include the first failing job link and the local command you tried. If a coverage job cannot download a report, check whether the producer test job ran and uploaded it—a missing report alone does not identify an untested line; flag missing infrastructure for maintainers.
- For a failed test, report expected vs actual result, exact test name, Python/engine versions, and link the run if you cannot read logs so a maintainer can retrieve the first failure.
