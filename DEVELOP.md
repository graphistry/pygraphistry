# Development Setup

Who this is for: people and coding agents alike. It is the reference for setup, test commands, CI and release, not the place to start a contribution: a person starts at [CONTRIBUTING.md](CONTRIBUTING.md), an agent at `.agents/skills/contribute/SKILL.md` and [AGENTS.md](https://github.com/graphistry/pygraphistry/blob/develop/AGENTS.md). See also [ARCHITECTURE.md](ARCHITECTURE.md).

Development is setup for local native and containerized Python coding & testing, and with automatic GitHub Actions for CI + CD. The server tests are like the local ones, except against a wider test matrix of environments.

## LFS

We are starting to use git lfs for data:

```bash
# install git lfs: os-specific commands below
git lfs install
git lfs checkout
```

### git lfs: ubuntu

```bash
curl -s https://packagecloud.io/install/repositories/github/git-lfs/script.deb.sh | sudo bash
sudo apt-get install git-lfs
```

## Docker

### Install

```bash
cd docker && docker compose build && docker compose up -d
```

For just CPU tests, you can focus on `test-cpu` and use the run instructions below:

```bash
cd docker && docker compose build test-cpu
```


### Run local tests without rebuild

Containerized call to `pytest` for CPU + GPU modes:

```bash
cd docker

# cpu - pandas
./test-cpu-local.sh

# cpu - fast & targeted
WITH_LINT=0 WITH_TYPECHECK=0 WITH_BUILD=0 ./test-cpu-local.sh graphistry/tests/test_hyper_dask.py::TestHypergraphPandas::test_hyper_to_pa_mixed2

# gpu - pandas, cudf, dask, dask_cudf; test only one file
./test-gpu-local.sh graphistry/tests/test_hyper_dask.py
```

Connector tests (currently neo4j-only): `cd docker && WITH_NEO4J=1 ./test-cpu-local.sh` (optional `WITH_SUDO=" "`)

* Will start a local neo4j (docker) then enable+run tests against it

Remote Graphistry integration tests are opt-in because they require a live server and credentials:

```bash
TEST_REMOTE_INTEGRATION=1 \
GRAPHISTRY_API_TOKEN=<jwt> \
python -m pytest graphistry/tests/compute/test_chain_let_remote_integration.py
```

Use `GRAPHISTRY_USERNAME`/`GRAPHISTRY_PASSWORD` instead of `GRAPHISTRY_API_TOKEN` when token auth is not available. For service-account style authentication in application code, prefer `personal_key_id` + `personal_key_secret`. Optional env vars: `GRAPHISTRY_SERVER` and `GRAPHISTRY_TEST_DATASET_ID`.


## Docs

Automatically build via ReadTheDocs from inline definitions.

To manually build, see `docs/`.

## Ignore files

You may need to add ignore rules:

* ruff: pyproject.toml (or bin/lint.sh)
* mypi: mypi.ini
* sphinx: docs/source/conf.py

## Remote

Some databases like Neptune can be easier via cloud editing, especially within Jupyter:

```bash
git clone https://github.com/graphistry/pygraphistry.git
git checkout origin/my_branch
pip install --user -e .
git diff
```

and

```python
import logging
logging.basicConfig(level=logging.DEBUG)

import graphistry
graphistry.__version__
```

## CI

GitHub Actions: See `.github/workflows`

CI runs on every pull request from a branch in this repository and updates it. A pull request from a fork waits for a maintainer to approve the workflows before any job runs; see [CONTRIBUTING.md](CONTRIBUTING.md).

### Cypher Surface Growth Guard

CI includes `cypher-frontend-surface-guard`, which enforces bounded growth for:

- `graphistry/compute/gfql/cypher/lowering.py` total line count
- `CompiledCypherQuery`, `CompiledGraphBinding`, `CompiledCypherGraphQuery` dataclass field/property counts

Guard implementation + baseline:

- Script: `bin/ci/ci_cypher_surface_guard.py`
- Baseline: `bin/ci/ci_cypher_surface_guard_baseline.json`

If growth is intentional, regenerate baseline in your branch and include explicit PR rationale:

```bash
python bin/ci/ci_cypher_surface_guard.py --write-baseline
```

Then commit both code changes and baseline update together.

The Cypher-surface and GPU-gate audits also run from `./bin/lint.sh` by default;
set `LINT_QUICK_GUARDS=0` to skip only those two quick checks.

### Type Hygiene Guard

`bin/lint.sh` (run by the `python-lint-types` matrix on py3.8-3.14) runs
`bin/ci/ci_type_hygiene_guard.py`, a stdlib-only AST check over `graphistry/`
(tests excluded, matching `mypy.ini`). It exists to catch the defect classes
that keep coming back in code review, so a reviewer does not have to.

| Check | What it flags |
|---|---|
| `missing-annotations` | a parameter or return without a type annotation (same ground as ruff `ANN001/002/003/201/202/204/205/206`) |
| `explicit-any` | `Any` anywhere inside an annotation |
| `explicit-cast` | a `cast(...)` call |
| `bare-generic` | unsubscripted `list` / `dict` / `List` / `Dict` / ... in an annotation |
| `plottable-setattr` | `setattr()` onto a parameter annotated as a `Plottable` |
| `plottable-attr-write` | `param.attr = ...` onto a parameter annotated as a `Plottable` |
| `vocab-str-param` | a closed-vocabulary parameter (`table`, `kind`, `direction`, `how`, `mode`, `engine`) annotated as plain `str` |
| `dynamic-attr` | a call to the builtin `hasattr`, `getattr` (two or three arguments) or `setattr`: an untyped attribute probe mypy cannot narrow. A `setattr` already reported as `plottable-setattr` is counted once, there. A method named `.getattr()` and a file that defines its own `getattr` are not flagged. Also counted: `.__module__` / `.__dict__` access, `type(x).__name__` / `x.__class__.__name__` when the name is tested (compared, used as a lookup key, matched on, or prefix-tested; passing it to an error message or log is not counted), `vars()` and `except AttributeError`. Use `isinstance`, the typed guards in `graphistry/Engine.py`, or a `Protocol` instead |
| `bare-type-ignore` | a `# type: ignore` comment with no error code, which silences every error on its line. Write `# type: ignore[code]`, or fix the typing |
| `object-annotation` | `object` as a whole parameter or return annotation, or a member of a top-level `Optional` / `Union` / `|` (accepts anything, narrows nothing); `Dict[str, object]` and other nested uses are not counted. Use the real type, a `Protocol` or a `TypeVar`; a function that returns a `TypeGuard` / `TypeIs` is exempt |

Enforcement is a **per-file count ratchet** against
`bin/ci/ci_type_hygiene_baseline.json`: a file may not gain findings, and a file
absent from the baseline must have zero. Existing debt is grandfathered, new and
moved code is not.

```bash
./bin/ci/ci_type_hygiene_guard.py             # what CI runs
./bin/ci/ci_type_hygiene_guard.py --report    # totals per check
./bin/ci/ci_type_hygiene_guard.py --list plottable-setattr
./bin/ci/ci_type_hygiene_guard.py --strict    # show files that improved; time to retighten
```

Instead of `hasattr` / `getattr` / `setattr`, use the typed helpers in `graphistry/Engine.py`
(`is_series_like`, `is_cudf_series`, `is_polars_series`, `is_polars_df`), `isinstance`, or a
`Protocol`, so mypy can narrow the value. `__module__` string sniffing is not part of the check
and stays a review item. Suppress a probe only when no typed form exists:

```python
if hasattr(frame, "to_pandas"):  # hygiene-ok: dynamic-attr -- third-party frame with no common base
```

When a finding is genuinely correct, annotate that line and say why:

```python
setattr(res, f"_{kind}_dbscan", dbscan)  # hygiene-ok: plottable-setattr -- res is a fresh copy
```

Do **not** raise a cap with `--update-baseline` to make a new finding go away.
Lowering caps after fixing debt is the intended use; commit the code change and
the baseline update together.

### Mypy Ratchet

The `python-lint-types` matrix (Python 3.8–3.14) runs
`bin/ci/ci_mypy_guard.py` after the lockfile install. The guard runs
`./bin/typecheck.sh`, the same entrypoint a local check uses, which delegates to
`bin/mypy.sh`. That runner prefers the activated project venv's mypy, so the
pinned `numpy`, `pandas` and `pandas-stubs` are visible, and falls back to
`uvx mypy` only in a bare shell with no project mypy. An isolated `uvx`
environment leaves those imports untyped and makes the gate pass vacuously
(issue #2495). Activate the project venv before running either script; do not add
a separate `mypy` invocation to CI.

Enforcement is a **per-file, per-Python-version ratchet** against
`bin/ci/ci_mypy_baseline.json`: a file may not gain errors, and a file absent
from the baseline must have none. The matrix pins a different mypy and stub set
per Python version, so each version has its own entry. The gate is fail-closed: a
mypy crash, non-JSON or truncated output, exit 1 with no parsed errors, an
invalid baseline, a zero `files_checked`, or a run that sees materially fewer
source files than the baseline all fail rather than read as an improvement. Scope
comes from `mypy.ini`'s `exclude`, and a regression prints the actual
`file:line: message` diagnostics plus the running and baseline mypy versions
(the `test-py*.lock` files refresh weekly).

```bash
python bin/ci/ci_mypy_guard.py                    # what CI runs
python bin/ci/ci_mypy_guard.py --report           # current totals
python bin/ci/ci_mypy_guard.py --update-baseline  # relock this Python's entry
python bin/ci/ci_mypy_guard.py --strict           # fail when the baseline is looser
```

Lowering a budget after fixing debt is the intended use; updating it to make a
new error disappear is not. If a dependency or lockfile refresh legitimately
moves the counts, update the affected version's entry and explain the delta in
the PR description. The separate `python-lint-types` job still runs
`./bin/lint.sh` for Ruff, the type-hygiene ratchet and the comment-density
ratchet.

### Pyright Ratchet

The `python-pyright` CI job (py3.12) runs `bin/ci/ci_pyright_guard.py`, which invokes `bin/pyright.sh`
and holds the result to a per-file count ratchet against `bin/ci/ci_pyright_baseline.json`. It catches
what ruff and mypy do not: locals bound on only some paths, names that resolve nowhere, statements
with no effect.

**Five rules gate**, and the bar is narrow: the rule must be decided by the source file's own control
flow, names and syntax, with no type consulted — `reportPossiblyUnboundVariable`,
`reportUndefinedVariable`, `reportUnsupportedDunderAll`, `reportUnusedExpression`,
`reportSelfClsParameterName`. Every other pyright rule reads third-party stubs and so moves with the
interpreter and the installed optional dependencies (`reportAttributeAccessIssue` ranges from 146 to
810 findings on one unchanged tree). Those are reported by `--report` but never gated.

Two things beyond rule counts also fail the gate: a file pyright cannot **parse** (reported with no
rule, and otherwise indistinguishable from an improvement), and a **collapse in scope** — the baseline
records how many files it was built over, so widening a `pyrightconfig.json` exclude cannot quietly
disable the gate.

The tool is pinned because the baseline is only meaningful against one version. `bin/pyright.sh` uses
an installed `pyright` only when it matches, else fetches the pin via `uvx`/`npx`. Bump
`PYRIGHT_VERSION` and regenerate the baseline in the same commit.

```bash
./bin/ci/ci_pyright_guard.py                  # what CI runs
./bin/ci/ci_pyright_guard.py --report         # gated and ungated totals, always exit 0
./bin/ci/ci_pyright_guard.py --list reportPossiblyUnboundVariable
./bin/ci/ci_pyright_guard.py --strict         # show files that improved; time to retighten
./bin/pyright.sh graphistry/compute        # the raw tool, narrowed
```

When pyright is wrong about a line, suppress it there and say why:

```python
return edge_map  # pyright: ignore[reportPossiblyUnboundVariable] -- bound by the loop above
```

Do **not** raise a cap with `--update-baseline` to make a new finding go away; lowering caps after
fixing debt is the intended use. `graphistry/compute/gfql/cypher/projection_planning.py` holds 195 of
the 273 grandfathered findings because it builds its namespace with `globals().update(vars(...))`; it
is baselined rather than excluded so that fixing it shows up as slack under `--strict`.

### Comment Density Guard

`bin/lint.sh` (the same `python-lint-types` matrix lane as the type-hygiene
guard) runs `bin/ci/ci_comment_density_guard.py`, a stdlib-only `tokenize` + `ast`
check over `graphistry/`. It enforces the "Encoding: names, tests, and
structure — not prose" rules in `.agents/skills/review/SKILL.md`, which were the
last rule class on that stack still enforced only by human review.

| Check | What it flags |
|---|---|
| `comment-block` | a run of 2+ adjacent full-line `#` comments (3+ for a Sphinx `#:` run) |
| `perf-claim` | performance / complexity / benchmark vocabulary in a comment or docstring |
| `issue-rationale` | a standalone comment or a docstring citing `#<issue>` as the explanation |

`comment-block` is a form rule and reads `#` comments only. `perf-claim` and
`issue-rationale` are content rules — the claim does not become admissible by
moving into a docstring — so they read docstrings too. Tests are exempt from
`comment-block` and `issue-rationale` (a test may explain its oracle) but not
from `perf-claim`: measurement belongs in pyg-bench wherever it is written.
Performance issues are filed in pyg-bench as well; see `AGENTS.md` "Where Issues Go". This routing applies only to people with access to the benchmark, TCK and evals repositories; outside contributors have no access, so they file in pygraphistry and a maintainer moves the issue.

The line limit is 127, so a constraint that genuinely cannot be expressed by a
name or a test fits on one line. `regress` and `A/B` count only next to
performance vocabulary (they also name correctness concepts), and a comment that
points at `pyg-bench` is a pointer to the measurement rather than a claim.

Enforcement is a **per-file count ratchet** against
`bin/ci/ci_comment_density_baseline.json`, exactly like the type-hygiene guard.

```bash
./bin/ci/ci_comment_density_guard.py             # what CI runs
./bin/ci/ci_comment_density_guard.py --report    # totals per check
./bin/ci/ci_comment_density_guard.py --list comment-block
./bin/ci/ci_comment_density_guard.py --strict    # show files that improved; time to retighten
```

The fix is almost never a suppression: extract a helper whose NAME states the
rule, or write the test whose NAME states it. When a comment genuinely earns its
place and still cannot fit, annotate it:

```python
# guard-ok: comment-block -- openCypher 9.1 §4.2 wording, quoted verbatim
```

### GFQL Cache Registry

Every process-lifetime cache in `graphistry/compute/gfql/**` registers itself in
`graphistry/compute/gfql/cache_registry.py`, at its own definition site, as either
clearable (keyed by caller input; `gfql_clear_caches()` empties it) or an exempt
process singleton with a written reason. The module docstring is the spec;
`graphistry/tests/compute/gfql/test_clear_caches_covers_every_cache.py` fails CI on
any unregistered memo. Never clear a cache by name lookup -- registration hands
over the bound clear handle precisely because a name-based clear once shipped a
silent no-op and a wrong published benchmark number.

#### Conventions behind the checks

- **Never write to a caller's `Plottable`.** Caching by `setattr` keyed on
  `id()` leaked results across `gfql()` calls and returned stale answers after
  an in-place frame mutation (issue #1825). Return a new object, or thread a
  per-execution cache.
- **Prefer engine-agnostic `SeriesT` / `DataFrameT` plus a localized
  `# type: ignore`** over `Any` plus call-site `cast()`.
- **Parameterize generics.** `list[str]` needs `from __future__ import
  annotations` on py3.8 lanes; `List[str]` works without it. Both satisfy the
  check -- only the unsubscripted form is flagged.
- **A fixed vocabulary is a `Literal`, not a `str`.** A column name is legitimately
  `str`; an engine name, a `table=`/`kind=` of `'nodes'`/`'edges'`, a `how=`, or a
  `direction=` is not. Reuse an existing alias where one exists (e.g.
  `GraphEntityKind = Literal['nodes', 'edges']` in
  `graphistry/models/compute/features.py`) rather than declaring a new one.
  `vocab-str-param` only knows the six parameter names above -- it is a floor, not
  a full check; reviewers still own the general case.

Ruff additionally rejects `getattr(x, "const")` / `setattr(x, "const", v)`
(`B009`/`B010`) outright; today's offenders are grandfathered in
`pyproject.toml`'s `per-file-ignores` and are retired with
`ruff check --fix --select B009,B010 <file>`.

### GPU CI

**Today, no CI lane executes cuDF.** `ci.yml` never sets `TEST_CUDF` and no lane
installs `cudf`, and `ci-gpu.yml` is disabled: its jobs are gated on the
`GRAPHISTRY_ENABLE_GPU_PUBLIC` repository variable (unset), it needs the
`gpu_public` self-hosted runner, and a `gpu-disabled-guard` job hard-fails any
manual trigger. So a `TEST_CUDF=1` receipt is **developer-local evidence only** --
a cuDF-gated test can contradict the CPU contract, or rot outright, and stay green
on master indefinitely. Treat a GPU claim in a PR as unprotected until a GPU lane
exists: re-run it yourself rather than trusting the last receipt.

`bin/ci/ci_gpu_gate_audit.py` (lane `gpu-gate-audit`) keeps this gap visible. It
requires all test modules to use the shared switches in
`graphistry/tests/gpu_lanes.py`, with `graphistry/tests/conftest.py` hiding cuDF
unless `TEST_CUDF=1` and stopping at startup if cuDF cannot build a Series. This
means tests gated only by `pytest.importorskip("cudf")` skip even on a box with cuDF
installed, and all explicit cuDF tests use the same opt-in rule. The audit also
cross-checks this note against whether any workflow sets `TEST_CUDF`. Wiring a real
GPU lane retires the note; deleting the note without wiring a lane fails the audit.
The audit is static -- it checks the lane wiring, never that gated assertions hold.
It also requires raw `TEST_POLARS_GPU` reads to use the shared lane helper. Test sessions
hide `cudf_polars` unless that lane is enabled, then stop at startup if the GPU engine
cannot execute a small probe.

GPU CI can be manually triggered by core dev team members, once the lane is
re-enabled:

1. Push intended changes to protected branches `gpu-public` or `master`
2. Manually trigger action [ci-gpu](https://github.com/graphistry/pygraphistry/actions/workflows/ci-gpu.yml) on one of the above branches

GPU tests can also be run locally via `./docker/test-gpu-local.sh` , or directly
with `TEST_CUDF=1 pytest ...` on a RAPIDS-equipped box.

## Debugging Tips

* Use the unit tests
* use the `logging` module per-file


## Release and Hotfix Branch Flow

Use two long-lived branches: `master` is the stable release/hotfix line, and
`develop` is the next-release integration line. This keeps an urgent patch from
waiting for unfinished work while avoiding the overhead of a full Git-flow model.

### Branch roles

| Branch | Role | PR target |
|---|---|---|
| `master` | Released code, release tags, urgent hotfixes | Hotfix PR only |
| `develop` | Next-release integration | Ordinary feature and stacked PRs |
| `release/X.Y` (optional) | Short-lived stabilization only when the next release must overlap new development | Fixes forward to `master`, `develop`, and the active `release/X.Y` |
| `maint/X.Y` (only for an old supported line) | Maintenance fixes for an older release | Fix, then forward to newer lines |

### Push and protection path

- GitHub's default branch is `master`, so set the base of an ordinary PR to
  `develop` explicitly. Use `master` only for a maintainer hotfix and include a
  `Hotfix: <reason>` line in the description; fork PRs targeting `master` are
  always flagged by the PR hygiene comment.
- After every merge into `master`, open the forwarding PR into `develop` at
  once (Routine flow, step 4); an unforwarded `master` commit blocks the
  fast-forward promotion.
- A maintainer merges ordinary feature PRs into `develop` with a merge commit
  after branch protection passes.
- A maintainer merges hotfix PRs into `master` with a merge commit after branch
  protection passes.
- Forwarded hotfixes into an active `release/X.Y` and into `develop` go through
  a PR that a maintainer merges with a merge commit; do not use squash or
  rebase merges.
  Forwarding PRs use a dedicated forwarding branch as the PR head, never
  `master` or `develop` themselves.
- The maintainer performs the final promotion by fast-forwarding local `master`
  to the tested `develop` SHA and pushing it, because a GitHub UI merge cannot
  fast-forward. The recorded promotion mechanism is an admin fast-forward push of
  `master`: a repository admin pushes the tested SHA directly, bypassing the
  pull-request requirement; only repository admins can, under the current branch
  protection.
- `ci-required` (a job in `.github/workflows/ci.yml`) is the required status
  check on both `develop` and `master`. It needs every other job in that
  workflow, fails if any of them failed or was cancelled, and passes when each
  succeeded or was skipped, so green means that nothing that ran failed;
  path-gated lanes that did not apply are skipped. It does not report when the
  whole workflow is skipped (for example `[skip ci]`), and `ci.yml` has no
  `merge_group` trigger, so a merge queue would need one. A new job in `ci.yml`
  must be added to its `needs` list in the same PR, otherwise the required check
  does not cover it.

### Routine flow

1. Base ordinary work on `origin/develop`:

	```sh
	git switch -c feature/topic origin/develop
	```

2. Base a fix to released behavior on `origin/master` and target `master`:

	```sh
	git switch -c hotfix/topic origin/master
	```

3. While an optional `release/X.Y` is active, also forward every `master`
   hotfix into that release branch by pushing a tested forwarding branch and
   opening a PR that targets the release branch. Resolve conflicts and run the
   release branch's tests on the combined snapshot before closure:

	```sh
	git fetch origin master release/X.Y
	git switch -c hotfix/forward-release origin/release/X.Y
	git merge --no-ff origin/master
	git push origin refs/heads/hotfix/forward-release
	```

4. Forward the same tested `master` hotfix into `develop` before the next
   promotion by pushing a tested forwarding branch and opening a PR that targets
   `develop`:

	```sh
	git fetch origin master develop
	git switch -c hotfix/forward-develop origin/develop
	git merge --no-ff origin/master
	git push origin refs/heads/hotfix/forward-develop
	```

5. Promote by a fast-forward of `master` to the tested `develop` snapshot, then tag
   `master`:

	```sh
	PROMOTE_SHA=<tested-develop-sha>
	git fetch origin master develop
	test "$(git rev-parse origin/develop)" = "$PROMOTE_SHA"
	git merge-base --is-ancestor origin/master "$PROMOTE_SHA"
	git switch master
	git pull --ff-only origin master
	git merge --ff-only "$PROMOTE_SHA"
	git push origin refs/heads/master
	git tag X.Y.Z
	git push origin refs/tags/X.Y.Z
	```

Use a merge commit for hotfix forwarding (`--no-ff`) so the fix ancestry remains
explicit. Use `--ff-only` promotion so `master` is always an ancestor of
`develop`; do not squash a promotion or force-reset either branch. Create
`release/X.Y` only when stabilization must overlap continued integration; when it
closes, confirm it contains every forwarded `master` hotfix, run its tests, merge
the release into `master`, tag there, and forward `master` into `develop`.

Final-version publication under this flow is tags-only by maintainer policy. The
existing workflow's manual `release` mode remains a separately approved recovery
mechanism, not the routine promotion path.

### Cutover prerequisite

Do not copy the migration commands while `master` contains unreleased work.
First release and tag that master state as the stable baseline, verify that
the `CHANGELOG.md` `[Development]` section has no entries above that release, and
record the selected baseline tag and its disposition. Until that baseline exists,
keep using the current release process for urgent fixes; do not create `develop`
from unreleased master or claim that hotfixes based on it are isolated. Preserve
existing history—no reset is required.

### Migration checklist

- After the cutover prerequisite is met, create `develop` from the recorded
  stable release baseline on `master`; do not rewrite master.
- Keep `master` as the default and publish-ref line initially.
- Add branch protection for `develop` and `master` with `ci-required` as the
  required check on both; enable branch-push CI and CodeQL push/PR analysis for
  both lines before routing ordinary PRs there. Require `ci-required` only after
  the PR that adds it has merged to `develop` (and, for `master`, after the next
  promotion carries it there).
- The mechanism that permits the maintainer's fast-forward push of `master` is an
  admin fast-forward push (see "Push and protection path"); keep admin bypass on
  `master` for that purpose only.
- Version tags (`X.Y.Z`) are protected by tag rulesets, and the `pypi-release`
  environment deploys only from `master` and version tags. After any pattern
  change, verify that the ruleset's "Applies to" list includes the latest
  release tag; do not push a test tag, because every tag push starts the
  publish workflow.
- Inventory open PRs: hotfixes target `master`; ordinary feature/stacked PRs move
  to `develop` in dependency order. Do not retarget a stacked PR until its parent
  lands on `develop`.
- Keep the existing `pypi-release` approval gate and tag-ancestry check, with
  the environment approval enforcing publication. RC evidence may use a
  synthetic TestPyPI run, but final versions publish only from immutable tags on
  `master`.
- After cutover, verify GitHub Releases, Read the Docs `stable`/`latest`, and
  tag-specific activation; record any repository-settings change separately for
  maintainer approval.

The detailed tag, evidence, approval, and PyPI checks below remain the source of
truth for publishing mechanics.

## Publish: Merge, Tag, & Upload

1. Update CHANGELOG.md in your PR branch
	- Convert `## [Development]` section to `## [X.Y.Z - YYYY-MM-DD]`
	- Document all changes following [Keep a Changelog](https://keepachangelog.com/) format
	- Commit and push to PR branch

1. Publish the tested source: fast-forward `master` to the approved `develop`
   promotion SHA for a normal release, or merge an approved hotfix PR that
   targets `master`. Do not tag either branch before its required checks and
   release evidence are green.

1. Switch to master and pull the merged changes
	```sh
	git checkout master
	git pull --ff-only origin master
	git status --short  # should be empty before tagging
	```

1. Tag the repository with the new version number (semantic versioning *X.Y.Z*)

	```sh
	git tag X.Y.Z
	git push origin refs/tags/X.Y.Z
	```

1. Confirm the [publish](https://github.com/graphistry/pygraphistry/actions?query=workflow%3A%22Publish+Python+%F0%9F%90%8D+distributions+%F0%9F%93%A6+to+PyPI+and+TestPyPI%22) Github Action published to [pypi](https://pypi.org/project/graphistry/)
	- Auto-triggers on tag push
	- **Expected gate**: on tag-triggered releases, the final `Publish distribution to PyPI` job can pause in `waiting` until a maintainer approves `Review deployments` for environment `pypi-release`.
	- If the run is waiting, open the run page and approve `Review deployments`, then wait for the PyPI job to complete.
	- If manually triggering (`workflow_dispatch`), choose `release_mode`:
	  - `evidence`: build + SBOM + provenance + evidence artifacts only (no publish)
	  - `test`: includes TestPyPI publish, skips PyPI (uses synthetic runner-local version `0.0.dev<run_id>` to avoid local-version upload rejection)
	  - `release`: TestPyPI + PyPI publish (restricted to `master`, with `pypi-release` approval)
	- Under the new branch flow, use tag-triggered publication for final versions;
	  reserve manual `release` mode for an exceptional, separately approved
	  recovery. Maintenance-line publication requires an explicit publisher and
	  ancestry design before use because the current guard requires tag ancestry
	  from `master`.
	- Do not rerun publish for a version that is already on PyPI (duplicate-file uploads are rejected)
	- Verify version appears on PyPI: `curl -s https://pypi.org/pypi/graphistry/json | jq -r '.info.version'`
	- Verify release evidence artifacts from the workflow run:
	  - built distributions (`dist/*.whl`, `dist/*.tar.gz`)
	  - SBOM (`evidence/sbom-cyclonedx.json`)
	  - GitHub build provenance attestation for built distributions (`dist/*.whl`, `dist/*.tar.gz`)
	- Keep the PyPI Trusted Publisher binding aligned with this workflow:
	  - repository: `graphistry/pygraphistry`
	  - workflow file: `.github/workflows/publish-pypi.yml`
	  - environment: `pypi-release`
	  - refs: tag pushes and `workflow_dispatch` on `master` only
	- This workflow publishes with attestations enabled for both TestPyPI and PyPI.

1. Toggle version as active at [ReadTheDocs](https://readthedocs.org/projects/pygraphistry/versions/)

1. Create GitHub Release with detailed release notes

	```sh
	gh release create X.Y.Z --title "vX.Y.Z - Brief Title" --notes "Release notes in markdown..."
	```

	Or create via GitHub UI: https://github.com/graphistry/pygraphistry/releases/new?tag=X.Y.Z

	**Release notes should include:**
	- Critical fixes and breaking changes (if any)
	- Major features from current and recent versions
	- Links to full CHANGELOG and installation instructions
	- Highlight important API changes, new capabilities, and use cases

## CI Dependency Lockfiles

CI uses per-Python-version hashed lockfiles for supply chain security:

- **Generation**: A `generate-lockfiles` CI job runs `bin/generate-lockfiles.sh` to produce lockfiles for all profile × Python version combos. Most are uploaded as artifacts, not committed.
- **ReadTheDocs lockfile**: `requirements/rtd-py3.12.lock` is committed because `.readthedocs.yml` consumes it directly. Update it when changing RTD's Python version, docs/pygraphviz extras, `setup.py` dependency constraints that affect docs, or RTD install steps:
  ```bash
  PROFILES=rtd VERSIONS=3.12 ./bin/generate-lockfiles.sh
  ```
  CI's `check-rtd-lockfile` job regenerates only the RTD profile using the committed lockfile's `--exclude-newer` timestamp and fails if `requirements/rtd-py3.12.lock` is out of sync. To fix a red `check-rtd-lockfile`, rerun the command above and commit the resulting lockfile.
- **Spark lockfile**: `requirements/spark-py3.14.lock` is committed because the `test-spark` job installs a small Spark-specific smoke-test environment without the broader test extras. Update `requirements/spark-py3.14.in` when changing the direct Spark smoke dependencies, then regenerate and commit the lockfile:
  ```bash
  PROFILES=spark VERSIONS=3.14 ./bin/generate-lockfiles.sh
  ```
  CI's `check-spark-lockfile` job uses the committed lockfile's `--exclude-newer` timestamp and fails if `requirements/spark-py3.14.lock` is out of sync.
- **6-day cooldown**: `--exclude-newer` ensures no package published in the last 6 days is included, mitigating 0-day supply chain attacks. `UV_EXCLUDE_NEWER` is also set globally as belt-and-suspenders.
- **Hash verification**: `--require-hashes` on install ensures tamper-proof installs (except AI/umap profiles where torch conflicts prevent it).
- **Adding a dependency**: After modifying most `setup.py` extras, CI automatically regenerates artifact lockfiles. If the change affects ReadTheDocs docs dependencies, also update and commit `requirements/rtd-py3.12.lock`.
- **Emergency override**: Set `COOLDOWN_DAYS=0` in `bin/generate-lockfiles.sh` to disable the 6-day cooldown for urgent patches.
