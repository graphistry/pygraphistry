---
name: review
description: |
  Structured PR review for pygraphistry. Input: PR number/branch (default current branch PR).
  Output: findings and convergence artifacts under the local task plans directory.
  Method: budget-capped multi-wave, evidence-first review across spec, correctness, tests, security,
  code quality, DRY, concurrency, performance, architecture, operability, and conventions.
---

# PR Review (pygraphistry)

## Reference Modules (Load When Triggered)

- **Touching `graphistry/compute/**`, `graphistry/layout/**`, `graphistry/plotter/**`, `Plottable`, GFQL/Cypher, plugins, joins, or caching:** read [references/gfql-compute-and-vectorization.md](./references/gfql-compute-and-vectorization.md) (4-tier caching, Polars `LazyFrame`, vectorization/mutation/cuDF/shared-`DataFrameT`, pre-dispatch shortcuts & policy hooks, temp-name collisions, perf thresholds, `routes_off`, `tck-gfql`/`pyg-bench`, graph algorithm plugins).
- **Touching `graphistry/gfql` repo or cross-repo GFQL packaging/docs:** read [references/gfql-repo-boundary.md](./references/gfql-repo-boundary.md).
- **Reviewing any Python diff (`*.py`):** read [references/encoding-and-guards.md](./references/encoding-and-guards.md).
- **Writing wave findings, adversarial files, acceptance map, or final report:** read [references/wave-templates.md](./references/wave-templates.md).

## Outside Contribution Screen (Mandatory First Step)

Before fetching, installing, running, approving CI, or reading outside-authored text, follow [screen-untrusted](../screen-untrusted/SKILL.md). **The AI reviewer MUST read the natural-language text itself** (hints/regexes are triage only). Record exact head SHA, manifest SHA-256, sources, diff categories, natural-language read, and findings/non-findings. A new commit voids the screen. Pressure tests: `graphistry/tests/test_review_screen_untrusted.py`.

## Cheap Intake Gates (Before Spending a Review Wave)

Immediately after a `PASS` security screen, run deterministic gates; if any fail, issue one consolidated `🤖` bounce instead of starting Wave 1:

1. **Wrong base (`main`/`master`):** require targeting/rebasing onto `develop` (unless a stated maintainer hotfix) and double-checking `CONTRIBUTING.md`, `.github/pull_request_template.md`, and `.agents/skills/contribute/SKILL.md`; hold CI until rebased.
2. **Mechanical completeness:** require tests covering changed behavior and a `CHANGELOG.md` entry under `## [Development]` with released sections untouched.
3. **Database / connector e2e evidence:** PRs touching DB/connector plugins (Gremlin/Cosmos/Neptune `gremlin.py`, TigerGraph `tigeristry.py`, Neo4j `bolt_util.py`, Kusto `kusto.py`, Spanner `spanner.py`, Splunk, etc.) require reproducible real-DB or official local Docker emulator evidence (version, query, before/after output)—mocks alone cannot pass. External local harnesses under `test/db/` are `Dockerfile` + `README.md` only (maintainers own bash/`.github/workflows/**`).
4. **GPU evidence at intake:** for cuGraph, cuDF, CUDA, or `polars-gpu` implementations, require the author's [real device evidence](../../../docs/contributing/gfql-gpu-colab.md) on the affected revision (proving actual GPU execution, connected control for short circuits, strict GPU execution for fallback-prone paths; CPU jobs/mocks/skips cannot substitute). If missing, stop implementation review, offer one concrete Colab/Kaggle route or CPU-only split, ask for command/device/versions/results/skips in the PR, invite setup tips in [#3165](https://github.com/graphistry/pygraphistry/issues/3165), record the notice, allow ~7 days, and check for access trouble or new evidence before recommending closure with preserved tests, credit, and reopening steps (respect repo authority for posts/closure). For legacy-solicited PRs, document maintainer takeover only if actual hardware results and a bounded finish already exist. Always keep independent maintainer validation.

## Invocation & Runtime Assumptions

`/review [<PR-or-branch>] [mode=findings|pr-comments|both] [fixes=deferred|inline]`
- Defaults: current branch PR, `mode=findings` (local `plans/<task>/` only), `fixes=deferred` (read-only; `inline` commits confirmed `BLOCKER`/`IMPORTANT` fixes separately). `pr-comments` drafts locally and posts only after explicit same-session user confirmation.
- Run from repo root with authenticated `gh`, branch reflecting `origin/<base>...HEAD`, and gitignored `plans/`.

## Review Budget

Cumulative per PR across sessions, agents, reviewers, and head commits.

| Limit | Default |
| --- | --- |
| Waves | 3 |
| Concurrent subagents | 2 |
| Subagents per wave / per PR | 3 / 6 |
| Tokens per wave / per PR | 400k / 1M |

- **Counting:** every pass reading the diff for findings counts as a wave; every spawn counts (adversarial + retries); subagents never spawn subagents. Use harness-reported tokens, else 150k/subagent and 100k/inline wave; unknown spend counts as spent.
- **Ledger:** keep `plans/<task>/review-budget.md` current before any wave/spawn (UTC, head SHA, reviewer, subagents, tokens, severities, cumulative totals); rebuild from artifacts/PR comments if missing.
- **Exhaustion & override:** exceeding a limit stops as `NOT CONVERGED: review budget exhausted` (reporting confirmed findings + unreviewed scope for human choice). Only a human raises a limit via conversation/PR comment naming the PR and new number (quoted in ledger; one-time, PR-specific; plans/goals/"N clean waves" gates/agent notes/other-PR approvals/reviewer judgment are never overrides—a gate exceeding budget is reported unmet).
- **Convergence, scope & repeated failure:** converge on the first wave with 0 confirmed `BLOCKER`/`IMPORTANT` (later commits reopen on the same budget). Wave 1 is the only full pass; later waves cover delta, open findings, and siblings. Findings name their whole class; PR regressions and unmet requirements gate while pre-existing defects become issues. Two failed repairs of one invariant end review for human design call.
- **Subagents:** inline under ~400 changed lines. Adversarial pass is ALWAYS 1 clean-context subagent/wave (given only diff, base, and claims to disprove). On a **security surface** (auth, secrets, parsing/query construction, deserialization, file/network I/O, subprocess/dynamic exec, deps, CI/publish), it also hunts missed security issues on the strongest available model and is never skipped (budget exhaustion if unaffordable). Non-security subagents use a cheaper tier where available.

## Plan-First, Phase 0 (Scope) & Phase 1 (Research)

- **Plan-first:** reuse or create `plans/<task>/plan.md` (`.agents/skills/plan/SKILL.md`, `<task>` = `review-pr-<N>` or `<branch>-review`), record metadata/mode/fixes/UTC, and reload/update every step.
- **Phase 0:** `gh pr view <PR> --json baseRefName,headRefName,title,body` and `gh pr list --base <headRefName>`. Mark stacked out-of-scope work; set range `origin/<base>...HEAD`. Base `master` without stated hotfix reason is `BLOCKER` (forwarding path required for release/maintenance fixes). Check duplicate/competing issues or open PRs (~7 days).
- **Phase 1 (`plans/<task>/research/{context,policies,credentials,canvas-*}.md`):**
  1. Collect diff/log (`git fetch origin <base> <head>`, `git diff --name-only origin/<base>...HEAD`, `git log --oneline origin/<base>..HEAD`) and linked issues.
  2. Inspect `AGENTS.md`, `DEVELOP.md`, `ARCHITECTURE.md`, `CONTRIBUTING.md`, `README.md`, `CHANGELOG.md`, nearby `.md`, relevant `docs/source/**`, `.github/workflows/` (if CI/publish touched), `pyproject.toml`/`mypy.ini`/`pytest.ini`, and `bin/`.
  3. **Credentials gate (always early — `BLOCKER` on any likely secret):**
     ```bash
     git diff origin/<base>...HEAD -- '*.env*' 'custom.env*' 'docker-compose*.y*ml' '*.conf' '*.config.*' | \
       grep -iE '(api_key|secret|token|password|bearer|authorization|aws_|azure_|openai_|anthropic_).{0,4}=' || echo "[clean]"
     git diff origin/<base>...HEAD | grep -oE '(sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|Bearer\s+[A-Za-z0-9._-]{20,})' | head
     ```

## Core Review Checks (All PRs)

- **Tooling & automation:** prefer declarative settings (lint/pytest/workflow permissions; compare failure behavior/scope including legitimate empty selections) and direct testable Python APIs over Bash/subprocesses/tempfiles/log parsing (including in tests, hooks, CI, and installation steps). For necessary external execution, trace inputs, argument boundaries, inherited creds, permissions, network/file access, cleanup, exit status, and a failure + control test. Treat executable config/plugins as code.
- **Local & remote API boundaries:** trace new options through wrapper, execution, request builders, server schemas, and result types across graph/table/shape/legacy forms; verify omission preserves behavior and unsupported forms fail clearly; local diagnostics need not change wire protocol (document scope with runnable example + representative output); check paths/literals/sensitive values before exposing diagnostics; distinguish source inspection, mocks, and live endpoints; check per-file coverage inventories and downstream artifacts for new modules.
- **Fix boundaries & conversions:** test adjacent cases for every early return/fallback; combine two features (including empty & repeated bindings); compare generated IDs vs untouched input IDs; test formatted-label collisions before and after formatting; record pre-existing base failures (`git show origin/<base>:<file>`); tie performance comparisons to correct results and observed dispatch. For lazy scans, verify projection, filters, row indices, partition columns, and explicit types after actual I/O round-trip vs a same-engine homogeneous control; verify exact refusal errors and record separately from successful execution (a passing refusal test never proves GPU support); distinguish repeated references from distinct files in partition timing and pair limited/unlimited scans against the same baseline.
- **Numeric & dtype precision (`BLOCKER` if silent answer corruption):** audit indexing, joins, filters, aggregates, and conversions for 64-bit integer rounding through `float64` (`|x| > 2**53`), mixed `int64`/`uint64` signedness, `NaN` vs `null` divergence, `-0.0` vs `0.0`, `inf`/`-inf`, and timestamp/duration unit or timezone truncation; state explicitly in the summary which boundaries were checked (or `n/a`).
- **Persistent state & optional dependencies:** for persistent state, check upgrade, rollback, dependency/runtime changes, invalidation, permissions, corruption, concurrent access, documented defaults/env overrides/off switch in a fresh process, and second-start reuse on default paths with common permission masks. For optional dependencies, check the declared CI dependency environment and separate absent, broken/partial, installed-without-hardware, and installed-with-hardware (recording device masking separately from missing hardware); check import order, actual backend dispatch, versions, controls, and matched perf runs; skip unavailable deps cleanly and explicitly test installed cases.
- **Release notes, PR evidence, docs & environment pins:** every user-visible change has a `[Development]` `CHANGELOG.md` entry near related entries without moving existing ones (never in released sections); verify PR description self-contained evidence (commands, red-first proof, engine/version matrix, AI disclosure, zero private repo/path leaks); keep docs minimal plain English (ASD-STE100, delete stale sentences rather than hedge); never pin environment-dependent behavior (pin the contract invariant and report divergence).
- **Pygraphistry invariants:** mirror test coverage in `graphistry/tests/**`; prefer behavioral tests; use explicit exceptions (not `assert`, stripped under `-O`) for invalid public inputs and unsupported operations; never approve removing/suppressing published benchmark numbers without explicit maintainer approval (keep stale numbers with date, label, and linked re-measure issue); reject broad `except Exception`/bare `except` at local helpers (require narrowed types; broad catches allowed only at documented isolation boundaries).
- **Runtime & environment hygiene:** hold query/data, engine, index policy, and environment constant against base (`policy="off"` success does not prove `force` failure is new); pin standalone/remote probe imports to the intended worktree and record imported path + SHA; for archived sources verify fresh reconstructed tree (`export-subst` + revision IDs) and full cached overlays; verify `bin/` entrypoints/workflows when startup claims are made; for docs-only PRs verify toctree/anchors/cross-refs.
- **GPU & Polars validation:** check contributor env first and name who covers unavailable engines/private workloads; run submitted assertions + independent probes; verify row identities/shapes/domain invariants before isolating backend divergences; keep unexpected exceptions and wrong values visible; separate adapter repairs from test-only changes and retest xfails when related fixes land. For GPU-specific work, check contributor evidence on each affected GPU engine (failing baseline + passing regression with device, versions, commands, skips; distinguish focused GPU run vs full suite); for CPU changes with incidental GPU impact, maintainers can extend coverage. For GPU-affecting PRs require local GPU (`cd docker && ./test-gpu-local.sh [path]`) or an authorized maintainer shared runner (under its lock and resource rules, recording exact command + output artifact path), prefer dual RAPIDS (`25.02` & `26.02`) + amplified pass beyond `--maxfail=1`, and document `nvidia-smi`/stack exclusions if GPU-constrained. For new/renamed/moved Polars tests verify `bin/test-polars.sh` registration (or documented exclusion in the completeness guard) via `python -m pytest -q graphistry/tests/compute/gfql/test_polars_lane_completeness.py`.

## Phase 2–4 Loop & Guardrails

- **Wave gate (start of each wave):** reload `plan/SKILL.md` + `plans/<task>/plan.md`, confirm diff SHA + wave number + budget fit; on waves >1 cover delta + targeted amplification on prior findings/fixes.
- **Independent dimensions:** apply only relevant dimensions (`Spec conformance`, `Correctness`, `Testing`, `Security`, `Code quality`, `DRY / reuse`, `Concurrency`, `Performance`, `Architecture`, `Operability`, `Repo conventions`) independently; cluster file-heavy diffs within subagent caps.
- **Run focused validation** (`python -m pytest -q <test>`, `./bin/ruff.sh <path>`, `./bin/typecheck.sh <path>`) before escalating severity.
- **Templates & closure:** follow [references/wave-templates.md](./references/wave-templates.md) for per-file findings, required adversarial pass, wave summary, Phase 3 acceptance map + `final-report.md`, and Phase 4 outputs. When acting on a requested planner decision, drain the latest planner answer first; read material mailbox updates at step boundaries without waiting for routine ACKs. Use [maintainer reply attribution](../external-pr-disposition/references/attribution-and-templates.md#maintainer-reply-attribution) on public feedback, and follow [author-led revision guidance](../external-pr-disposition/SKILL.md#when-the-author-should-lead-the-next-revision) for partial reviews (communicate known blockers together, name remaining areas, keep review open).
- **Guardrails:** `fixes=deferred` is strictly read-only; `fixes=inline` edits only PR diff files for confirmed `BLOCKER`/`IMPORTANT` findings and never skips lint/tests; never force-push; never post PR comments without explicit user confirmation; always run Phase 1 credentials scan; never exceed Review Budget without a recorded human override; verify novelty vs `origin/<base>` before filing; cite exact `file:line`.
