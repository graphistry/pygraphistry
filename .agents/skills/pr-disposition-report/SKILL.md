---
name: pr-disposition-report
description: Produce a self-contained, engineering-first PR disposition and merge-decision report for an owner, one PR at a time with raw URLs, full cross-engine/version/platform/dataset coverage, tck-gfql vs pyg-bench pin status, real risks, and full proposed response text. Use whenever asking an owner to review, merge, defer, or close PRs.
---

# PR Disposition Decision Report

Use this skill alongside `.agents/skills/review/SKILL.md` (Phase 3/4) when presenting one or more PRs to an owner for merge, rework, defer, or close decisions.

## Core Rules

1. **Self-contained per PR — never group or cross-reference.** Every PR gets its own complete section that can be read and decided in isolation. Never write "same as above", "see combined run in #XXXX", or bundle multiple PRs into one summary table.
2. **Actionable raw URL on its own line, unwrapped.** Put the bare `https://github.com/<org>/<repo>/pull/<N>` URL on its own line (no markdown link syntax, no wrapping) right under the PR heading.
3. **Plain-English engineering substance — no checkbox soup.** Never hand the owner a thin list of ticks or bare issue numbers without context. Every PR section must explain:
   - **What changes for a user** (concrete query/call, wrong answer or slowdown today vs after).
   - **How the code works** (touched files, mechanism/design, API/contract changes, and any rejected tradeoffs).
   - **Why it did not land last time** (exact prior blocker, failure, or missing gate, and what closed it).
   - **Concrete red-before-green proof** (named test/repro that failed on the base and passes on the head, plus mutation/oracle checks).
   - **Precision & dtype checks** (explicitly report whether 64-bit integer precision `> 2**53`, mixed `int64`/`uint64` signedness, `NaN` vs `null`, and timestamp/dtype coercions were audited and tested, or `n/a`).
   - **Real risks, edge cases, and what was NOT tested** (state stale heads, unmeasured paths, version gaps, or conflicts plainly).
4. **Full coverage matrix per PR (never omit or aggregate):**
   - **Review & CI:** review waves/convergence on exact head, CI status, lint/types/credentials.
   - **Engines & versions:** pandas, Polars (specify exact versions tested, e.g. 1.29.0, 1.44.1/1.44.2, 2.2.0), cuDF, `polars-gpu`.
   - **Platforms:** CPU vs GPU (specify RAPIDS 25.02 / 26.02 / 26.10 image versions and pass/fail/skip counts vs `develop`).
   - **Datasets & tasks (especially commercial-sensitive workloads):** Bluesky (1B/144.6M edges, 240.9M nodes), Airlines, GraphBench, Synthetic; state Cypher vs graph algorithms scope and exact first/warm times + peak memory + digest agreement. Include OOMs and timeouts as rows.
   - **Conformance (`tck-gfql`) vs regression pins (`pyg-bench`):** exact `tck-gfql` pass/skip/xfail counts and flip count vs `develop` (explicitly noting whether CI ran pandas-only vs `TEST_POLARS=1`), AND exact `pyg-bench` pin PR/case status (served check, work-counter ceiling, calibration state).
5. **Actionable recommendation + full proposed response text.** End every PR section with a clear disposition (`MERGE NOW`, `REBASE & MERGE NEXT`, `HOLD / DEFER`, `REWORK`, or `CLOSE`), exact prerequisites if any, and a copy-pasteable proposed owner reply or contributor response text.

## Required Per-PR Template

```markdown
### PR #<N> — <plain-English title> (`<head-sha>`)
https://github.com/<org>/<repo>/pull/<N>

- **Why it did not land last time:** <exact prior blocker(s) and current state>
- **User-visible change:** <concrete bug or speedup with query/call example>
- **How the code works:** <files touched, mechanism, API/contract impact, rejected tradeoffs>
- **Red-before-green & verification:** <exact failing-before / passing-after tests, mutations, independent oracle, review waves, CI>
- **Precision & dtype check:** <64-bit int > 2^53, int64/uint64 mixed sign, NaN vs null, timestamp/dtype coercion, or n/a>
- **Engines, versions & platforms:**
  - CPU: <pandas / Polars 1.29, 1.44, 2.2 results>
  - GPU: <RAPIDS 26.02 / 25.02 cuDF + polars-gpu results vs develop>
- **Datasets & tasks (Cypher vs algos):**
  - Bluesky: <exact warm/first times, peak RAM, digests, or "not applicable / not run">
  - Airlines / GraphBench / Synthetic: <exact results, regressions/OOMs>
- **Conformance (`tck-gfql`) vs regression pins (`pyg-bench`):**
  - `tck-gfql`: <pass/skip/xfail counts, flips vs develop, pandas-only vs TEST_POLARS=1>
  - `pyg-bench`: <pin PR, case name, work-counter/calibration status, or "n/a (correctness fix)">
- **Risks, edge cases & what was NOT tested:** <honest list>
- **Recommendation:** <MERGE NOW / NEXT / DEFER / REWORK / CLOSE>
- **Proposed response / clearance text:** `<exact copy-pasteable line>`
```
