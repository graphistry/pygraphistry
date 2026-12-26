---
name: pr-disposition
description: |
  Write a self-contained, maintainer-actionable PR disposition decision report against
  .agents/skills/review/SKILL.md. One report per PR (never summary tables or file pointers),
  covering why it did not land previously, G1-G12 gates, full engine/version/platform/dataset/task
  matrix (including Airlines, Bluesky, 1B query vs algo, Cypher vs algos), tck-gfql xfail/test
  impact vs pyg-bench regression pins, real risks, recommendation, full proposed PR/comment text,
  and exact clearing words.
---

# PR Disposition Decision Report

Use this skill whenever bringing a PR to the maintainer for a merge, close, rework, or review-budget decision.

## Hard Rules
1. **Self-contained inline.** Never point the maintainer to a dossier, receipt file, or summary table in place of the answer. Every number, repro, diff summary, and proposed message appears inline.
2. **One PR per section — never summary groups.** Each PR gets its own complete disposition block.
3. **Actionable URL on its own line without wrap.** Put the bare GitHub PR URL on its own line immediately under the PR heading (no markdown link wrapping, no surrounding text on that line).
4. **No premature merge asks.** For a merge ask, every applicable gate (G1–G12) must be DONE; "queued", "expected", or "by reading" is NOT DONE. If asking for a budget override, close, or design decision instead of a merge, state the decision type up front.
5. **Plain-English engineering context.** No checkbox soup or bare issue numbers without context.

## Required Sections (per PR)

1. **Header + Actionable URL**
   - PR number, title, head SHA, base branch, mergeability, diff size.
   - Bare URL on its own line: `https://github.com/graphistry/pygraphistry/pull/<N>`
2. **Decision Type & Why It Didn't Land Last Time**
   - Exact wave history from `review-budget.md` (waves used / cap, prior BLOCKER/IMPORTANT findings, what failed previously, and what changed since).
3. **What Users See & How the Code Works**
   - User-visible bug/feature/speedup in plain English.
   - Exact files touched, design, API/contract changes, tradeoffs.
   - Concrete **red-before-green** behavior (exact test/repro failure on `develop` vs pass at head).
4. **Criteria Check (`.agents/skills/review/SKILL.md` G1–G12)**
   - G1 Review (waves, budget, convergence, exact head vs reviewed head)
   - G2 CI (pass/skip/fail counts at exact head, branch currency)
   - G3 Correctness (red-before-green + decline/raise boundary + compared-shapes count)
   - G4 Broken environments (missing/partial/mismatched deps, no narrowed/lost `develop` guard)
   - G5 Engines (`pandas`, `cuDF`, `Polars`, `Polars-GPU`, `igraph`, `cuGraph`, sibling specializations)
   - G6 Versions (Python 3.8–3.14, pandas/Polars floor & ceiling, RAPIDS **25.02 / 26.02 / 26.10** on device with exact counts/skips)
   - G7 Datasets (Airlines, Bluesky, SNB, 320M/1B edge query vs algo — explicit status or N/A reason)
   - G8 Tasks (Cypher, chain, `CALL`, direct method, sibling algos)
   - G9 Performance (A/B + A/A control, fresh processes, rotating order, non-desktop hardware, exact memory counters)
   - G10 Pins (`pyg-bench` PR/threshold/contract test + repo regression tests + `routes-off`)
   - G11 Code rules (hygiene, typing, broad-except isolation, comment density, credentials)
   - G12 Text (`CHANGELOG.md` under `[Development]`, PR body true at head, linked & assigned issue)
5. **Coverage Matrix (Engines × Versions × Platforms × Datasets/Tasks)**
   - Explicitly state CPU vs GPU, commercially sensitive datasets (**Airlines**, **Bluesky**, **1B query vs algo**), and **Cypher vs algos**.
6. **`tck-gfql` vs `pyg-bench` Pin Status**
   - **`tck-gfql`:** Exact pass/skip/xfail counts, any xfail flips, or explicit reason why TCK is N/A.
   - **`pyg-bench`:** Merged/open PR URL, exact floor thresholds, hardware/version pin, and receipt status.
7. **Real Risks, Edge Cases & What Was NOT Tested**
   - Honest list of untested environments, GPUs, datasets, or behavior changes.
8. **Recommendation, Full Proposed Response Text & Exact Clearing Words**
   - Clear recommendation (`merge`, `close`, `wave override`, `rework`).
   - If posting a PR comment, closing comment, or merge note, include the **exact full text** to post.
   - Give the exact short phrase that authorizes execution.
