---
name: internal-pr-disposition
description: |
  Produce a self-contained, priority-ordered per-PR disposition report for internal
  (maintainer / lane) pull requests on top of `.agents/skills/review/SKILL.md`.
  Focuses on cross-lane ownership, branch stacking, explicit measured performance test
  status (no "low risk" hand-waving), `tck-gfql` companion branches & xfail flips,
  `pyg-bench` regression pins, Wave 1-3 convergence, and merge/closeout readiness.
---

# Internal PR Disposition (`pygraphistry`)

Use this skill when preparing decision-ready dispositions for **internal (maintainer / lane)
PRs**. For external (fork) contributor PRs, use
[external-pr-disposition](../external-pr-disposition/SKILL.md), which adds mandatory
`screen-untrusted` LLM screening, fork CI approval, and public contributor response drafts.

## Prerequisites

1. **Re-verify live GitHub state before writing.** Query `gh pr list` and `gh pr checks`
   for exact current heads, draft flags, stack bases, and mergeability.
2. **Verify cross-lane ownership and stack order.** Record the owning lane, any upstream
   prerequisite PRs, and any companion `tck-gfql` or `pyg-bench` branches.
3. **Reproduce claims before reporting.** Do not report unverified worker/subagent claims
   as passing gates.

## Evidence required before requesting a decision

Use the [review acceptance map](../review/SKILL.md#requirement-to-evidence-closure)
for the current head and base. Keep the map in the review ledger and cite the
evidence in the disposition. For each applicable row, record expected and
observed behavior, environment, artifact and status. Explain exclusions.

- Check architecture, reuse and the long-term plan. Name the prerequisite,
  its owner and release order when a temporary fix depends on a later change.
- Run the same regression cases on the base and proposed head. Identify which
  fail before the fix, which serve as controls and which could not run.
- For persistent state, test upgrades, rollback, dependency and runtime changes,
  invalidation, permissions, corruption and concurrent access. Verify documented
  defaults, environment overrides and the off switch in a fresh process.
  Prove reuse on a second start with default paths and common permission masks.
- For optional dependencies, separate absent, broken or partially loaded,
  installed without visible hardware
  and installed with hardware. Record device masking separately from missing
  hardware. Test import order and actual backend dispatch.
  Record versions, controls and matched performance runs on affected workloads.
- Separate passed, failed, skipped, cancelled and pending checks. A mock, skip
  or fallback gives no evidence for the target backend. Verify user documentation
  and release notes against the tested behavior.

An absent map, missing required evidence or unresolved material limitation
blocks a merge or preauthorization request. Keep the work with its owner and
record the next test. A decision needed to unblock that test may be raised
separately with its precise scope. Before drafting feedback, check the latest
thread, recorded authority and other lanes for an existing reply or pending
request. Identify one feedback owner. Recheck after any head or base change.

## Which decisions belong in the report

Apply this filter at every queue size, including a single PR. Check current owner
instructions, standing grants, holds, and the latest head before drafting.

- Lead with decisions only the owner can make now. State what the answer unlocks,
  the options, your recommendation, and exact reply or clearance text. Rank by
  current owner priorities, then impact and urgency, including time-sensitive
  customer deliverables and contributors waiting for a decision.
- A standing grant counts as approval within its scope. Push the maintainer's
  own commits to their own PR branches after verifying ownership, destination,
  checks and a safe fast-forward. Preserve draft state. This grants no merge,
  force-push, publication of private material, or changes to a contributor's fork.
- Exclude routine work, already authorized actions, unchanged holds and unfinished
  engineering checks from decision requests. Reopen a decision only when the
  owner can resolve a specific blocker or new evidence changes the choice.
- If nothing qualifies, say so. Keep requested status separate. Record the
  responsible person or lane, next check and evidence of completion. Verify the
  resulting head, CI run or comment before marking work done. A dispatch alone
  does not establish completion.

For external CI, follow the screening and automatic approval procedure in
[external-pr-disposition](../external-pr-disposition/SKILL.md).

## Output Rules (Strict)

- **One self-contained section per PR.** Do NOT collapse PRs into summary tables or
  cross-references.
- **Bare actionable URL on its own line, unwrapped.** Put
  `https://github.com/graphistry/pygraphistry/pull/<N>` on its own line with no markdown
  link wrapper, no angle brackets, and no trailing prose.
- **Plain-English engineering context (no checkbox soup).** Explain the user-visible change,
  how the code works (files, design, choke-point/single-pass check), red-before-green
  verification, sister-engine / lazy-Parquet gaps, and real risks/limits.
- **Explicit Performance Test Status — never hand-wave "low risk".** Every PR touching GFQL,
  compute, layout, or engine paths MUST report measured before/after performance on target
  workloads (Airlines, Bluesky, or purpose-built triggering queries + nearby-query regression
  checks) vs `develop`. Mark untested cells `NOT RUN (perf test required)` or
  `N/A (pure docs/test/non-compute)`.
- **Surface follow-on issues up front.** List any follow-on `help wanted` / `good first issue` /
  `ai-friendly` issues or companion `tck-gfql` / `pyg-bench` PRs required.

## Per-PR Required Template

```markdown
### PR #<number> — <title>
https://github.com/graphistry/pygraphistry/pull/<number>

- **ACTION:** `<MERGE | SELF-MERGE (preauthorized) | HOLD / PERF-GATED | FINISH WAVE <N> | CLOSE>` — <1-line decision>
- **Owner / Head / Base / State:** `<lane/@login>` | `<sha8>` | `base=<base>` | `<Ready|Draft>` | `<MERGEABLE|CONFLICTING>` | **CI:** `<exact counts>`
- **Stack / cross-lane deps:** `<none | depends on #N | blocks #M>`
- **Why it did not land last time:** <concrete blocker>
- **Engineering context (plain English):**
  - *User-visible change:* <what changes>
  - *How the code works & tradeoffs:* <files, mechanism, choke-point/single-pass check>
  - *Red-before-green:* <exact failing count/symptom on develop vs passing on PR>
  - *Precision & dtype check:* <`float64 > 2**53`, mixed `int64`/`uint64`, `NaN` vs `null`, `LazyFrame` safety, signed zero, timestamp units — verified or N/A>
  - *Risks / edge cases / sister-engine gaps:* <real limits + follow-on issues>
- **Review-skill acceptance map (`.agents/skills/review/SKILL.md`):**
  - Review convergence: `SATISFIED | LIMITED | UNSATISFIED` (`<W>/3 waves, <B>B/<I>I/<S>S, <tokens>k/<1000>k`)
  - Correctness & tests / CHANGELOG / CI: `SATISFIED | LIMITED | UNSATISFIED`
- **Coverage matrix:**
  - *Engines:* pandas (`...`), Polars CPU (`...`), cuDF (`...`), Polars-GPU (`...`)
  - *Versions:* Python (`...`), pandas (`...`), Polars (`...`), RAPIDS (`...`)
  - *Platforms:* CPU (`...`), GPU (`...`)
  - *Data & tasks (commercial-sensitive):* Airlines (`...`), Bluesky (`...`), Cypher vs algos (`...`)
  - *Performance test status:* `<PASS (exact ratios/ms vs develop) | REGRESSION/FLAGGED | BLOCKED/QUEUED | NOT RUN (perf test required) | N/A (reason)>`
  - *`tck-gfql` vs `pyg-bench`:* `tck-gfql` (`<0 flips | N flips + companion branch>`), `pyg-bench` (`<pin/threshold status>`)
- **Follow-on issues / companion PRs:** `<list or none>`
```
