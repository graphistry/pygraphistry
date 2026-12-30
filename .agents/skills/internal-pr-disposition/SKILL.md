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

Follow the [GPU evidence gate](../review/SKILL.md#gpu-evidence-at-intake) before reviewing GPU implementations. Stop for missing author runs and offer CPU-only preparation.

## Prerequisites

1. **Re-verify live GitHub state before writing.** Query `gh pr list` and `gh pr checks`
   for exact current heads, draft flags, stack bases, and mergeability.
2. **Verify cross-lane ownership and stack order.** Record the owning lane, any upstream
   prerequisite PRs, and any companion `tck-gfql` or `pyg-bench` branches.
3. **Reproduce claims before reporting.** Do not report unverified worker/subagent claims
   as passing gates.

## Recover the previous decision before drafting

1. Start at the active private plan's resume section. Follow its report index
   to the latest version for this PR and the exact version the owner answered,
   including decisions made in chat. Search the handoff, decision log, holds
   and review records by PR number and full head SHA. Check both
   `reviews/<number>/` and `reviews/pr-<number>/` for earlier findings, test
   evidence and review budgets. Missing records leave authority and remaining
   budget unknown.
2. Save a new private report with a UTC timestamp, predecessor, full head and
   base SHAs and evidence links. Compare versions even on an unchanged head.
   Check comment and review IDs **and edits**, linked issues, CI, mergeability,
   release holds, test coverage and performance results. Carry unresolved
   concerns across rebases until evidence on the relevant revision clears them.
3. Apply later instructions in order. Reconcile each grant with verified
   receipts for replies, retargets, branch edits, overrides, merges and issue
   closures separately. Record any narrower scope, conditions and consumed
   permissions. Stop the affected action if records conflict.

For new decisions, lead with a prioritized table of **Type this**, **Recommend**
and **Why**. Give each independent action a distinct reply. Follow with the
complete per-PR sections in chat, including what changed, remaining authority
and exact proposed public text. Record the answer against the version it
addressed before acting. Keep prior versions intact and advance the private
index only after checking the report against its evidence.

## Which decisions belong in the report

The assigned maintainer owns technical review, verification, arranging any
required GitHub approvals and following through to a decision. Never ask
contributors to find, request or chase a reviewer. If someone disputes a
finding, investigate it and arrange escalation yourself. In a reply name
the next maintainer action. Skip a standalone status message when a decision
or a tested maintainer patch can close the loop.

Separate **permission to act** from **GitHub review needed now**. For the
latter, verify current protection, affected paths, author, eligible reviewers,
pending requests, existing approvals and exact head. Identify who must act,
the narrow review target and any prior engineering gate. A requested reviewer
alone does not prove exclusive responsibility. Do not send the owner unfinished
checks, automatic follow-ups, optional thanks or a separate redundant reply
as decisions. Where edits and integration form one bounded outcome, offer
one explicitly scoped conditional choice and explain the independent limits.
Revalidate older drafts against current instructions before reusing them.

Apply this filter at every queue size, including a single PR. Check current owner
instructions, standing grants, holds, and the latest head before drafting.

- Lead with decisions only the owner can make now. State what the answer unlocks,
  the options, your recommendation, and exact reply or clearance text. Rank by
  current owner priorities, then impact and urgency, including time-sensitive
  customer deliverables and contributors waiting for a decision.
- **Own-repo branch, Draft PR, push, and force-push autonomy.** On our own
  repositories (`graphistry/*`), creating branches, opening Draft PRs early
  (`gh pr create --draft`), pushing CI/review fixups, rebasing onto `develop`,
  and force-pushing (`git push --force-with-lease`) to your own (or your
  principal's/lane's) feature/PR branches are pre-authorized autonomous steps —
  never hold local patches waiting for maintainer permission, never ask for
  permission to branch/push/force-push/open a Draft PR on your own branch, and
  never submit `OPEN DRAFT`, `PUSH`, or `REBASE` on an owned branch as an owner
  decision ask. Open Draft PRs and rebase/push as soon as local smoke/lint
  passes so GitHub CI (CPU, GPU, coverage, CodeQL, RTD) and private review run
  in parallel. Preserve draft state until ready.
- **Collaborating on other internal staff's branches/PRs.** Teammate or
  other-lane PRs on `graphistry/*` are neither your own branch nor an external
  contributor fork:
  - Default to **non-invasive collaboration** — stack a follow-up branch/PR on
    top, comment on the PR, or coordinate with the owner, and keep attribution
    and provenance explicit.
  - Direct pushes or `--force-with-lease` on another staff branch may be
    allowed under explicit authorization or an active handoff grant.
  - For **in-between cases** (stale PRs, conflict/rebase fixes, urgent CI
    unblocks), exercise graduated autonomy with care on additive push vs
    `--force-with-lease` (prefer additive commits or stacked branches over
    history rewrites, verify no concurrent work is clobbered, and state
    provenance clearly).
  - The external open/takeover and fork-write gate applies to outside
    contributor PRs (per [external-pr-disposition](../external-pr-disposition/SKILL.md)),
    not our own branches.
- A standing grant counts as approval within its scope. On our own repos,
  your own (or authorized) branches allow pushes and `--force-with-lease`
  rebases after verifying ownership, destination, and local checks. This grants
  no merge into protected branches (`develop`, `master`, `main`),
  release/tag/publish, public self-review comment, publication of private
  material, external send, or changes to an outside contributor's fork.
- Exclude routine work, already authorized actions, unchanged holds and unfinished
  engineering checks from decision requests. Reopen a decision only when the
  owner can resolve a specific blocker or new evidence changes the choice.
- If nothing qualifies, say so. Keep requested status separate. Record the
  responsible person or lane, next check and evidence of completion. Verify the
  resulting head, CI run or comment before marking work done. A dispatch alone
  does not establish completion.

For external CI, follow the screening and automatic approval procedure in
[external-pr-disposition](../external-pr-disposition/SKILL.md).

## When to merge

Separate blockers to merging today from blockers to conditional approval.
When behavior and repair scope are bounded and the remaining checks have
objective pass criteria, propose one conditional grant. State the target,
permitted edits, merge method and any separate authority needed for fork
writes, replies, admin override or closure. Never infer one from another.

Name the owner and the evidence needed for each outstanding gate. If approval
must wait, explain the specific unresolved choice or risk and the trigger to
revisit. Pending tests alone do not explain why the owner must wait.

Before acting, recheck the actual head, base, scope, holds, review findings,
linked issues and required CI. Re-screen changed outside content. Respect
SHA restrictions. Stop on failed gates or out-of-scope changes. Once all
authorized conditions hold, execute without re-asking and record the verified
merge commit and issue state.

For any public response, follow the [maintainer reply attribution](../external-pr-disposition/SKILL.md#maintainer-reply-attribution) rules. Identify the human decision and the agent’s role separately, including for self-merges. Keep the attribution in the proposed text.

## Before requesting another revision

Explain which combination the submitted tests missed and why the new
case matters. Ask for a bounded check of the related cases in the same
reply. For a hot path, include the performance request in the proposed
message itself. Cover a triggering input and two nearby controls. Check
exact rows before timing, record versions and input sizes, repeat both
revisions and compare peak memory when allocations change. If an output
is wrong, report the mismatch and time a correct control instead. Explain
which wider benchmarks, route checks and devices maintainers will cover.
Revisit pending recommendations affected by the same gap. Respect prior
messages, permissions and review limits.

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

- **ACTION:** `<MERGE | PREAUTHORIZE MERGE | SELF-MERGE (preauthorized) | HOLD / PERF-GATED | FINISH WAVE <N> | CLOSE>` — <1-line decision>
- **GitHub review** — <required reviewer, requested or approved, next maintainer step and timing>
- **Owner decision now** — <exact grant, existing authority or specific obstacle to preauthorization>
- **Merge when** — <owners, observable pass criteria and stop conditions>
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
