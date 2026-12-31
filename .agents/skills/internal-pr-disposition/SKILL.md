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

Use for **internal (maintainer / lane) PRs**. For external (fork) PRs, use [external-pr-disposition](../external-pr-disposition/SKILL.md). Follow item 4 ([GPU evidence gate](../review/SKILL.md#cheap-intake-gates-before-spending-a-review-wave)) before reviewing GPU implementations (stop on missing author runs and offer CPU-only preparation).

**Shared protocol & template:** follow [Recover Previous Decisions, Decision Filter & Merge Gates](../external-pr-disposition/SKILL.md#recover-previous-decisions-decision-filter--merge-gates) (Internal Branch & Push Autonomy below supersedes the fast-forward-only standing-grant note in `external-pr-disposition`) and use the [Internal Per-PR Required Template](../external-pr-disposition/references/attribution-and-templates.md#internal-per-pr-required-template) + [Maintainer Reply Attribution](../external-pr-disposition/references/attribution-and-templates.md#maintainer-reply-attribution) (including for self-merges).

## Prerequisites

1. **Re-verify live GitHub state:** query live `gh pr list` and `gh pr checks` for exact heads, draft flags, stack bases, and mergeability.
2. **Verify cross-lane ownership & stack order:** record owning lane, upstream prerequisite PRs, and companion `tck-gfql` or `pyg-bench` branches.
3. **Reproduce claims before reporting:** never report unverified worker/subagent claims as passing gates.

## Internal Branch & Push Autonomy (Distinct from External Forks)

- **Owned (or principal's/lane's) branches on `graphistry/*`:** pre-authorized for creating branches, opening Draft PRs early (`gh pr create --draft`), pushing fixups, rebasing onto `develop`, and `--force-with-lease`. Never submit `OPEN DRAFT`, `PUSH`, or `REBASE` on an owned branch as an owner ask; push once local smoke/lint passes so CI and private review run in parallel, preserving draft state until ready.
- **Other internal staff's branches/PRs:** default to non-invasive collaboration (stack on top, comment, clear attribution/provenance). Direct push/force-push requires explicit authorization; in-between cases (stale PRs, conflict fixes, CI unblocks) allow graduated autonomy with care on additive push vs `--force-with-lease` and clear provenance. Outside forks keep the takeover/fork-write gate in `external-pr-disposition`.
- **Hard gates (always require approval):** protected merges (`develop`, `master`, `main`), releases/tags/publish, public self-review comments, publishing private material, external sends, and outside contributor forks.
- **GitHub review vs permission to act:** separate them explicitly; verify branch protection, affected paths, author, eligible reviewers, pending requests, existing approvals, and exact head (a requested reviewer alone does not prove exclusive responsibility); state who must act, the narrow review target, and any prior engineering gate. Keep requested status separate (record responsible person or lane, next check, and evidence of completion); use `external-pr-disposition` for external CI screening/approval. Maintainers own technical review and arranging approvals—never ask contributors to chase reviewers. Exclude routine work, pre-authorized/already-authorized actions, unchanged holds, and unfinished checks from owner asks; verify head/CI/comment receipts before marking work done (a dispatch alone is not completion).

## Output Rules (Strict)

- **Do not abbreviate formal disposition reviews in chat.** After the decision table, give the full required template for every PR presented for decision, including a repeat decision or a request for one more review wave. A table, link, attachment or earlier message may supplement the answer. Never substitute one for the complete in-chat sections.
- Before sending, read each section on its own. Can the maintainer tell what changes, why it stalled, what you recommend, what remains authorized and which correctness, performance and other acceptance gates passed, failed or were not run? For performance-sensitive changes, identify the risk and report paired baseline and head measurements with versions, routes and workloads. Explicitly cover Airlines, Bluesky, LDBC and GraphBench. Distinguish earlier revisions from the current head, and explain any N/A. Include the exact proposed public text when applicable.
- Lead new decisions with a prioritized **Type this / Recommend / Why** table (distinct reply per independent action), followed by one **self-contained section per PR** in chat using the [Internal Per-PR Required Template](../external-pr-disposition/references/attribution-and-templates.md#internal-per-pr-required-template) — never collapse PRs into summary tables or cross-references, and include what changed, remaining authority, and any exact proposed public text in chat.
- **Bare unwrapped URL on its own line** (`https://github.com/graphistry/pygraphistry/pull/<N>` — no markdown link wrapper, angle brackets, or trailing prose).
- **Plain-English engineering context** (no checkbox soup; user-visible change, mechanism/choke-point/single-pass check, red-before-green, precision/dtype check, sister-engine/lazy-Parquet gaps, real risks).
- **Explicit Performance Test Status** (mandatory for every PR touching GFQL, compute, layout, or engine paths: measured vs `develop` on Airlines/Bluesky/triggering queries + controls — never hand-wave "low risk"; mark `NOT RUN (perf test required)` or `N/A (pure docs/test/non-compute)`).
- **Surface follow-on issues (`help wanted`, `good first issue`, `ai-friendly`) & companion `tck-gfql` / `pyg-bench` PRs up front.**
