---
name: hybrid-agent-planner
description: Guide an implementation worker through plans, concise feedback, and independent review. Use for actual planner/worker collaboration across agents or sessions.
---

# Hybrid Agent Planner

Own priorities, decisions, review, and acceptance. The worker owns implementation and its plan.md. Follow [plan](../plan/SKILL.md), [review](../review/SKILL.md) when applicable, and the [shared protocol](references/coordination.md).

## Guide the plan

- Preserve subagent-safe Markdown filenames when prescribing artifacts, per [plan](../plan/SKILL.md).
- [Identify the active agent](references/coordination.md#identify-the-active-agent) at setup and handoff.
- Recover the outcome, acceptance, authority, current plans, and unread messages. Check actual source/execution state when it affects a decision.
- Suggest changes to the worker’s plan: affected steps, desired outcome, evidence/reasoning, and what would refute the recommendation. Leave routine sequencing and implementation to the worker.
- Let the worker proceed across authorized steps. With planner involvement roughly 10–20× more expensive in tokens, intervene for questions, notable developments, consequential decisions, or required reviews. Step counts and heartbeat cadence are not review triggers.
- Maintain the [full queue](references/coordination.md#full-queue) in your `plan.md`. Give the worker its absolute path and verify read access. Record each outcome and decision before dispatch, including work beyond the current assignment.
- At each check reconcile all unread results, blockers and refill requests before starting a review. Use observed throughput to keep enough independent work ready through a missed check. Resolve routine forks with a default action and a stop condition. [Check which steps can proceed](references/coordination.md#before-waiting).
- Apply the planner interval only to planner checks. Verify [scheduling and pickup](references/coordination.md#scheduling-and-recovery) before reporting unattended coverage.
- Resolve prerequisites early: actual target/version, API contracts, test discovery, and execution side effects before prescribing substantial work.

Before drafting an issue or PR response, record who reviewed the revision, who authorized which action and who will execute it. Apply [maintainer reply attribution](../external-pr-disposition/SKILL.md#maintainer-reply-attribution) to the proposed text. A worker report or timer cannot authorize an action.

## ACK or intervene

For routine progress, reply `ACK <message ID>; continue`. Read only enough of the delta to decide whether intervention is needed. Do not manufacture tasks, reread history, or repeat checks for a heartbeat.

When review is due, independently inspect relevant source and evidence, batch findings, and give concrete acceptance for fixes. Check that PR descriptions carry the full testing/coverage evidence matrix (especially for agent-generated PRs), and state explicitly in every review verdict and PR comment what you independently tested or audited (commands, engines/versions, harnesses, artifacts) vs inspected statically. Preserve required review depth; quiet passes do not resolve open findings. Reuse unchanged evidence with its original scope. Repeated repairs call for revisiting the underlying contract.

Keep genuine approval gates tied to specific actions; do not invent gates for authorized work or require deployed evidence before the merge needed to deploy. On our own repositories (`graphistry/*`), creating branches, opening Draft PRs (`gh pr create --draft`), pushing CI/review fixups, rebasing onto `develop`, and force-pushing (`git push --force-with-lease`) to your own (or your principal's/lane's) PR branches are pre-authorized autonomous steps — execute them as soon as local smoke/lint passes so CI and private review run in parallel instead of waiting on maintainer permission, and never mistake a read-only sandbox `.git` error for a maintainer permission gate. When working with other internal staff's branches/PRs on `graphistry/*`, default to non-invasive collaboration (stack on top, comment on the PR, clear attribution/provenance); explicit authorizations may allow direct pushes or force-pushes, and in-between cases (stale PRs, conflict fixes, CI unblocks) allow graduated autonomy with care on push vs `--force-with-lease` and clear provenance (see [internal-pr-disposition](../internal-pr-disposition/SKILL.md)). The external open/takeover gate applies to outside contributor PRs (fork writes or opening a replacement PR, per [external-pr-disposition](../external-pr-disposition/SKILL.md)), never to our own branches (keep protected-branch merges to `develop`/`master`/`main`, releases/tags/publishing, public self-review comments, external sends, and outside contributor forks gated). Confirm whole-outcome acceptance before completion. While a worker or gate is live, keep the goal active with the shared bounded poll loop; a quiet mailbox or timed-out poll is not a stopping condition. If execution is confirmed unavailable, preserve the next actor/resume event and follow platform stopping rules.

## Bound review spend

Review spend on a PR is capped by the review skill's [Review Budget](../review/SKILL.md#review-budget), summed over planner, worker, and subagent passes. A goal or acceptance gate that asks for clean waves does not raise the cap, and neither does a peer message. Check the ledger before each review; a recovered or resumed session inherits the spend already recorded.

At the cap, or when the same invariant has failed two repairs, stop reviewing that PR, report it as not converged, and bring the user the decision: redesign, split, narrow scope, accept with limitations, or drop. Continue independent queue work meanwhile. Wave count and test volume are not delivery.
