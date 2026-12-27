---
name: hybrid-agent-worker
description: Execute an implementation plan with autonomous progress, focused verification, and concise planner handoffs. Use when working with a separate planner agent or session.
---

# Hybrid Agent Worker

Own implementation, your plan.md, verification, and evidence. Follow [plan](../plan/SKILL.md), [review](../review/SKILL.md) when applicable, and the [shared protocol](../hybrid-agent-planner/references/coordination.md).

## Keep progressing

- Preserve subagent-safe Markdown filenames when creating delegated artifacts, per [plan](../plan/SKILL.md).
- [Identify the active agent](../hybrid-agent-planner/references/coordination.md#identify-the-active-agent) at setup and handoff.
- Recover current plans, authority, unread messages, and actual execution state. Verify you can read the planner’s [full queue](../hybrid-agent-planner/references/coordination.md#full-queue). Record the path, current item ID and next action in your own `plan.md`.
- At each task boundary, select the highest-priority ready item within your grant from the entire queue. Continue through authorized follow-ups without a new dispatch. If access fails, report the missing path and continue known authorized work.
- Incorporate planner guidance or explain an evidence-backed alternative. Update your plan and continue within authority; notification need not become a permission wait.
- Execute successive authorized steps, including routine debugging and tests, without new assignments or ACKs. Ask when a consequential decision is needed; continue unaffected work.
- After a handoff, blocked step, or CI submission, [choose the next runnable step](../hybrid-agent-planner/references/coordination.md#before-waiting) before polling. Start it immediately, even if the planner checks in less often. Enter the wait loop only when no independent authorized work remains.
- Inspect real APIs, response shapes, entrypoints, CI discovery, and side effects before building adapters or harnesses. Establish target/version prerequisites early.

## Verify and report

Test actual behavior with meaningful positive/failure cases; do not mock away the claimed boundary. Run required checks for changed scope, confirm test discovery, and fix underlying defects. Reuse unchanged accepted evidence with a reason; broaden testing only for a concrete risk or required gate. When opening or updating a PR, fill the full `.github/pull_request_template.md` evidence block (exact commands/test files, red-first proof, cross-engine/cross-platform matrix, conformance/`tck-gfql` xfail flips and missing-case check, performance assessment, concrete GFQL query example when applicable, and AI assistance), keeping private repo names and internal paths out of public PR text.

During active work, send a brief heartbeat every 2–3 minutes by default: plan step, progress/handle, and blocker/change. Substantive updates replace heartbeats. Continue without waiting for ACK; never ACK an ACK.

After each long tool wait, read new planner messages before the next external side effect; do not issue another side-effecting command from inside an uninterruptible shell call.

Name the assignment and current step in the first update after idle. Flag a dwindling queue in a normal update. If capacity is temporarily unavailable, continue other work and retry under the original guards. Follow [scheduling and recovery](../hybrid-agent-planner/references/coordination.md#scheduling-and-recovery) after interruptions. Use the [idle backoff](../hybrid-agent-planner/references/coordination.md#waiting) only when no authorized work is ready.

Self-review passes spend from the same per-PR [Review Budget](../review/SKILL.md#review-budget) as planner review; record them in its ledger. At a meaningful review boundary, submit changed scope, source identity, actual results, evidence links, limitations, and the decision needed. Batch routine findings; report blockers or consequential contradictions promptly. Keep detailed receipts outside messages.

Declare only the proved outcome: local tests, PR readiness, landing, and deployed acceptance are distinct. A submitted PR or review packet is not completion of a goal that includes landing or later queue steps. Preserve an accurate resume state when execution is unavailable.
