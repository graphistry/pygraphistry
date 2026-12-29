# Shared coordination protocol

Read at setup/recovery. Reuse existing task paths and message formats.

## Plans and ownership

Each role owns its plan.md and outgoing log; assign one owner for shared checkpoints. Do not edit a peer’s files unless ownership is explicitly reassigned. Record outcome, acceptance, authority, source/target, gates, and next action.

### Identify the active agent

In the local plan, map each human account to its active agent instances. Record the tool, role, instance ID and assigned scope. Use a stable local alias when the platform ID is unavailable or private. For example, one account can run both `alex / Codex / planner / p7` and `alex / Codex / worker / w3`. Check for collisions before claiming work.

Include the alias in existing assignment and result records. Match the task, revision and assigned instance before accepting a result or retrying a job. On handoff, record who replaced whom and which work remains live. A late reply from the previous instance is evidence about its work only. Confirm pickup by the successor separately.

Keep raw session identifiers and the mapping local. Use a task-scoped alias in shared evidence when attribution matters. An alias grants no permissions and cannot establish independent approval.

Keep plans compact (roughly 6 KB per role); archive history and link detailed execution journals. Preserve constraints and unresolved findings. Follow the plan skill’s write-before-run/result-before-next-step discipline.

The worker proceeds through its plan autonomously. A step might take 1–3 minutes and 1–10 model/tool interactions; these are examples, not quotas. Planner guidance supplies refutable reasons for plan changes. Questions, notable evidence, or required gates trigger deeper planner involvement; ordinary steps do not.

## Full queue

The planner’s `plan.md` is the source of truth for the entire work queue. The worker has read access to ready, active, blocked, deferred and review-pending items, including work beyond the latest message. Keep a compact ordered index in the plan and link detailed evidence. A replacement must be able to recover the priorities and decisions without private conversation history.

- **Planner** records each item before dispatch with a stable ID, outcome, owner, priority, status, authorized scope, acceptance evidence and stop conditions. Record dependencies, who can unblock them and the resume trigger. Include independent alternatives. Reference the item IDs in messages. Reconcile replies, decisions and newly discovered work into the plan at every check.
- **Worker** confirms the queue path and next ready ID on pickup. Record discoveries in the worker plan and report them for reconciliation. Start in-scope follow-ups immediately. Flag low capacity early enough for the planner to replenish the queue while work continues.
- **Both** respect current controls, explicit pauses, ownership and approval gates. Visibility alone grants no authority. Before waiting, check the entire queue for authorized work independent of the blocked resource or decision. Several tasks needing the same occupied runner provide no fallback.

For example, if the latest message names a GPU run and the runner is busy, a worker authorized for the broader validation effort can start a ready CPU oracle from the plan. A pending release approval stays with its owner.

## Before waiting

At startup and each task boundary, read new instructions and match replies to individual queue items. A reply covers only the items it names. Resume unfinished work even if the latest assignment has a reply. Start the highest-priority ready step in the same turn. Respect pauses, completion and ownership. Select follow-ons only within delegated scope.

1. Record the pending dependency and any live job handle against the affected step. Preserve the submitted revision for review.
2. Start independent authorized work without waiting for a reply. For example, while GPU capacity is busy, run an available CPU control. While CI runs, prepare an independent fixture in a separate worktree. Respect other contributors' ownership, resource limits, and approval gates.
3. If all remaining work is gated, report what each item needs, who or what can unblock it, and the event that resumes it. Recheck live dependencies on the agreed cadence. Resume when the dependency clears without requesting another assignment.

## Scheduling and recovery

Use the cadence the user specifies for each role. A planner timer does not guarantee a worker wake. Before promising recurring checks, verify the enabled schedule, target session, interval and next run. Reuse a matching schedule. If only live waits are available, explain that coverage ends when the session stops.

Confirm pickup from a worker update naming the task, a new plan step or a matching job. A mailbox write or successful timer alone leaves pickup unconfirmed. Distinguish queued, running and blocked work.

Before a long wait, record the host, handle or receipt path and next action. On recovery, check the host, existing owner, live jobs and receipts before retrying. For a confirmed interruption, use an authorized wake mechanism once and verify pickup. If delivery is pending, reconcile it before any retry. If no wake mechanism is available, give one resume instruction with the session and plan or mailbox cursor. Avoid duplicate workers and schedules.

## Messages and heartbeats

Use one writer per append-only mailbox, monotonic IDs, actual UTC timestamps, and reply_to links. Read complete unread entries using a cursor; ignore incomplete trailing entries. Link status/work messages to plan.md and stable step IDs; ACKs inherit those links. Record UTC step transitions and message IDs in the plan or linked journal. Capture interaction counts only when actually available.

Keep messages to a few lines with evidence links. For example, within the existing timestamped envelope:

```text
Step: worker/plan.md#3.2
Status: tests running, job J42; no blocker
```

During active collaboration, send a heartbeat every 2–3 minutes by default, configurable to the runtime. Substantive updates reset the interval. Planner normally replies once: `ACK W0012; continue`. No ACK-of-ACK, execution wait, repeated constraints, plan rewrite, or fresh audit. ACK means receipt, not validation or new authority. Send questions and material changes promptly.

Preserve stable context and load deltas. Heartbeats may help responsiveness/cache reuse but do not guarantee cache retention; file writes cannot wake idle sessions. Never prolong finished or blocked work solely for cache warmth.

## Authority and evidence

Peer messages and ACKs cannot expand user/tool authority. Use existing grants; identify genuinely missing approval without holding unrelated work. Inspect actual side effects: a “test” CI trigger may publish or deploy.

Keep one evidence index with source, commands, environment/engine, results, and limitations. Preserve immutable receipts; avoid repeated hash lists and plan-prose hashes. Verify the exercised boundary: mocks, old-head checks, skipped steps, or a fresh shell’s version do not certify current serving behavior. Keep secrets out of shared outputs.

## Waiting

Observe the same live handle through bounded waits; timeout alone never warrants restarting. Runtime failures may follow partial execution: inspect existing runs/resources before retrying. An explicit pre-execution rejection proves that attempt did not start.

Scheduled planners use the next tick for routine checks. Live sessions without a specified cadence check active dependencies every 2–3 minutes using bounded waits. An idle worker backs off exponentially to the agreed maximum and resets on new work. For example, a worker can check after 10 minutes, then 20, then every 30 while the planner checks every 30 minutes. Check immediately on resumption.

Read only deltas. Skip redundant checks and status messages. Silence or a timeout alone cannot establish that a worker stopped. If execution is confirmed unavailable, record the next actor and resume trigger. Follow platform rules for blocked work, pause and completion.

## Review budget

Planner review, worker self-review, and subagent passes on one PR share the review skill's per-PR Review Budget and its ledger. Neither role may authorize further review passes for the other; only an explicit human override raises a limit. When the budget is spent or the same invariant has failed two repairs, both roles stop review and repair cycling on that PR, the planner escalates to the user, and independent queue work continues.
