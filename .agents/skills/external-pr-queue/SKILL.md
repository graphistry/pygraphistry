---
name: external-pr-queue
description: Reconcile PyGraphistry external PRs with the private GitHub Project. Use at intake, owner changes, review handoffs and closeout. Track action-specific permission, waiting time and the next step.
---

# External PR queue

Use one queue for all outside contributors, including drafts. An agent owns
follow-through even while another person owes the next action. A private
communication restriction changes who can send a reply. Keep the same queue,
priority rules, screening and CI.

## Who acts next

Pick exactly one **Action**. Keep the next step short and testable.

| Action | Next owner | Enter when | Leave when |
|---|---|---|---|
| `agent-review` | Agent | New PR, push, substantive reply, reopened PR or pending checks | Record the finding, verification result or decision needed |
| `author-revision` | Contributor | A verified request awaits an answer or a change, or only draft readiness remains | On response, push or ready event, return to review |
| `maintainer-decision` | Maintainer | A specific decision and a complete recommendation are ready | Record the exact decision and start the permitted action |
| `agent-fix` | Agent | A bounded repair is authorized | Re-screen the result and verify the affected behavior |
| `agent-land` | Agent | A current merge grant covers this work, including remaining conditions | Verify the merge or record the concrete stop and next owner |

A draft can need review. A green PR can still need a fix. A proposed reply
stays with the agent or maintainer until delivery is verified. When the agent
can resolve a blocker, keep the action with the agent.

## Reconcile before acting

1. Page through open PRs, including drafts. Compare repository, PR number,
   head and base SHAs, readiness, comments, review threads, required checks
   and mergeability with the previous snapshot. Check actual remote effects
   before retrying any write.
2. Recover the last versioned disposition, review budget, holds, grants and
   receipts from the active planner's private records. Compare the reviewed
   revision with the live one. A board entry never authorizes an action.
3. Follow [screen-untrusted](../screen-untrusted/SKILL.md) on new content.
   Require a written pass on each new head before checkout, tests or CI
   approval. Check the run and head again before approving eligible CI under
   standing authority, including drafts. Use
   `scripts/check_ci_approval_guard.py` (offline, sandboxed) to verify the
   verdict, manifest checksums, run state and base ancestry before issuing the
   direct `gh api -X POST .../approve` call, and `scripts/check_release_boundary.py`
   (offline, sandboxed) to verify `CHANGELOG.md` placement before asking to
   merge. Verify the result.
4. Use [review](../review/SKILL.md) and
   [test-amplification](../test-amplification/SKILL.md). Recheck prior
   findings and changed behavior. Reuse applicable evidence. Respect caps.
   Use [external-pr-disposition](../external-pr-disposition/SKILL.md) for
   decision packets and private reply drafts.
5. Work through authorized landings, stalled grants, contributor replies
   and aging first reviews. Rank by impact, dependencies and time waiting.
   Escalate a stopped grant promptly with the smallest decision that resolves it.

## Grants and return paths

Compare a revision with the change the maintainer actually authorized.
Where the grant allows discretion, a note relocation, typo fix or equivalent
sync can retain it. Record why the change is immaterial and what you rechecked.
An explicit SHA limit, changed behavior, wider edit or new risk stops that
action. Re-screen the new head and verify checks and GitHub approvals in
either case. A spent action cannot be repeated on the strength of a new SHA.

Record each action separately in the private ledger. Include the source,
target revision or allowed family of revisions, permitted edits, conditions,
state and verified receipt. Distinguish proposed, conditional, executable,
used, suspended and superseded. Preauthorization is permission subject to
conditions. Verify each condition before exercising it once.

- Permission to reply covers only that reply. Check delivery before asking
  the author to act. Draft-only communication stays private.
- A takeover covers the specified repair. Verify fork write and sync scope
  separately. A fix or CI approval conveys no review or merge permission.
- For “merge when the author fixes X”, return to review on the next push.
  Verify X and scope on that revision. If the grant covers it, continue
  without asking again. Stop on a different change or an exact-SHA mismatch.
- A base move reopens integration. Check the prospective merge, release
  notes and required checks. A conflict needs a permitted resolution.
- Check any authority to submit a formal review separately. Verify GitHub
  counts it. Before a permitted merge recheck head, base, holds, issue
  closure, conversations, CI and protection. Notify the coordinating lane
  when required. Never bypass protection.

## Before the maintainer goes offline

Review every open agent-owned item with passing checks and every stalled
grant. For each, give the next concrete check and owner or present a scoped
decision now. When the remaining gates have objective pass criteria, offer
conditional approval before waiting for them. Check the prospective merge,
including release-note placement, before asking. Count actual landings,
ready decisions, and work still owned by the agent separately. Keep the
forecast tied to permissions and prerequisites.

## Private GitHub Project

At every transition and scheduled reconciliation, confirm the configured
project is private. Match cards by repository and PR node ID. Add missing
open PRs once. Refresh only changed fields and read them back.

- **PR state** mirrors Draft or Ready for review. **Status** tracks work.
  Keep the next owner and action when blocked. Record the primary **Blocker**
  and the exact next check in **Next action**.
- **Priority** reflects urgency. **Waiting since** changes only at an owner
  handoff. For unknown history use the first observed date and mark it as
  a lower bound in the private log. Preserve it across polls and CI retries.
- **Authorization** summarizes the current grant. **Grant scope** records
  relevant limits and spent actions. The private ledger retains every grant.
- Keep active views filtered to `is:open`. After merge or closure verify the
  commit or closing event and linked issue state. Record the outcome, then
  archive the item. On reopen restore it, recheck authority and resume review.
- Repository labels on public PRs are public. Keep private fields off the PR.
  Mirror Action to a repository label only when enabled by the maintainer.
  Check label-triggered workflows first. Preserve all unrelated labels.

Report arrivals, verified merges, unmerged closures, stalled authorizations
and oldest waits separately. Count outcomes once per PR.
