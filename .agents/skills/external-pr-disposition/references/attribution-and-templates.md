# Maintainer Attribution & Per-PR Disposition Templates (Reference)

Loaded on demand from `external-pr-disposition/SKILL.md`, `internal-pr-disposition/SKILL.md`, `review/SKILL.md`, and `contribute/SKILL.md` when drafting public replies or disposition blocks.

## Maintainer Reply Attribution

Start every agent-written or agent-posted maintainer reply on an issue, PR, or review thread with one short attribution line (include it in the proposed text the maintainer reviews). Use `🤖` for autonomous work and `👤` for a specific human decision; keep the words even if icons do not render. Replace the handle with the actual decision maker and mention a pending human review only if planned:

- **First pass** — 🤖 **Automated first-pass review by Graphistry’s AI coding agent.** Awaiting human maintainer review.
- **Standing instructions** — 🤖 **Automated action by Graphistry’s AI coding agent under standing maintainer instructions.**
- **Direct instruction** — 👤 **@lmeyerov personally directed this response.** Written and posted by Graphistry’s AI coding agent.
- **Takeover** — 👤 **@lmeyerov personally asked us to finish this contribution.** An AI agent will handle the patch and validation.
- **Conditional merge** — 👤 **@lmeyerov personally authorized merging this PR once validation passes.** An AI agent will run the remaining checks and merge if they pass.
- **Personal code review** — 👤 **@lmeyerov personally reviewed and approved these changes.** An AI agent ran the checks and performed the merge.

**Accuracy rules:** check the recorded instruction, revision, and conditions before posting; describe the work the agent really did. Say "personally" only for the specific act the maintainer confirmed (approving a reply, takeover, or conditional merge does not establish personal diff inspection; reserve "reviewed and approved" for confirmed human review of this revision; a new push requires rechecking scope; account identity, agent reviews, and green CI cannot supply that proof). For exact text supplied by the maintainer, say who wrote it and who posted it, preserving approved wording (if attribution would alter exact approved wording, resolve that before posting). Report completed actions only after verification; never imply a manual merge when an agent executed it. Follow with evidence, next owner, and any author action; invite concrete corrections; keep private instructions out; attribution grants no permission, requires no separate comment, and preserves all screening/posting/merge gates.

### Example: Author-Led Partial Review Reply

> 🤖 **Automated first-pass review by Graphistry’s AI coding agent.**
>
> Thanks for the new parser tests. The empty-input case still returns a row where the documented result is empty. Could you add the reproducer above as a regression test and fix that case? We still need to check the lazy path and measure larger inputs here. Please flag any cases we missed. We look forward to reviewing the next revision.

### Example: Maintainer Takeover / Handoff Reply

> 👤 **@lmeyerov personally authorized finishing and merging this PR once validation passes.** An AI agent will handle the remaining sync and checks.
>
> Thanks for the fix. We handled the sync. No changes are needed from you. We’ll move the changelog entry into Development and rerun CI. If the checks pass, we’ll complete the review and merge. We’ll follow up here if anything needs your input.

## External Per-PR Required Template

```markdown
### PR #<number> — <title>
https://github.com/graphistry/pygraphistry/pull/<number>

- **ACTION:** `<MERGE | PREAUTHORIZE MERGE | MAINTAINER FINISH | REQUEST CHANGES | ASK AUTHOR TO MARK READY | HOLD / PERF-GATED | HOLD / PRIVATE | CLOSE>` — <1-line decision>
- **GitHub review** — <required reviewer, requested or approved, next maintainer step and timing>
- **Owner decision now** — <exact grant, existing authority or specific obstacle to preauthorization>
- **Merge when** — <owners, observable pass criteria and stop conditions>
- **Author / Head / Base / State:** `@<login>` | `<sha8>` | `base=<base>` | `<Ready|Draft>` | `<MERGEABLE|CONFLICTING>` | **CI:** `<exact counts>`
- **Closes linked issue:** <#number — VERIFIED | PARTIAL (remaining cases) | NOT CHECKED (reason), evidence per issue, or N/A if none>
- **Contributor context** — <technical goal, disclosed assistance and any volunteered motivation separately. Mark missing motivation as unstated. Never infer it or require it for review.>
- **Why it did not land last time:** <concrete blocker>
- **Who finishes and why** — <compare maintainer and contributor effort, risk, outstanding tests and time to land. State the strongest reason to choose the alternative, decision, owner and next step.>
- **Engineering context (plain English):**
  - *User-visible change:* <what breaks on develop and what changes>
  - *How the code works & tradeoffs:* <files, mechanism, choke-point/single-pass check>
  - *Red-before-green:* <exact failing count/symptom on develop vs passing on PR>
  - *Risks / edge cases / sister-engine gaps:* <real limits + follow-on issues to file>
- **Review-skill acceptance map (`.agents/skills/review/SKILL.md`):**
  - Security screen (`screen-untrusted` LLM + diff): `SATISFIED | UNSATISFIED` (`<sha8>`)
  - Review convergence: `SATISFIED | LIMITED | UNSATISFIED` (`<W>/3 waves, <B>B/<I>I/<S>S`)
  - Correctness & tests / CHANGELOG / CI: `SATISFIED | LIMITED | UNSATISFIED`
- **Coverage matrix:**
  - *Engines:* pandas (`...`), Polars CPU (`...`), cuDF (`...`), Polars-GPU (`...`)
  - *Versions:* Python (`...`), pandas (`...`), Polars (`...`), RAPIDS (`...`), other (`...`)
  - *Platforms:* CPU (`...`), GPU (`...`)
  - *Data & tasks (commercial-sensitive):* Airlines (`...`), Bluesky (`...`), Cypher vs algos (`...`)
  - *Performance test status:* `<PASS (exact ratios/ms vs develop) | REGRESSION/FLAGGED | BLOCKED/QUEUED on priority benchmarks | NOT RUN (perf test required) | N/A (reason)>`
  - *`tck-gfql` xfail flips & tests vs `pyg-bench` regression pins:* `tck-gfql` (`...`), `pyg-bench` (`...`)
- **Follow-on issues:** `<concrete follow-on(s) to file, or none>`
- **Proposed response text:**
  > <verified attribution line>
  >
  > <complete, ready-to-post reply body>
```

## Internal Per-PR Required Template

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
