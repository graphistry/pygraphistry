# Review Wave, Adversarial & Convergence Templates (Reference)

Loaded on demand from `.agents/skills/review/SKILL.md` when producing wave artifacts, adversarial disproofs, acceptance maps, or final reports.

## Severity & Artifact Layout

- `BLOCKER`: merge must not proceed | `IMPORTANT`: fix before merge | `SUGGESTION`: non-blocking.
- Layout under `plans/<task>/waves/wave-<N>/` (subagent filenames follow `.agents/skills/plan/SKILL.md` basename rules):
  - `<dimension>/issues-<file-slug>.md`, `<dimension>/<dimension>-report.md`
  - `adversarial/<finding-id>.md`, `adversarial/adversarial-report.md`
  - `wave-report.md`

## Per-File Findings Format

```markdown
## <file>
### Findings
- [BLOCKER] <description> — <file>:<line>
- [IMPORTANT] <description> — <file>:<line>
- [SUGGESTION] <description> — <file>:<line>

### Evidence
- <diff/code/test evidence with file:line references>
```

## Adversarial Pass (Required Every Wave)

Attempt disproof for every finding and assign `CONFIRMED`, `DOWNGRADED`, or `REJECTED` (only `CONFIRMED`/`DOWNGRADED` carry forward). Each adversarial file records: original claim, disprove attempt, verdict, and concrete proof (`file:line`, diff excerpt, or test output).

## Wave Summary (`wave-report.md`)

Record: inputs (diff SHA/range, dimensions, files), post-adversarial counts by severity, fixes applied (if `fixes=inline`), finding resolution ledger (`FIXED`, `UNFIXED`, `DEFERRED`), and convergence signal.

## Phase 3: Acceptance Map & Convergence Report (`plans/<task>/final-report.md`)

Before writing `final-report.md`, build an acceptance map so green aggregate counts cannot hide unmet requirements:

| Requirement | Status | Evidence / limitation |
| --- | --- | --- |

Map every review requirement to `SATISFIED`, `LIMITED`, or `UNSATISFIED`; record expected vs observed behavior, environment, artifact, and explain exclusions; cite tests, engine/platform capability, dependencies, performance evidence, and documentation (including `CHANGELOG.md`) separately. Check architecture, reuse, and long-term plan (name prerequisite, owner, and release order when a temporary fix depends on a later change). Preserve still-valid evidence, distinguish same-seam from aggregate evidence, state unsupported-scope limits without inflating coverage, and recheck the final full diff after late repairs.

Include in `final-report.md`:
- summary (waves run, convergence status, budget spent, overrides)
- **What the reviewer tested / verified:** exact commands, engines/versions, adversarial harnesses/replays run, artifacts audited, and static-only scope (also include a concise version in any drafted/posted PR comment)
- per-wave table (new findings + advance signal) and resolution matrix (non-rejected findings)
- sections: `Blockers`, `Important`, `Suggestions`, `Rejected/False Positives`, `Methodology`

## Phase 4: Output Behavior

- **`findings`:** keep full artifacts in `plans/<task>/`; output concise terminal summary (target, mode, fixes policy, waves/convergence, per-wave counts, `FIXED` vs `UNFIXED`/`DEFERRED`, path to `final-report.md`).
- **`pr-comments`:** draft in `plans/<task>/comment-drafts/`, ask explicit confirmation, then post inline + top-level comments with `gh`.
- **`both`:** complete `findings` artifacts first, then `pr-comments` flow.
