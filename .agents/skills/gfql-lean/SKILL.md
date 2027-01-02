---
name: gfql-lean
description: Write or review Lean proofs of GFQL behavior and track which production cases they cover.
---

# GFQL proofs in Lean

Extend [contribute](../contribute/SKILL.md) and [review](../review/SKILL.md).
Prefer the full supported input range. Small results and counterexamples
are welcome. A fixed graph illustrates one case. Which inputs can vary?

## Author

- Target `develop`, credit AI assistance and include a [release note](../../../changelog.d/README.md).
  Lean checks replace red-first and runtime evidence for proofs with only
  supporting prose and a note. Apply normal gates to mixed changes.
- Mirror modules under `graphistry/compute/` in `proofs/lean/code/`, e.g.
  `gfql_fast_paths/method/Claim.lean` or `gfql_fast_paths/method/Claim/{Proof.lean,README.md}`.
  Keep existing paths. Link other targets from one home. Prefer descriptive
  namespaces, minimal imports and `proofs/lean/shared/` for reusable definitions.
- Personally review and check every file. Use the project pin where present.
  Otherwise we review on Lean 4.37.1. Run `lean --version` and, for standalone
  files, `lean -DwarningAsError=true Example.lean` from the same directory.
  Temporarily add `#print axioms Namespace.theoremName` per main theorem and rerun.
- Under **Validation** give the tested commit, version, files, commands, results,
  warnings, one elapsed time and actual axiom output. For Lake say clean or
  incremental. A summary linking a PR comment with details works too.
  Cite optional artifacts in a comment with commit, link and result.
  Keep generated logs, traces, compiled files and caches out of Git.

## Coverage

In the proof header or adjacent README link the method and name the execution
branch. Keep one note per claim. For a counterexample name the rule it refutes.

- **Proved in the model** — theorem, quantified inputs, assumptions and conclusion.
- **Checked in GFQL** — regression, engine, inputs and path exercised, or untested.
  Identify any separately proved implementation correspondence.
- **Open** — missing cases and next generalization. A forward hop with generated
  IDs leaves reverse hops and supplied IDs open.

For several claims link them from the method README and list gaps. Index shared
gaps once at the module or folder as needed.

## Review

- After screening, independently check the exact revision in approved isolation.
  Record files, commit, toolchain, commands, warnings and results. Compare all
  sources to actual build coverage. Audit transitive axioms per main theorem.
  Block admissions, unchecked shortcuts and unexpected axioms. If verification
  is unavailable, report NOT RUN and escalate.
- Read definitions and quantifiers before tactics. Check for weaker guarantees,
  impossible premises and assumed conclusions. Verify callers establish the
  premises and use the result correctly. Distinguish shortcuts from fallbacks.
- Try a plausible mistake. Membership can hide a missing `drop_duplicates()`
  before a join. Check multiplicity, payloads, nulls, ordering and machine bounds.
  For `MATCH (a)-[r]->(b)-[s]->(c)` on [three distinct edges](../../../graphistry/tests/compute/gfql/test_count_and_param_semantics.py),
  two loops at 0 and one edge from 0 to 1 give six pairs. Excluding each loop
  paired with itself leaves four. Subtracting once per vertex gives five.
  [Reuse across MATCH clauses](../../../graphistry/tests/compute/gfql/test_match_clause_relationship_reuse.py)
  is a separate obligation.
- Record the Python commit and links to relevant methods, callers and tests in
  review. Mark affected production claims **needs recheck** on dependency changes.
  Revisit assumptions and rerun affected checks before renewing them. Recheck
  dependent proofs when Lean definitions, imports or the toolchain change.
- Separate blockers from extensions. Ask for a missing argument or a narrower
  claim. Invite authors to share what generalized, what broke and what to reuse.
