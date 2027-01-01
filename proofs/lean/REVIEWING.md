# Reviewing a GFQL proof

Small results and counterexamples are welcome. Pick a production operation,
say which part you model and explain what a caller must guarantee.

## Before requesting review

Personally review and run each submitted proof. In the pull request's
`## Validation` section, give the Lean version, exact commands, files checked
and results, including warnings. A default build can miss unimported files.
For a standalone file, try `lean --version` and `lean proofs/lean/Example.lean`
with your actual filename. Use the project's pinned toolchain when present.

Target `develop`, credit assistance and include one [release note](../../changelog.d/README.md).
For proofs and accompanying documentation alone, explain why runtime checks
do not apply. Changes to code, tests or build tooling still need their own checks.

## What reviewers look for

- Can we independently check every proof and explain the axioms it uses?
- Can real inputs meet the assumptions? Does the conclusion follow without
  assuming the answer? Show which GFQL behavior the theorem captures.
- Where does the implementation establish the assumptions? Identify gaps.
  A theorem about natural numbers can leave machine overflow open.

## Optional self-review

Which plausible mistake would this catch? What could it miss? Where would
you like a second look? A few lines or a link are enough.

For example, the [parallel-loop regression](../../graphistry/tests/compute/gfql/test_count_and_param_semantics.py)
has two distinct loops at node 0 and an edge from 0 to 1. At node 0 we have
two incoming choices and three outgoing choices. In one MATCH, each loop
paired with itself is forbidden. Six pairs become four. Subtracting once
per vertex would give five. A proof of this correction still leaves open
whether the [caller](../../graphistry/compute/gfql_fast_paths.py) allows
[reuse across MATCH clauses](../../graphistry/tests/compute/gfql/test_match_clause_relationship_reuse.py).

Different representations and libraries are welcome. We suggest small files
in `proofs/lean/`. Sharing lemmas or extending a result can come later.
