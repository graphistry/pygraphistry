# Lean proof: two-hop self-loop counting

This directory contains a small, standalone Lean 4 proof for
[issue #3463](https://github.com/graphistry/pygraphistry/issues/3463). It checks
the counting rule used by the GFQL two-hop fast path and does not change
production code.

## What is proved

Fix one middle node `b` in `(a)-[r]->(b)-[s]->(c)`. Let `I` and `O` be the
eligible incoming and outgoing physical edge IDs after filters have run. The
inputs are duplicate-free, arithmetic is exact, and no other condition couples
the two hops.

For one ordinary `MATCH`, the rule is `r ≠ s`. Every pair in `I × O` is allowed
except `(x, x)` for `x ∈ I ∩ O`. Therefore:

```text
permitted pairs = |I| × |O| - |I ∩ O|
```

For two separate `MATCH` clauses that permit relationship reuse, every pair in
`I × O` is allowed:

```text
permitted pairs = |I| × |O|
```

`two_hop_loop_count.lean` models the duplicate-free inputs as Lean lists and
proves the general formulas for any lawful Boolean equality. The subtraction is
safe: the proof establishes that the intersection cardinality is no larger than
the product cardinality.

## Q8 example

For `I = [7, 8, 9]` and `O = [7, 8, 10]`:

```text
I × O:
  (7, 7)  (7, 8)  (7, 10)
  (8, 7)  (8, 8)  (8, 10)
  (9, 7)  (9, 8)  (9, 10)
```

One ordinary `MATCH` excludes only `(7, 7)` and `(8, 8)`, leaving **7** pairs.
Pairs such as `(7, 8)` remain permitted because the two physical IDs differ.
Separate `MATCH` clauses that permit reuse admit all **9** pairs.

The issue's opening execution notes report five and six paths for a graph run.
Those observations are separate from enumerating the candidate example's
explicit lists. For `I = [7, 8, 9]` and `O = [7, 8, 10]`, one ordinary `MATCH`
permits **7** pairs and two `MATCH` clauses that permit reuse admit **9**. The
initial claim comment repeated five; the Lean theorems
`q8_ordinary_match_count` and `q8_reuse_match_count` check the example at 7
and 9 respectively.

## Mapping to GFQL

- `permittedPairs` corresponds to the ordinary `MATCH` case where the caller
  disallows reuse, matching the `may_repeat` decision passed to
  `_two_hop_equal_domain_dense_total` in
  `graphistry/compute/gfql_fast_paths.py`.
- `orderedPairs` corresponds to the permitted-reuse branch and its
  `|I| * |O|` count.
- `commonIds` represents `I ∩ O`: it keeps incoming IDs also present in `O`.
  The `Nodup` assumptions ensure its length is the ordinary set-intersection
  cardinality.
- The related self-loop subtraction in `_two_hop_trail_illegal_pairs` is a
  separate Q9 path and is outside this proof's scope.

## Check

Checked with Lean `4.37.1` (`arm64-apple-darwin24.6.0`, commit
`6be762c4573d467cf3159beda61a8e74cc269a36`, Release). The file imports only
Lean's bundled `Std`; it does not require Mathlib.

From the repository root:

```bash
lean proofs/lean/two_hop_loop_count.lean
```

The command exits with status 0 and prints the two illustrative evaluations:

```text
7
9
```
