# Lean proof: two-hop self-loop counting

This proof-specific directory contains a standalone Lean 4 model and executable
GFQL examples for
[issue #3463](https://github.com/graphistry/pygraphistry/issues/3463). They
check the counting rule used by the two-hop fast path and do not change
production code.

Files:

- `Proof.lean`: definitions, general theorems and pinned examples under
  namespace `GFQL.TwoHopLoopCount`.
- `gfql_example.py`: executable pandas/GFQL examples for Q8 and both
  regressions linked below.

## What is proved

Fix one middle node `b` in `(a)-[r]->(b)-[s]->(c)`. Let `I` and `O` be the
eligible incoming and outgoing physical relationship IDs after filters have
run. The inputs are duplicate-free, arithmetic is exact, and no other condition
couples the two hops.

For one ordinary `MATCH`, the rule is `r != s`. Every pair in `I x O` is
allowed except `(x, x)` for `x in I ∩ O`. Therefore:

```text
permitted pairs = |I| * |O| - |I ∩ O|
```

For two separate `MATCH` clauses that permit relationship reuse, every pair in
`I x O` is allowed:

```text
permitted pairs = |I| * |O|
```

`Proof.lean` models the duplicate-free inputs as Lean lists and proves the
general theorems `ordinary_match_count` and `reuse_match_count` for any lawful
Boolean equality. The subtraction is safe: the proof establishes
`|I ∩ O| <= |I| * |O|`.

## Negative control

`perVertexFlagCount` models the plausible mistake of subtracting one whenever a
middle node has any loop in common, rather than subtracting every shared
physical relationship ID. For Q8 it returns **8**, while the proved rule
returns **7** and permitting reuse returns **9**. The two loops are parallel
relationships with distinct IDs, so both diagonal pairs `(7, 7)` and `(8, 8)`
must be excluded.

For the parallel-loop regression, with `I = [0, 1]` and `O = [0, 1, 2]`, the
same negative control returns **5**, the proved rule returns **4**, and
permitting reuse returns **6**. The theorems
`q8_per_vertex_flag_negative_control` and
`parallel_loop_per_vertex_flag_negative_control` pin these comparisons.

## Q8 candidate lists and graph-run counts

The candidate lists are `I = [7, 8, 9]` and `O = [7, 8, 10]`:

```text
I x O:
  (7, 7)  (7, 8)  (7, 10)
  (8, 7)  (8, 8)  (8, 10)
  (9, 7)  (9, 8)  (9, 10)
```

One ordinary `MATCH` excludes only `(7, 7)` and `(8, 8)`, leaving **7** pairs.
Pairs such as `(7, 8)` remain permitted because the two physical IDs differ.
Separate `MATCH` clauses that permit reuse admit all **9** pairs.

The issue's opening execution notes report **5** and **6** paths for a
different graph run. Those observations do not enumerate the candidate lists
above. `q8_ordinary_match_count`, `q8_reuse_match_count` and
`q8_per_vertex_flag_negative_control` pin the candidate values at **7**, **9**
and **8** respectively. The executable examples keep the two inputs distinct.

## Mapping to GFQL and regressions

The filtered Q8 example checks the query result. On pandas, the filter
can cause the dense shortcut to decline. To test the shortcut on the same
four eligible edges, omit the noise rows and both property filters. Check
that `_two_hop_equal_domain_dense_total` runs and returns 7 and 9.

- `permittedPairs` maps to one ordinary `MATCH` where relationship reuse is
  disallowed. In `graphistry/compute/gfql_fast_paths.py`,
  `may_repeat = first_edge.relationship_scope != second_edge.relationship_scope`
  makes the two hops in one `MATCH` share a scope and therefore disallow reuse.
  `_two_hop_equal_domain_dense_total` subtracts each self-loop row; the theorem
  fixes one middle node, and the kernel sums the same contribution across
  middle nodes.
- `orderedPairs` maps to separate `MATCH` clauses. Their different relationship
  scopes make `may_repeat` true, so `_two_hop_equal_domain_dense_total` returns
  `|I| * |O|` without subtracting the shared physical IDs.
- `commonIds` is `I ∩ O`: it keeps incoming IDs also present in `O`. The `Nodup`
  assumptions make its length the ordinary set-intersection cardinality.
- The related self-loop subtraction in `_two_hop_trail_illegal_pairs` is a
  separate Q9 path and is outside this proof's scope.

The parallel-loop regression
[`test_dense_integer_two_hop_count_subtracts_every_self_loop`](https://github.com/graphistry/pygraphistry/blob/18dd41018423b7fb57551161b5200ad9eb6ffcbd/graphistry/tests/compute/gfql/test_count_and_param_semantics.py#L614-L633)
uses nodes `[0, 1]` and physical edge rows `e0 = 0->0`, `e1 = 0->0`,
`e2 = 0->1`. At middle node `0`, `I = [0, 1]` and `O = [0, 1, 2]`. The proved
ordinary `MATCH` count is `2 * 3 - 2 = 4`; a per-vertex flag gives `5`, and
permitting reuse gives `6`. The production regression pins `4`.

The separate-`MATCH` regression
[`test_the_degree_table_count_keeps_a_loop_reused_across_match_clauses`](https://github.com/graphistry/pygraphistry/blob/18dd41018423b7fb57551161b5200ad9eb6ffcbd/graphistry/tests/compute/gfql/test_match_clause_relationship_reuse.py#L99-L121)
uses nodes `[0, 1, 2]` and edges `0->1`, `1->2`, `2->2`. Middle node `1` has
one incoming and one outgoing edge, contributing `1` under either reuse policy.
Middle node `2` has `I = [1, 2]` and `O = [2]`: one ordinary `MATCH` permits
`2 * 1 - 1 = 1`, while separate `MATCH` clauses reuse physical edge `2` and
permit `2`. The totals are therefore `2` for one `MATCH` and `3` for two
`MATCH` clauses, matching the regression's values.

## Reusable proof structure

The list representation was enough to keep all examples executable with Lean's
`decide` and `#eval`; no finite-set or Mathlib machinery was needed.
Neighboring two-hop proofs can reuse `filter_length_partition`,
`filter_beq_length`, `commonIds_length_le_product` and
`add_sub_sub_add`: together they turn duplicate-free per-row subtraction into
an exact natural-number identity without relying on truncated subtraction.

## Checks

The contributor checked revision `cbfbc081` with Lean `4.20.0` (`arm64-apple-darwin23.6.0`, commit
`77cfc4d1a4f6ef6651792b781eaa6676b4f3f060`, Release). The file imports only
Lean's bundled `Init`; it does not require Mathlib.

From the repository root:

```bash
time lean -DwarningAsError=true proofs/lean/code/gfql_fast_paths/TwoHopLoopCount/Proof.lean
PYTHONPATH=. python3 proofs/lean/code/gfql_fast_paths/TwoHopLoopCount/gfql_example.py
```

The Lean command checks the general theorems and pinned examples. On Lean
4.37.1 the revised proof exits with
status 0 and prints:

```text
7
9
8
4
6
5
1
2
```

With `#print axioms` enabled during validation, the two main theorems reported:

```text
'GFQL.TwoHopLoopCount.ordinary_match_count' depends on axioms: [propext, Classical.choice, Quot.sound]
'GFQL.TwoHopLoopCount.reuse_match_count' depends on axioms: [propext, Quot.sound]
```

The Python script runs the corresponding pandas/GFQL queries and prints:

```text
Q8 eligible incoming IDs: [7, 8, 9]
Q8 eligible outgoing IDs: [7, 8, 10]
Q8 ordinary MATCH: 7
Q8 per-vertex flag negative control: 8
Q8 separate MATCH reuse: 9
parallel-loop ordinary MATCH: 4
parallel-loop per-vertex flag negative control: 5
parallel-loop separate MATCH reuse: 6
separate-MATCH ordinary count: 2
separate-MATCH reuse count: 3
```
