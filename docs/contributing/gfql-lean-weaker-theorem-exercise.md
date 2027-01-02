# Reviewer exercise: the weaker theorem (a unique-key premise)

Part of [#3460](https://github.com/graphistry/pygraphistry/issues/3460). A small exercise for reviewers of GFQL proof-style changes: spot the case where a proof is *correct* but answers an **easier question** than the one the change claims.

Nothing here needs a code change, CI, or a new general theorem. Read it, then apply the checklist in your next review.

Guidance for two adjacent failure modes lives in [#3476](https://github.com/graphistry/pygraphistry/issues/3476) and [#3477](https://github.com/graphistry/pygraphistry/issues/3477); this page covers only the weaker-theorem shape, so do not re-derive their material here.

## The challenge

> A change says "these two plans return the same rows". The proof in the PR body is sound — for inputs where a key is unique. Nothing in the change *says* the key is unique, and nothing in the code *checks* it.

Two shapes, both real in this tree:

1. **a missing unique-key premise** — the claim is true only when the key column has no repeats; and
2. **full rows replaced by key sets** — a row *bag* is reduced to a set of ids, which silently drops row multiplicity.

The data model here does **not** make a unique key an invariant: `#2034` pins that duplicate node ids are legal and multiply rows (`graphistry/tests/compute/gfql/test_issue_2034_id_contracts.py`). Every "the key is unique" premise therefore has to be checked at run time, never assumed.

## Grounding: method, caller and regression test

| What | Where |
|---|---|
| Premise check | `graphistry/compute/gfql_fast_paths.py::unique_reentry_seeds` |
| Caller seam (computes the premise once, passes `None` when it fails) | `graphistry/compute/gfql_unified.py`, the `unique_seeds = unique_reentry_seeds(...)` call before the `single_hop_grouped_aggregate` and `two_hop_count` routes |
| Planner flag the check reads | `ReentryPlan.seed_only_distinct` (`graphistry/compute/gfql/cypher/reentry_plan.py`), set in `graphistry/compute/gfql/cypher/reentry/compiletime.py::_compile_bounded_reentry_query` |
| Regression test to read | `graphistry/tests/compute/gfql/test_reentry_unique_seeds.py` |
| Second witness for the same shape (decline reason in the trace) | `graphistry/tests/compute/gfql/test_issue_2034_id_contracts.py::test_seeded_typed_hop_trace_reports_duplicate_decline_and_unique_serve` |

`unique_reentry_seeds` is short enough to read in full; the load-bearing lines are the null drop, the empty decline and the uniqueness comparison:

```python
    ids = start_nodes[[node_col]]
    # a null seed matches nothing, and pandas membership would match it to a null node id
    ids = ids.drop_nulls() if is_polars_df(ids) else ids.dropna()
    if len(ids) == 0:
        return None  # nothing to save, and the general path shapes the empty answer
    distinct = ids.unique() if is_polars_df(ids) else ids.drop_duplicates()
    if len(distinct) != len(ids):
        return None
    return plan.reentry_alias_name, ids
```

Note what the returned value is: a single-column frame, `ids` — the carried rows reduced to their key column. It may be treated as a domain only because the uniqueness check above proved nothing was lost in that reduction: with a repeat, the reduction would drop a binding, and the function returns `None` instead.

## Before / after: the claim a PR might make

**Before (over-strong, and false).**

> "A `WITH <node>` prefix restricts the count route's first node exactly, so `single_hop_grouped_aggregate` and `two_hop_count` can take the carried node frame as part of their domain."

The proof behind it is the honest one: *a domain restriction by a set of ids is exact*. What it quietly assumes is that the carried frame **is** a set. `WITH m` carries a bag: `m` repeats once per matching prefix row, and each occurrence is its own binding. Restricting a domain to the *distinct* ids of a bag answers "the same rows counted once per id", not "counted once per binding".

**After (honest, and narrower).**

> "When the prefix is `WITH DISTINCT <node>` **and** the carried ids are unique after dropping nulls, the carried ids are that first node's exact domain, so the count routes may use them as a domain. When any id repeats, the routes decline and the general path keeps the bag's multiplicity."

The narrower claim is not a weakened version of the same sentence — it is a *different* sentence: the premise moved from "the prefix carries a node" to "the prefix carries a node, once per id". Only the second one is provable, and only the second one is what the code implements.

## Tiny input, and what is lost

Nodes (`id`, `city`): `0 → "a"`, `1 → "b"`, `2 → "y"`; a `kind` column is `P` on all three.
Edges (`s`, `d`, `rel`): `0 → 1` **twice**, `1 → 2` once.

```cypher
MATCH (p)-[{rel: 'F'}]->(m) WHERE p.id IN [0]
WITH DISTINCT m
MATCH (m)-[{rel: 'F'}]->(t)
RETURN t.city AS city, count(*) AS n
```

| Prefix | Seed rows | Correct answer |
|---|---|---|
| `WITH DISTINCT m` | `[1]` — unique, premise holds | `[('y', 1)]` |
| `WITH m` | `[1, 1]` — a repeat, premise fails | `[('y', 2)]` |

Both engines (pandas, polars) agree, then and now. What is lost if the route treated the carried *key set* `{1}` as the domain: the second row of the bag, i.e. the answer halves — `('y', 1)` instead of `('y', 2)`. Restricting to a set of ids cannot say "twice".

The same loss with a bigger fixture, from the regression test's own graph: `WITH DISTINCT m` returns `[('b', 1), ('x', 2), ('y', 2), (None, 1)]` and `count(*) AS n` over two hops returns `7`; the bag form `WITH m` returns `[('b', 2), ('x', 4), ('y', 4), (None, 2)]` and `14`. Failing to spot the premise undercounts by exactly the multiplicity, in both shapes.

## Second witness: key set replacing full rows

The same shape, in the seeded typed-hop seam. Duplicate node ids are not a corner of the graph model, they are a row-multiplicity contract:

- nodes: `id=[7, 7, 8]`, `age=[1, 2, 3]`; edges: `7 → 8` twice
- `MATCH (p {id: 7})-[:KNOWS]->(d) RETURN d.age AS age` returns **four** rows `(3,)` — two seed rows × two edges
- if the seed rows are replaced by the key set `{7}`, the answer drops to **two** rows (what the same query returns on a graph with a single `id=7` row)

Production declines exactly there, and says so in the trace:

```python
    if _seed_rows_have_duplicate_id(seed_rows, node, is_polars=is_polars):
        # The property bag expansion keys on endpoint IDs, so duplicate seed IDs
        # would lose seed-row multiplicity. The full positional pipeline serves it.
```

with `reason="duplicate_seed_id"` on the `destination_return` seam, pinned by the contract test named above.

## The harmless proof-only edit, for contrast

Not every touch of this premise changes the theorem. These two edits to `unique_reentry_seeds` are **behaviour-preserving** — same returned value, same decline set, no claim changed:

```python
# before
distinct = ids.unique() if is_polars_df(ids) else ids.drop_duplicates()
if len(distinct) != len(ids):
    return None
# after (nulls are already dropped, so n_unique/nunique is the same test)
count = ids[node_col].n_unique() if is_polars_df(ids) else ids[node_col].nunique()
if count != len(ids):
    return None
```

```python
# before
if plan is None or start_nodes is None or node_col is None or not plan.seed_only_distinct:
    return None
# after: two ifs, same None-set
if plan is None or start_nodes is None:
    return None
if node_col is None or not plan.seed_only_distinct:
    return None
```

Reviewing these should cost a minute: read the condition, check the None-set is identical, move on. Contrast with a `drop_duplicates()`/`unique()` **added** to the returned value, or the uniqueness `if` **deleted**: that is the weaker-theorem edit, because it changes which inputs the route answers. Say which of the two you are looking at in your review comment; "harmless" and "weaker claim" look almost identical in a diff.

## How a reviewer checks it

1. **Who guarantees the premise?** Follow the value back to its producer before reading the proof. Here `gfql_unified.py` calls `unique_reentry_seeds(...)` once and forwards `unique_seeds` to both routes — so the guarantee lives in the callee's `return None`, not in the caller, and a route must be correct for `unique_seeds is None` too. If the guarantee is a comment, or lives in a *different* function than the one consuming it, the claim is unproven until you find the check.
2. **Is the premise ever satisfiable — and can it fail on real inputs?** Both answers are pinned, and they are different tests. The flag says the *clause* is `DISTINCT`, not that the frame handed to the check is unique — `test_unique_reentry_seeds_declines_empty_duplicate_and_missing` builds a `seed_only_distinct=True` plan with `{"id": [1, 1]}` and asserts `unique_reentry_seeds(...) is None`, so the uniqueness `if` is live, not decorative. Real queries reach the satisfiable side (`WITH DISTINCT m` and a prefix that yields one row per `m`). Also read whether the flag is taken **before** any query rewrite: `_compile_bounded_reentry_query` computes `seed_only_distinct` before rewriting, with the comment "a rewrite can drop an unused name from the WITH". A premise that is never satisfiable is dead code; a premise that is always satisfiable is the one to delete, not to prove.
3. **Which production test pins it?** `graphistry/tests/compute/gfql/test_reentry_unique_seeds.py`: `test_distinct_seeds_give_the_counted_answer` (served side, values), `test_distinct_seeds_are_served_by_the_count_route` (the route really serves), `test_unique_reentry_seeds_declines_empty_duplicate_and_missing` (the check itself, called directly), and the one to read first, `test_repeated_seeds_keep_their_multiplicity` — it asserts both the bag values *and* that the route does **not** serve. A claim about uniqueness with no test that fails when the check is removed is not pinned: delete the `if` locally and see whether anything goes red. In this file exactly one test does — the unit test above, while `test_repeated_seeds_keep_their_multiplicity` stays green because a `WITH m` prefix is already rejected by the `seed_only_distinct` flag. That is worth knowing before you trust a route-level test to pin a callee's premise.

## Wrong claim vs honest narrower result

| | Wrong claim | Honest narrower result |
|---|---|---|
| Statement | "`WITH <node>` makes the carried frame the first node's domain." | "`WITH DISTINCT <node>` with unique ids makes the carried frame the first node's domain; otherwise the routes decline." |
| Proof | Sound, for unique keys | Sound, and states the premise |
| Falsifier | Seed `m` repeats → the count doubles | None: the repeating case is answered by the general path |
| Where it is checked | Nowhere | `unique_reentry_seeds` → `return None` |
| Test that fails if the check is deleted | `test_unique_reentry_seeds_declines_empty_duplicate_and_missing` (the check itself; `test_repeated_seeds_keep_their_multiplicity` pins the bag path at route level) | n/a |

A wrong claim is not a typo to fix in the review comment; it is either a missing check (add the decline) or a claim to narrow in the PR body. Say which one you want.

## Optional self-review prompt for the author

Paste this into the PR description or run it against yourself before requesting review:

> 1. What is the strongest sentence my change is trying to be true? Write it out.
> 2. Which column must be unique (or which frame must be a set, not a bag) for that sentence to hold? Name it.
> 3. Where is that checked at run time — file and symbol — and what does the code do when the check fails?
> 4. Can a real query in this repo produce the failing case? Show the smallest one (the reentry example above is `3` nodes and `3` edges; the regression fixture is `8` nodes and `12` edges).
> 5. If I delete my check, which test goes red? Name it.
> 6. Is the claim in my diff actually narrower than the one in my description? If not, either the check or the wording is missing.

## Expected output

Run the two regression tests named in this page:

```bash
python -m pytest graphistry/tests/compute/gfql/test_reentry_unique_seeds.py -q
python -m pytest graphistry/tests/compute/gfql/test_issue_2034_id_contracts.py -q
```

Expected: all pass, with the fixture-driven rows above. A reviewer who sees the served-side test pass while the repeats test is skipped, xfail'd or absent should read that as an unpinned premise — the route may then be treating a bag as a set, and the undercount is silent.

## Extension (optional, no extra theorem needed)

Once the shape is familiar, compare two sentences that look identical in two lanes of `graphistry/compute/gfql_fast_paths.py`:

- `_connected_join_two_star_fused_polars` drops a semi-join because its replacement lookup join is **premise-discharged**: the plan itself applies `.unique(subset=[fused_lookup_key])` before the join.
- `_single_hop_grouped_aggregate_fused_polars` drops an endpoint semi-join with **no** uniqueness check at all, and is still correct — because both joins it compares hit the same frame on the same key, so duplicate ids multiply the rows identically with or without the semi-join in front of it.

Which of the two needed the unique-key premise, and which did not, is exactly the question this exercise trains.
