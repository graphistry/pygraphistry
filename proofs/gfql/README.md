# GFQL Lean proof: seeded one-hop destination rows

This directory contains the Lean 4 model for `_seeded_typed_hop_bag_rows`
(`graphistry/compute/gfql_fast_paths.py`).

## Claim

For a seeded directed one-hop query such as

```cypher
MATCH (a {name: 'Ann'})-->(b)
RETURN b.id
```

let `E` contain one destination ID per surviving edge (for Ann with two
parallel edges to Bob, `E = [2, 2]`), and let `D` be the destination table with
one row per distinct destination ID in `E`.

If `E` and `D` have equal lengths, then returning `D` directly gives the same
multiset of rows as looking up one row in `D` for each edge in `E`, ignoring
row order.

## Assumptions the caller establishes

The length check alone is not sufficient. For example, `E = [2, 2]` and
`D = [2, 3]` have equal lengths but different key sets. The theorem therefore
needs:

1. `D.Nodup`: the destination table is deduplicated by node ID.
2. Every key in `D` occurs in `E` (and `D` contains no key outside `E`).

In `_seeded_typed_return_dst_pandas_cudf` and
`_seeded_typed_return_dst_polars`, `D` is built from the destination IDs of the
surviving edges (`edges[to_col]`), then both `edges` and `D` are restricted to
the same non-null destination keys before the result is passed to
`_seeded_typed_hop_bag_rows`. Hence `D` cannot contain the extra key `3` from
the counterexample.

Under those assumptions, each key of `D` occurs at least once in `E`; since
`|E| = |D|` and there are `|D|` distinct keys, every key occurs exactly once in
`E`, and `E` has no other keys. Thus `E` is a permutation of `D`, and looking
up each edge key in `D` reproduces the same multiset as `D`.

## Checking

The proof uses core Lean 4 only (no Mathlib). With Lean 4 installed:

```sh
lean proofs/gfql/SeededTypedHop.lean
```

The file ends with `#check` commands for the theorem and model definitions.
