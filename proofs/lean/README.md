# Lean proofs

This directory is the collection index for standalone Lean 4 proofs about
GFQL and its execution paths. Each proof keeps its Lean source, README and
executable examples in a proof-specific folder below this index.

Sources under `code/` mirror the relevant Python path below
`graphistry/compute/`, with the Python filename turned into a directory.
Shared definitions can live under `shared/`.

## Proofs

| Proof | Modeled source | Result |
|---|---|---|
| [Two-hop self-loop counting](code/gfql_fast_paths/TwoHopLoopCount/README.md) | `graphistry/compute/gfql_fast_paths.py` | One ordinary `MATCH` permits `|I| * |O| - |I ∩ O|` pairs; separate `MATCH` clauses permitting reuse permit `|I| * |O|`. Includes Q8 and regression examples. |

Each proof README gives its assumptions, executable check command, mapping to
production code and any limits.
