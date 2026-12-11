---
name: rapids-gfql
description: |
  Engineering and reviewing GFQL work that uses cuDF, pylibcudf, cudf_polars,
  polars-gpu, cuGraph, or pylibcugraph. Use for GPU engine adapters, joins,
  ordering, null/dtype behavior, lazy plans, executor selection, and RAPIDS
  version compatibility.
---

# RAPIDS and GFQL

Use this skill when changing or reviewing GFQL GPU behavior. Read the reference for the affected surface before editing:

- [RAPIDS and bundled Polars versions](references/version-matrix.md)
- [Row order, dtypes, nulls, and cuDF global mode](references/order-dtypes-nulls.md)
- [cudf_polars plans and executors](references/polars-gpu-execution.md)
- [cuGraph and BFS errors](references/cugraph.md)

Keep each engine/version claim tied to a supported release and a regression test. Treat native Polars and `polars-gpu` as separate support axes. For GPU changes, test the plan shape and executor that the public GFQL API actually selects; a successful collect on a small eager frame does not establish lazy-Parquet or out-of-core support.

## Guardrails

- Use `graphistry/compute/gfql/cudf_compat.py` as the only product-code seam for direct `pylibcudf` access. Do not read or mutate cuDF's process-global `mode.pandas_compatible` option.
- Restore exposed row order explicitly with positions or sort keys; test the ordering contract.
- Preserve nullable integer dtypes across joins that introduce unmatched rows.
- State and test null-versus-NaN behavior.
- Keep `polars-gpu` executor selection explicit, preserve `raise_on_fail=True`, and do not describe in-memory execution as out-of-core.
- Catch only a verified cuGraph condition. Let runtime, API, and device errors propagate.
