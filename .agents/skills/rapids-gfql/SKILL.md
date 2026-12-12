---
name: rapids-gfql
description: |
  Hazards to check when changing or reviewing GFQL code that runs on cuDF,
  cudf_polars (polars-gpu), or cuGraph: silent dtype and order changes,
  per-release differences, and executor behavior.
---

# RAPIDS hazards for GFQL

Each entry is a hazard that has bitten GFQL or is visible in RAPIDS source. Entries say what to check, not how to fix: the right fix depends on the call site and can change with the next release. "Observed" names the releases measured; check the others, do not infer them.

Supported RAPIDS images and their bundled Polars: 25.02 (1.21.0, below the CPU Polars floor of 1.29), 25.12 (1.34.0), 26.02 (1.35.2), 26.10 (1.44.2).

## Silent wrong results

- **Merge changes an integer column to float.** A left/outer/right merge with unmatched rows can return an integer payload column as `float64`; values above 2^53 then round. Observed on 26.10 only, and only when unmatched rows exist ([source](https://github.com/rapidsai/cudf/blob/v26.10.00/python/cudf/cudf/core/join/join.py#L519-L529), #2601). Check the output dtype, with a test that has an unmatched row and a value above 2^53.
- **Row order is not a contract.** Merge, group-by, and de-duplication order differs across releases and with `sort=`. Two merges over the same keys need not return rows in the same order. Check what carries the order wherever order is user-visible or two results are aligned by position.
- **`mode.pandas_compatible` is process-global.** It changes join order and dtype/null behavior for every operation in the process ([option](https://github.com/rapidsai/cudf/blob/v26.10.00/python/cudf/cudf/options.py#L281-L294)). CI rejects reading or setting it. Check for tests that pass under only one setting.
- **Null and NaN are distinct on cuDF.** pandas float columns merge them. Check comparisons, counts, and null tests on float columns, on both engines.
- **Dtype tests are environment-dependent.** pandas 3 names string columns `str`; the pandas 2 bundled with RAPIDS names them `object`. `pandas.api.types` predicates can raise on cuDF dtypes (observed: `is_integer_dtype`, 25.02). Check any dtype test by name or pandas predicate on a frame that may be cuDF.

## Differences between releases

- 25.02 has no `merge(how="cross")` and no `in-memory` cudf_polars executor ([tests](https://github.com/rapidsai/cudf/blob/v25.02.00/python/cudf_polars/tests/test_executors.py#L13-L33)). Release gates live in `graphistry/compute/gfql/cudf_compat.py`, which is also the only place CI allows a direct `pylibcudf` import.
- Polars changed the `is_in` right-hand-side contract at 1.28. On GPU with Polars 1.34 to 1.44, `is_in` over an imploded eager Series raises; Python-list and semi-join forms run. Check membership filters on each engine and bundled version.

## Looks like GPU or out-of-core, is not

- GFQL builds its GPU engine with `raise_on_fail=True`: an unsupported plan node raises instead of running on CPU and being reported as GPU. Check any change that catches that error or builds its own engine.
- The default cudf_polars executor is `in-memory`; streaming is opt-in (`GFQL_POLARS_GPU_EXECUTOR`). Check which executor ran before accepting an out-of-core claim.
- A collect on a small eager frame says nothing about the lazy-Parquet plan. Check the plan shape the public API selects.
- A catch-all around a GPU call turns real errors into a silent fallback (the cuGraph BFS route, #2628). Check for new ones.

## Cost

- Scalar access, row iteration, and `to_pandas()` on cuDF each cross from GPU to host. Check loops and per-row helpers.
- A workaround for one release, applied unconditionally, taxes every release. Check whether the condition can be seen in the result (dtype, schema) before paying for the fix.
