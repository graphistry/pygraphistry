---
name: rapids-gfql
description: |
  Hazards to check when changing or reviewing GFQL code that runs on cuDF,
  cudf_polars (polars-gpu), Polars, or cuGraph: silent dtype and order changes,
  version matrix testing, hidden copies, and executor behavior.
---

# RAPIDS and Polars hazards for GFQL

Each entry is a hazard that has bitten GFQL or is visible in upstream source. Entries say what to check, not how to fix: the right fix depends on the call site and can change with the next release. "Observed" names the releases measured; check the others, do not infer them.

Supported RAPIDS images and their bundled Polars: 25.02 (1.21.0, below the CPU Polars floor of 1.29), 25.12 (1.34.0), 26.02 (1.35.2), 26.10 (1.44.2). They bundle pandas 2; hosted CI also runs pandas 3.

Follow the [GPU evidence gate](../review/SKILL.md#gpu-evidence-at-intake) before reviewing GPU implementations. Stop for missing author runs and offer CPU-only preparation.

## Silent wrong results

- **Merge changes an integer column to float.** A left/outer/right merge that leaves unmatched rows can return an integer payload column as `float64`; values above 2^53 then round. Observed on 26.10 only, and only when unmatched rows exist ([source](https://github.com/rapidsai/cudf/blob/v26.10.00/python/cudf/cudf/core/join/join.py#L519-L529), #2601). Check the output dtype, with a test that has an unmatched row and a value above 2^53.
- **Row order is not a contract.** Outside pandas-compatible mode a cuDF merge promises no key order unless `sort=True` ([source](https://github.com/rapidsai/cudf/blob/v26.10.00/python/cudf/cudf/core/join/join.py#L157-L172)), and a group-by with `sort=False` promises none either. Two merges over the same keys need not return rows in the same order. Check what carries the order wherever order is user-visible or two results are aligned by position. Restoring order costs a sort: sometimes a visible share of the query, sometimes not. Measure at the call site.
- **`mode.pandas_compatible` is process-global.** It changes join order and dtype/null behavior for every operation in the process. CI rejects reading or setting it in product code. Check for tests that pass under only one setting.
- **Null and NaN are distinct on cuDF and Polars.** pandas float columns merge them. Polars `n_unique` counts null; pandas `nunique` does not. Check comparisons, counts, and null tests on both engines.
- **Dtype tests are environment-dependent.** pandas 3 names string columns `str`; pandas 2 names them `object`. `pandas.api.types` predicates can raise on cuDF dtypes (observed: `is_integer_dtype`, 25.02). Check any dtype test by name or pandas predicate on a frame that may be cuDF.

## Test across the supported version matrix

Run the same regression cases across the supported versions of each affected engine, including the Polars floor for CPU paths and each supported RAPIDS image for GPU paths. Check values, dtypes, nulls, and any promised ordering. Testing only the oldest and newest releases can miss a regression confined to an intermediate version, such as the Polars 1.32.x undercount below.

The record is the version gates, each with its measured range: `graphistry/compute/gfql/cudf_compat.py` (also the only file where CI allows `pylibcudf`), `polars_compat.py`, and `lazy/engine/polars/membership.py`. A new gate belongs there. A clean upstream "breaking changes" list is not evidence: the 26.10 merge promotion is not on cuDF's.

- **cuDF 25.02:** no `merge(how="cross")`; `df.loc[mask, col]` returns a one-column DataFrame when the mask selects one row; an untyped nested-literal broadcast aborts; no `in-memory` cudf_polars executor. Datetime search APIs differ before 26.0. 25.04 to 25.08 are unmeasured.
- **cuDF 26.10:** the merge promotion above; nullable-integer `Series.isin` needs a null-free right side; cudf_polars rejects null-aware grouped aggregations.
- **Polars `is_in`:** the right-hand-side contract flipped at 1.28 (bare Series before, imploded after). On GPU with Polars 1.34 to 1.44, `is_in` over an imploded eager Series raises; Python-list and semi-join forms run.
- **Polars 1.29 to 1.35:** Enum equality against an absent category (below 1.32), grouped `n_unique` undercount (1.32.x only), no `days_in_month` (below 1.33), `approx_n_unique` on Categorical raises (below 1.35.2). CI runs the floor, 1.29.
- **Polars Parquet and collect:** a typed-list predicate prunes row groups only from 1.41 to below 2.2; on 2.0 the default collect engine is slower at some GFQL sites, which pin `in-memory` (#2472). Check pruning and engine choice per version, not once.

## Hidden copies

- **`assign` on pandas 2 deep-copies the frame on every call** ([source](https://github.com/pandas-dev/pandas/blob/v2.3.3/pandas/core/frame.py#L5258)); pandas 3 defers the copy, and cuDF takes a shallow copy and sets columns ([source](https://github.com/rapidsai/cudf/blob/v26.10.00/python/cudf/cudf/core/dataframe.py#L1996-L1999)). Check chained or looped `assign` calls on wide frames: one call with several columns pays once.
- **cuDF `copy()` is deep by default**, and frame `astype` copies by default even when the dtype already matches. Check for copies of a whole frame made to change a few columns.
- **A shallow cuDF copy does not mean the same thing on every release.** On 25.02 a write to shared data shows in both frames; on 26.10 it triggers a physical copy ([25.02](https://github.com/rapidsai/cudf/blob/v25.02.00/python/cudf/cudf/core/indexed_frame.py#L554-L557), [26.10](https://github.com/rapidsai/cudf/blob/v26.10.00/python/cudf/cudf/core/indexed_frame.py#L756-L760)). Check any in-place write after a shallow copy or column selection.
- Scalar access, row iteration, and `to_pandas()` on cuDF each cross from GPU to host. Check loops and per-row helpers.
- A workaround for one release, applied unconditionally, taxes every release. Check whether the condition can be seen in the result (dtype, schema) before paying for the fix.

## Looks like GPU or out-of-core, is not

- GFQL builds its GPU engine with `raise_on_fail=True`: an unsupported plan node raises instead of running on CPU and being reported as GPU. Check any change that catches that error or builds its own engine.
- The default cudf_polars executor is `in-memory`; streaming is opt-in (`GFQL_POLARS_GPU_EXECUTOR`). Check which executor ran before accepting an out-of-core claim.
- A collect on a small eager frame says nothing about the lazy-Parquet plan. Check the plan shape the public API selects.
- A catch-all around a GPU call turns real errors into a silent fallback (the cuGraph BFS route, #2628). Check for new ones.
