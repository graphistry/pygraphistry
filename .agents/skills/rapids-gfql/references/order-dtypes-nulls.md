# cuDF row order, dtypes, and nulls

## Row order

Do not rely on incidental order from `merge`, `groupby`, `unique`, or `concat`. If GFQL exposes an order, carry explicit source positions or sort keys through the operation and restore the order deliberately. Add a regression test for that contract. Avoid a blanket ban on merges: key-based, order-insensitive joins are valid when their semantics are clear.

cuDF's pandas-compatible mode adds key-order behavior to selected joins, but the default join contract is not a cross-version pandas ordering guarantee. Cross joins are absent in 25.02 and supported from 25.12; the supported API documents left-key order. Keep any release gate or low-level join maps in `graphistry/compute/gfql/cudf_compat.py`.

## Nullable integer dtypes

In RAPIDS 26.10, cuDF promotes unmatched NumPy integer columns to `float64` in some merge paths. A floating-point value cannot represent every integer above 2^53. Preserve the original integer dtype explicitly when unmatched rows are introduced, and test large identifiers as well as null rows. Do not assume this promotion exists in earlier releases or that earlier behavior proves 26.10 safe.

## Global mode, null, and NaN

`mode.pandas_compatible` is process-global. It can change join ordering and dtype/null behavior for unrelated operations. Product code must neither toggle nor rely on it; keep any compatibility test isolated and restore state.

Document and test null-versus-NaN semantics for each affected engine and release. cuDF construction defaults are affected by pandas-compatible mode; cudf_polars also has explicit null/NaN equality rules in some operators.

Version-pinned references:

- [25.02 merge ordering](https://github.com/rapidsai/cudf/blob/v25.02.00/python/cudf/cudf/core/join/join.py#L131-L146)
- [26.10 merge ordering](https://github.com/rapidsai/cudf/blob/v26.10.00/python/cudf/cudf/core/join/join.py#L157-L172)
- [26.10 unmatched integer promotion](https://github.com/rapidsai/cudf/blob/v26.10.00/python/cudf/cudf/core/join/join.py#L519-L529) and [related merge path](https://github.com/rapidsai/cudf/blob/v26.10.00/python/cudf/cudf/core/join/join.py#L641-L650)
- [26.10 cuDF option registry and accessors](https://github.com/rapidsai/cudf/blob/v26.10.00/python/cudf/cudf/options.py#L17-L27) and [get/set option APIs](https://github.com/rapidsai/cudf/blob/v26.10.00/python/cudf/cudf/options.py#L78-L111)
- [26.10 pandas-compatible option definition](https://github.com/rapidsai/cudf/blob/v26.10.00/python/cudf/cudf/options.py#L281-L294)
- [26.10 null/NaN equality in cudf_polars](https://github.com/rapidsai/cudf/blob/v26.10.00/python/cudf_polars/cudf_polars/dsl/expressions/boolean.py#L148-L157)
- [26.10 null-construction default](https://github.com/rapidsai/cudf/blob/v26.10.00/python/cudf/cudf/core/dataframe.py#L1099-L1108)
