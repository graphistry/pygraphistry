# cuDF row order, dtypes, and nulls

## Row order

Before an operation whose output order matters, record the source positions or order key. Compare the output order with that recorded key and restore it when the operation changed it.

cuDF's default merge ordering is not a cross-version pandas guarantee. Cross joins are absent in 25.02 and supported from 25.12; the API documents left-key order. Keep release-specific behavior in `graphistry/compute/gfql/cudf_compat.py`.

## Nullable integer dtypes

Before a merge, record the input dtypes of payload columns. Compare the output dtypes with that schema and restore the observed input dtype when unmatched rows changed it. In RAPIDS 26.10, some merge paths promote unmatched NumPy integer columns to `float64`; integers above 2^53 can then lose precision. This promotion is documented for 26.10 and should not be inferred for other releases.

## Global mode, null, and NaN

`mode.pandas_compatible` is process-global. It can change join ordering and dtype/null behavior for unrelated operations. Product code must neither toggle nor rely on it; keep any compatibility test isolated and restore state.

In 26.10 cudf_polars boolean expressions distinguish null and NaN in equality handling. cuDF's null-construction default and the process-global pandas-compatible option are documented below.

Version-pinned references:

- [25.02 merge ordering](https://github.com/rapidsai/cudf/blob/v25.02.00/python/cudf/cudf/core/join/join.py#L131-L146)
- [26.10 merge ordering](https://github.com/rapidsai/cudf/blob/v26.10.00/python/cudf/cudf/core/join/join.py#L157-L172)
- [26.10 unmatched integer promotion](https://github.com/rapidsai/cudf/blob/v26.10.00/python/cudf/cudf/core/join/join.py#L519-L529) and [related merge path](https://github.com/rapidsai/cudf/blob/v26.10.00/python/cudf/cudf/core/join/join.py#L641-L650)
- [26.10 cuDF option registry and accessors](https://github.com/rapidsai/cudf/blob/v26.10.00/python/cudf/cudf/options.py#L17-L27) and [get/set option APIs](https://github.com/rapidsai/cudf/blob/v26.10.00/python/cudf/cudf/options.py#L78-L111)
- [26.10 pandas-compatible option definition](https://github.com/rapidsai/cudf/blob/v26.10.00/python/cudf/cudf/options.py#L281-L294)
- [26.10 null/NaN equality in cudf_polars](https://github.com/rapidsai/cudf/blob/v26.10.00/python/cudf_polars/cudf_polars/dsl/expressions/boolean.py#L148-L157)
- [26.10 null-construction default](https://github.com/rapidsai/cudf/blob/v26.10.00/python/cudf/cudf/core/dataframe.py#L1099-L1108)
