# cudf_polars plans and executors

Native Polars and `polars-gpu` have separate support surfaces. The bundled cudf_polars version and executor availability vary by RAPIDS release.

## Executor and fallback policy

- The current GFQL lazy path uses [`gpu_executor` and `_engine_for`](https://github.com/graphistry/pygraphistry/blob/develop/graphistry/compute/gfql/lazy/__init__.py). It defaults to `in-memory`, selects streaming only when `GFQL_POLARS_GPU_EXECUTOR=streaming`, and does not select an executor based on input size.
- The GFQL route uses `raise_on_fail=True`; unsupported GPU plans raise instead of falling back to CPU. `in-memory` execution does not provide out-of-core processing.

RAPIDS 25.02 lacks the configured `in-memory` executor and has `row_index` and group-by limitations. RAPIDS 25.12 and 26.02 expose in-memory and streaming executors. RAPIDS 26.10 has additional translation declines; its lazy-Parquet `is_in` lowering rejects an eager-Series `is_in(...implode())` shape, while literal-list and semi-join shapes are accepted.

Version-pinned references:

- [25.02 executor tests](https://github.com/rapidsai/cudf/blob/v25.02.00/python/cudf_polars/tests/test_executors.py#L13-L33)
- [25.12 executor tests](https://github.com/rapidsai/cudf/blob/v25.12.00/python/cudf_polars/tests/test_executors.py#L13-L33)
- [26.02 executor tests](https://github.com/rapidsai/cudf/blob/v26.02.00/python/cudf_polars/tests/test_executors.py#L13-L33)
- [26.10 executor tests](https://github.com/rapidsai/cudf/blob/v26.10.00/python/cudf_polars/tests/test_executors.py#L13-L30)
- [26.10 translation support and declines](https://github.com/rapidsai/cudf/blob/v26.10.00/python/cudf_polars/cudf_polars/dsl/translate.py#L221-L295)
- [26.10 `is_in` and list expression lowering](https://github.com/rapidsai/cudf/blob/v26.10.00/python/cudf_polars/cudf_polars/dsl/expressions/boolean.py#L540-L569)
- [GFQL lazy GPU route](https://github.com/graphistry/pygraphistry/blob/develop/graphistry/compute/gfql/lazy/__init__.py)
