# cudf_polars plans and executors

Treat native Polars and `polars-gpu` as separate engines. Operator support, translation-time declines, runtime behavior, and executor availability vary by RAPIDS release.

## Executor and fallback policy

- Inspect and test the executor the GFQL API actually selects.
- The current GFQL GPU path defaults to `in-memory`; larger-than-device execution requires explicit streaming selection (`GFQL_POLARS_GPU_EXECUTOR=streaming`). There is no size-aware automatic switch.
- Keep `raise_on_fail=True`. Unsupported GPU plans should raise; do not add a silent CPU fallback.
- In-memory execution is not out-of-core. Test each required plan shape with each supported executor and report unsupported combinations clearly.
- Use small representative lazy scans to preflight translation and collection. A successful eager-frame test does not establish lazy-Parquet compatibility.

The current GFQL GPU path builds its executor through [`gpu_executor`](https://github.com/graphistry/pygraphistry/blob/develop/graphistry/compute/gfql/lazy/__init__.py) and selects the engine through [`_engine_for`](https://github.com/graphistry/pygraphistry/blob/develop/graphistry/compute/gfql/lazy/__init__.py).

RAPIDS 25.02 lacks the configured `in-memory` executor and has known `row_index` and group-by limitations. RAPIDS 25.12 and 26.02 expose in-memory and streaming executors. RAPIDS 26.10 has additional operator-specific translation declines. For 26.10 lazy Parquet, avoid assuming that an eager-Series `is_in(...implode())` literal shape is accepted; record the plan shape and test the supported expression form under the actual executor.

Version-pinned references:

- [25.02 executor tests](https://github.com/rapidsai/cudf/blob/v25.02.00/python/cudf_polars/tests/test_executors.py#L13-L33)
- [25.12 executor tests](https://github.com/rapidsai/cudf/blob/v25.12.00/python/cudf_polars/tests/test_executors.py#L13-L33)
- [26.02 executor tests](https://github.com/rapidsai/cudf/blob/v26.02.00/python/cudf_polars/tests/test_executors.py#L13-L33)
- [26.10 executor tests](https://github.com/rapidsai/cudf/blob/v26.10.00/python/cudf_polars/tests/test_executors.py#L13-L30)
- [26.10 translation support and declines](https://github.com/rapidsai/cudf/blob/v26.10.00/python/cudf_polars/cudf_polars/dsl/translate.py#L221-L295)
- [26.10 `is_in` and list expression lowering](https://github.com/rapidsai/cudf/blob/v26.10.00/python/cudf_polars/cudf_polars/dsl/expressions/boolean.py#L540-L569)
- [GFQL lazy GPU route](https://github.com/graphistry/pygraphistry/blob/develop/graphistry/compute/gfql/lazy/__init__.py)
