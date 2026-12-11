# RAPIDS and bundled Polars versions

The versions below are the images audited for GFQL. The Polars version bundled with a RAPIDS image is a separate compatibility axis from Graphistry's CPU Polars dependency floor.

| RAPIDS | cuDF / cudf_polars Polars | Native cuDF cross join | cudf_polars executor surface |
|---|---:|---|---|
| 25.02 | 1.21.0 | unavailable | `None`, `pylibcudf`, `dask-experimental`; no `in-memory` |
| 25.12 | 1.34.0 | available | `in-memory`, `streaming` |
| 26.02 | 1.35.2 | available | `in-memory`, `streaming` |
| 26.10 | 1.44.2 | available | engine fixtures; verify the executor used by the test |

Graphistry's CPU Polars floor is 1.29. RAPIDS 25.02's bundled Polars 1.21 is below that floor; this does not imply the CPU floor is broken. Test `polars` and `polars-gpu` separately.

Version-pinned references:

- [25.02 cudf_polars executors](https://github.com/rapidsai/cudf/blob/v25.02.00/python/cudf_polars/tests/test_executors.py#L13-L33)
- [25.12 cudf_polars executors](https://github.com/rapidsai/cudf/blob/v25.12.00/python/cudf_polars/tests/test_executors.py#L13-L33)
- [26.02 cudf_polars executors](https://github.com/rapidsai/cudf/blob/v26.02.00/python/cudf_polars/tests/test_executors.py#L13-L33)
- [26.10 cudf_polars executors](https://github.com/rapidsai/cudf/blob/v26.10.00/python/cudf_polars/tests/test_executors.py#L13-L30)
- [25.02 DataFrame cross-join API](https://github.com/rapidsai/cudf/blob/v25.02.00/python/cudf/cudf/core/dataframe.py#L4236-L4252)
- [25.12 DataFrame cross-join API](https://github.com/rapidsai/cudf/blob/v25.12.00/python/cudf/cudf/core/dataframe.py#L4420-L4432)
- [26.02 DataFrame cross-join API](https://github.com/rapidsai/cudf/blob/v26.02.00/python/cudf/cudf/core/dataframe.py#L4448-L4460)
- [26.10 DataFrame cross-join API](https://github.com/rapidsai/cudf/blob/v26.10.00/python/cudf/cudf/core/dataframe.py#L4927-L4939)
