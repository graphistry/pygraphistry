# GFQL tests

This folder hosts GFQL reference and parity tests (oracle enumerator,
executor inputs, and same-path plan coverage).

For a known engine-specific row-order variation, register and apply the
`nondeterministic_order(issue=..., reason=...)` marker only to affected cases.
Keep row multisets, schemas, and dtypes as hard assertions; use a non-strict
xfail only for the exact-order assertion and link the tracking issue. The marker
documents the case; the test must apply `pytest.mark.xfail(..., strict=False,
raises=AssertionError)` at the exact-order assertion after the hard checks.

Cypher TCK conformance tests live in the external repo:
https://github.com/graphistry/tck-gfql

To run the TCK harness locally against a pygraphistry checkout:
```bash
git clone https://github.com/graphistry/tck-gfql.git
cd tck-gfql
PYGRAPHISTRY_PATH=/path/to/pygraphistry PYGRAPHISTRY_INSTALL=1 ./bin/ci.sh
```
