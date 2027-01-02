# GFQL in a browser

Run Cypher against local data using the published GFQL and Graphistry 0.63.4
wheels. No account or Python installation is required. The npm package is
experimental and unpublished.

## Try it

From this directory run `python -m http.server 8000 --bind 127.0.0.1` or use
any local static server. Open [the smoke test](http://127.0.0.1:8000/smoke.html)
in Chrome. Expect `PASS [{"friend":"Dee"}]` after a two-hop query, an invalid
query and a successful one-hop retry. Inspect the console for failures.

Already running Python in Pyodide? Load `micropip` and use the regular
PyPI wheels for core queries. Tested with Pyodide 314.0.8.

```python
import micropip
await micropip.install("gfql==0.63.4")
import gfql
```

## Test the packed module

From a repository checkout, with Node 22 or later, Google Chrome and network
access, run this in this directory. Set `CHROME` to use another Chrome binary.

```sh
npm run test:browser
```

It packs the module, installs the tarball into an empty project and loads it
through an import map in headless Chrome. It fails if the page requests
anything outside the local server before `createGFQL()`. It then checks the
two-hop result, a malformed query and a one-hop retry. The JSON report gives
browser and package versions, transferred and decoded bytes for each
downloaded file, and timings for a cold load, a reload with the HTTP cache and
21 repeat queries. Timings never fail the test.

In CI the workflow is `.github/workflows/gfql-browser.yml`. It is not a
required check. On a pull request, add the `browser-ci` label. A maintainer
must create that label once. The "Run workflow" button appears only after the
workflow file reaches the default branch, `master`.

## Embed it

Import from a module script. Call the initializer on demand and reuse its
result. The first run downloads roughly 25 MiB from jsDelivr and PyPI.
Queries run synchronously and can block the page. Use small trusted examples.

```js
import { createGFQL } from './index.js'

const runtime = await createGFQL()
try {
  const rows = runtime.query({
    nodes: [{ id: 'Ada' }, { id: 'Ben' }, { id: 'Dee' }],
    edges: [{ src: 'Ada', dst: 'Ben' }, { src: 'Ben', dst: 'Dee' }]
  }, "MATCH (a {id: 'Ada'})-[]->(b)-[]->(c) RETURN c.id AS friend")
  console.log(rows) // [{ friend: 'Dee' }]
} finally {
  runtime.dispose()
}
```

Supply nonempty arrays with string IDs and JSON scalar properties. Use
tabular RETURN projections. Results use pandas JSON serialization, so use
strings for precision-sensitive values. Dispose releases the callable Python
proxy. It does not forcibly unload the interpreter.

## Optional algorithms

Use `queryAsync` for explicit backend calls. The first call loads only the
requested backend, then reruns the query on a fresh copy of the input.
Concurrent calls share the download. Subsequent calls reuse the backend in
that runtime. The synchronous `query` never downloads plugins.

```js
const runtime = await createGFQL({ onBackendLoad: name => console.log('Loading', name) })
try {
  const rows = await runtime.queryAsync(data,
    'CALL graphistry.igraph.pagerank() YIELD nodeId, pagerank RETURN nodeId, pagerank ORDER BY pagerank DESC')
  console.log(rows)
} finally {
  runtime.dispose()
}
```

Replace `igraph` with `graphblas` for the second backend. Only PageRank has
been tested on both. The GraphBLAS wheel set omits Numba. A failed download
or import rejects with `PluginLoadError` including `backend` and `cause`.
Retry the call on the same runtime after restoring access. Computation still
blocks the calling thread, so use a Web Worker for an interactive page.

## Self-hosting

For local hosting pass `{ indexURL: '/pyodide/', wheelURL: '/wheels/' }`.
Serve Pyodide 314.0.8 and its package files under the first directory and
the three core wheel filenames in [index.js](index.js) under the second. Use
trailing slashes. Relative wheel paths resolve against the Pyodide directory.

Keep optional wheels separate from the npm bundle. Mirror the named wheels
from the Pyodide lockfile under `indexURL` and the three `graphblasWheels`
from [index.js](index.js) under `wheelURL`. The browser test reports exact
filenames and transfer sizes by backend.

| Backend | Pyodide wheels | PyPI wheels | First use |
| --- | --- | --- | --- |
| igraph | igraph, texttable | none | ~1 MiB |
| GraphBLAS | cffi, pycparser, donfig, pyyaml | suitesparse_graphblas, python_graphblas, graphblas_algorithms | ~4.7 MiB |

Run `npm pack` here to test packaging, then install the tarball into a
consumer project with `npm install /path/to/graphistry-gfql-0.0.0-dev.tgz`.
Use `@graphistry/gfql` as the module specifier with a browser import map
pointing to the installed index.js. Publishing is disabled during development.
