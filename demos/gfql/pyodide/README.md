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

## Interactive apps

Use the worker on a page served over HTTP(S). Serve `index.js` and
`worker.js` side by side on the same origin. When bundling, preserve the
module worker URL. No Python downloads occur until the first query.

```js
import { capabilities, createGFQLWorker } from '@graphistry/gfql'

const client = createGFQLWorker({ runtime: capabilities.runtime })
stopButton.onclick = () => client.cancel()
try {
  console.log(await client.queryAsync(data, 'MATCH (n) RETURN n.id AS id'))
} catch (error) {
  if (error.name !== 'AbortError') throw error
}
```

Reuse the client across runs. Each worker accepts one query at a time.
Concurrent submissions reject with `InvalidStateError`. Calling `cancel()`
terminates the worker, rejects pending work with `AbortError` and lets the
next call start fresh. Call `dispose()` when leaving the page. Future calls
then reject with `InvalidStateError`.

`capabilities.runtime` is currently `pyodide`. Both factories reject other
runtime names with `RangeError` before starting a download. Optional plugin
names are in `capabilities.backends`. These describe supported loaders, not
installed packages. Both clients accept the same URL and progress options.
This package executes local queries. Keep remote authentication and dataset
access in the separate Graphistry client.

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

## Release rehearsal

From the package directory, use `npm pack --dry-run --json` to review the
file list and `npm pack --ignore-scripts` to test a local tarball. Check
the license, README, package metadata, declarations, two JS modules and
smoke page with its script. Run the packed browser test and install the
same tarball in a fresh TypeScript project. Verify the runtime, cancellation
and plugin failures before requesting a release.

Keep `private: true` during development. No PR job publishes this package.
For a future approved release, choose a new prerelease version, verify
ownership of the scoped name, and document the matching Python wheel pins.
Use a protected release environment and a trusted publisher restricted to
the release workflow. Verify provenance and install the exact registry
version in a fresh application before promoting a distribution tag.
If a release fails, pause promotion, point the affected tag back to a known
good version if available, and issue a corrected version after validation.
