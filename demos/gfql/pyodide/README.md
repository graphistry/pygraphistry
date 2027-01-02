# GFQL in a browser

Run Cypher against local data using the published GFQL and Graphistry 0.63.4
wheels. No account or Python installation is required. The npm package is
experimental and unpublished.

## Try it

From this directory run `python -m http.server 8000 --bind 127.0.0.1` or use
any local static server. Open [the smoke test](http://127.0.0.1:8000/smoke.html)
in Chrome. Expect `PASS [{"friend":"Dee"}]` after a two-hop query, an invalid
query and a successful one-hop retry. Inspect the console for failures.

## Embed it

Import from a module script. Call the initializer on demand and reuse its
result. The first run downloads roughly 26 MiB from jsDelivr and PyPI.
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

For local hosting pass `{ indexURL: '/pyodide/', wheelURL: '/wheels/' }`.
Serve Pyodide 314.0.8 and its package files under the first directory and
the four wheel filenames in [index.js](index.js) under the second. Use
trailing slashes. Relative wheel paths resolve against the Pyodide directory.

Run `npm pack` here to test packaging, then install the tarball into a
consumer project with `npm install /path/to/graphistry-gfql-0.0.0-dev.tgz`.
Use `@graphistry/gfql` as the module specifier with a browser import map
pointing to the installed index.js. Publishing is disabled during development.
