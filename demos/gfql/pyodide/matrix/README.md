# Dependency profiles for GFQL in the browser

This check shows which dependency sets can run a GFQL query. Each profile
starts in an empty Chrome context and loads its own packages in Pyodide.
The `full-desktop` profile uses the desktop dependency list in the browser.
Run the separate Python probe below to check a native installation.

From `demos/gfql/pyodide`, with Node 22 or later, Google Chrome and network
access:

```sh
node matrix/run.mjs
```

## Current results

Measured on 2027-01-02 with GFQL and Graphistry 0.63.4, Pyodide 314.0.8 and
Chrome 159. "First failure" is the deepest GFQL line that imports the missing
package.

| Profile | Result | First failure | Downloaded |
|---|---|---|---|
| `full-desktop` | passes | none | 27.3 MB |
| `pandas-without-pyarrow` | fails at import | `pyarrow`, `graphistry/Engine.py` | 17.4 MB |
| `polars-without-pandas-pyarrow` | fails at import | `pandas`, `graphistry/util.py` | 31.0 MB |
| `compile-only` | fails at import | `requests`, `graphistry/utils/requests.py` | 8.2 MB |

A failing profile downloads its whole list before it fails. Its size is not yet
the size of a working install. `full-desktop` installs every core dependency, so
it differs from the set the [runtime](../index.js) loads.

## What the run checks

- `full-desktop` must return `Dee` for the two-hop query. A call that needs
  `igraph` must report that `igraph` is missing.
- Each profile must load every package it lists. It must not download or
  import a package it excludes.
- A profile marked `unsupported` does not fail the run. The run says if it no
  longer matches its recorded first failure.

The JSON on standard output lists the imported modules, the missing modules
that were tried and every downloaded file. When an unsupported profile starts
to pass, set its `expect` to `pass` in [profiles.json](profiles.json).

## Measure a source change

The run uses the published wheels. To use your own code, build a wheel from the
repository root and pass its path:

```sh
python -m pip wheel . --no-deps -w /tmp/wheels
GRAPHISTRY_WHEEL=/tmp/wheels/graphistry-<version>-py3-none-any.whl node demos/gfql/pyodide/matrix/run.mjs
```

`GFQL_WHEEL` does the same for the `gfql` wrapper.

## Run one profile without a browser

In a virtual environment that holds only the packages of a profile:

```sh
PYTHONPATH=. python demos/gfql/pyodide/matrix/probe.py pandas
```

The other arguments are `polars` and `compile`.
