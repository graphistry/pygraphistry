const wheels = [
  '6a/ca/896aa63d30fb142e54eb7feebe4cddc00e622060223d282a15b7739edd14/gfql-0.63.4-py3-none-any.whl',
  '6a/03/a6fcbed8f20b798a35de77dbcc2a3044b9d3ea5d1da33cb013159eed3284/graphistry-0.63.4-py3-none-any.whl',
  '82/3d/14ce75ef66813643812f3093ab17e46d3a206942ce7376d31ec2d36229e7/lark-1.3.1-py3-none-any.whl',
  'cf/f7/3367feadd4ab56783b0971c9b7edfbdd68e0c70ce877949a5dd2117ed4a0/palettable-3.3.3-py2.py3-none-any.whl'
]

const graphblasWheels = [
  'f5/96/fc25ca061332c8eb37e94e1b90eb6dea7e4965883b1a74b5b13395a006a3/suitesparse_graphblas-10.5.3.0-cp314-cp314-pyemscripten_2026_0_wasm32.whl',
  '25/f8/82982d4b289bb1fa1f0d9b4d7b1aa3f09dab687ef31e4e3dc4f7c9324a5a/python_graphblas-2026.11.0-py3-none-any.whl',
  'fc/d7/c98979217e0bc3fb066601eba26c75ec865b9560a4700a99c1cb87fe4dc4/graphblas_algorithms-2023.10.0-py3-none-any.whl'
]

export class PluginLoadError extends Error {
  constructor(backend, cause) {
    super(`Could not load ${backend}. Check the network or wheel paths and retry.`, { cause })
    this.name = 'PluginLoadError'
    this.backend = backend
  }
}

export async function createGFQL({
  indexURL = 'https://cdn.jsdelivr.net/pyodide/v314.0.8/full/',
  wheelURL,
  onBackendLoad
} = {}) {
  const root = new URL(indexURL, globalThis.location.href)
  const { loadPyodide } = await import(new URL('pyodide.mjs', root).href)
  const url = path => wheelURL
    ? new URL(path.split('/').pop(), new URL(wheelURL, root)).href
    : 'https://files.pythonhosted.org/packages/' + path
  const py = await loadPyodide({
    indexURL: root.href,
    packageBaseUrl: root.href,
    packages: ['pandas', 'pyarrow', 'requests', 'packaging', 'typing-extensions', 'setuptools', ...wheels.map(url)]
  })

  const loads = new Map()
  function load(backend) {
    if (!loads.has(backend)) {
      onBackendLoad?.(backend)
      const igraph = backend === 'igraph'
      const packages = igraph ? ['igraph'] : ['cffi', 'donfig', ...graphblasWheels.map(url)]
      loads.set(backend, py.loadPackage(packages).then(() => {
        // Pyodide can log a failed download without rejecting loadPackage.
        py.runPython(igraph ? 'import igraph' : 'import graphblas, graphblas_algorithms, suitesparse_graphblas')
      }).catch(cause => {
        loads.delete(backend)
        throw new PluginLoadError(backend, cause)
      }))
    }
    return loads.get(backend)
  }

  // Pass user input as arguments so the Python source stays constant.
  const run = py.runPython(`
import json
import pandas as pd
import gfql

from graphistry.compute.exceptions import GFQLValidationError

def query(data, cypher, pending=""):
    rows = json.loads(data)
    g = gfql.Graph(nodes=pd.DataFrame(rows["nodes"]), edges=pd.DataFrame(rows["edges"]),
                   node="id", source="src", destination="dst")
    try:
        return g.gfql(cypher).nodes.to_json(orient="records")
    except GFQLValidationError as exc:
        if isinstance(exc.__cause__, ImportError) and exc.context.get("field") == "call":
            for backend in pending.split():
                if exc.context["value"].startswith(f"graphistry.{backend}."):
                    return backend
        raise

query
`)
  return {
    query(data, cypher) {
      return JSON.parse(run(JSON.stringify(data), cypher))
    },
    async queryAsync(data, cypher) {
      const snapshot = JSON.stringify(data)
      const pending = new Set(['igraph', 'graphblas'])
      for (;;) {
        const result = run(snapshot, cypher, [...pending].join(' '))
        if (!pending.delete(result)) return JSON.parse(result)
        await load(result)
      }
    },
    dispose() {
      run.destroy()
    }
  }
}
