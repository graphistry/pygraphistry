const wheels = [
  '6a/ca/896aa63d30fb142e54eb7feebe4cddc00e622060223d282a15b7739edd14/gfql-0.63.4-py3-none-any.whl',
  '6a/03/a6fcbed8f20b798a35de77dbcc2a3044b9d3ea5d1da33cb013159eed3284/graphistry-0.63.4-py3-none-any.whl',
  '82/3d/14ce75ef66813643812f3093ab17e46d3a206942ce7376d31ec2d36229e7/lark-1.3.1-py3-none-any.whl',
  'cf/f7/3367feadd4ab56783b0971c9b7edfbdd68e0c70ce877949a5dd2117ed4a0/palettable-3.3.3-py2.py3-none-any.whl'
]

export async function createGFQL({
  indexURL = 'https://cdn.jsdelivr.net/pyodide/v314.0.8/full/',
  wheelURL
} = {}) {
  const root = new URL(indexURL, globalThis.location.href)
  const { loadPyodide } = await import(new URL('pyodide.mjs', root).href)
  const urls = wheels.map(path => wheelURL
    ? new URL(path.split('/').pop(), new URL(wheelURL, root)).href
    : 'https://files.pythonhosted.org/packages/' + path)
  const py = await loadPyodide({
    indexURL: root.href,
    packageBaseUrl: root.href,
    packages: ['pandas', 'pyarrow', 'requests', 'packaging', 'typing-extensions', 'setuptools', ...urls]
  })

  // Pass user input as arguments so the Python source stays constant.
  const run = py.runPython(`
import json
import pandas as pd
import gfql

def query(data, cypher):
    rows = json.loads(data)
    g = gfql.Graph(nodes=pd.DataFrame(rows["nodes"]), edges=pd.DataFrame(rows["edges"]),
                   node="id", source="src", destination="dst")
    return g.gfql(cypher).nodes.to_json(orient="records")

query
`)
  return {
    query(data, cypher) {
      return JSON.parse(run(JSON.stringify(data), cypher))
    },
    dispose() {
      run.destroy()
    }
  }
}
