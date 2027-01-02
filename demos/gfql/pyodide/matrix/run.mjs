// Runs probe.py under each dependency profile in Pyodide and headless Chrome.
// Usage: node matrix/run.mjs [profiles.json]    Needs Node 22+, Google Chrome (or $CHROME) and network.
// GRAPHISTRY_WHEEL and GFQL_WHEEL replace the published wheel with a local one.
import { existsSync, mkdtempSync, readFileSync } from 'node:fs'
import { createServer } from 'node:http'
import { tmpdir } from 'node:os'
import { basename, dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { startChrome } from './harness.mjs'

const here = dirname(fileURLToPath(import.meta.url))
const profiles = JSON.parse(readFileSync(resolve(process.argv[2] ?? join(here, 'profiles.json')), 'utf8'))
const indexURL = 'https://cdn.jsdelivr.net/pyodide/v314.0.8/full/'
const pypi = 'https://files.pythonhosted.org/packages/'

// The runtime pins its wheels in index.js; the matrix follows those pins.
const runtimeSource = readFileSync(join(here, '..', 'index.js'), 'utf8')
const pinned = name => {
  const path = runtimeSource.match(new RegExp(`'([0-9a-f/]+/${name}-[^']+\\.whl)'`))?.[1]
  if (!path) throw Error(`index.js pins no ${name} wheel`)
  return pypi + path
}
const local = { graphistry: process.env.GRAPHISTRY_WHEEL, gfql: process.env.GFQL_WHEEL }
const wheelURL = {
  lark: pinned('lark'),
  palettable: pypi + 'cf/f7/3367feadd4ab56783b0971c9b7edfbdd68e0c70ce877949a5dd2117ed4a0/palettable-3.3.3-py2.py3-none-any.whl'
}
for (const name of ['graphistry', 'gfql']) {
  if (local[name] && !existsSync(local[name])) throw Error(`no such wheel: ${local[name]}`)
  wheelURL[name] = local[name] ? `/wheels/${basename(local[name])}` : pinned(name)
}

const page = `<!doctype html>
<meta charset="utf-8">
<title>GFQL dependency profile</title>
<script type="module">
  import { loadPyodide } from '${indexURL}pyodide.mjs'
  window.run = async ({ kind, packages, modules }) => {
    const py = await loadPyodide({ indexURL: '${indexURL}', packageBaseUrl: '${indexURL}', packages })
    py.runPython(await (await fetch('/probe.py')).text())
    const installed = py.globals.get('installed')
    const probe = py.globals.get('probe')
    // Read availability before the probe imports anything.
    const proxy = installed(py.toPy(modules))
    const available = proxy.toJs({ dict_converter: Object.fromEntries })
    proxy.destroy()
    return { available, ...JSON.parse(probe(kind)) }
  }
</script>
`

const server = createServer((req, res) => {
  const path = new URL(req.url, 'http://localhost').pathname
  const wheel = Object.values(local).find(file => file && path === `/wheels/${basename(file)}`)
  const [type, body] = path === '/' ? ['text/html', page]
    : path === '/probe.py' ? ['text/plain', readFileSync(join(here, 'probe.py'))]
      : wheel ? ['application/zip', readFileSync(wheel)] : []
  if (!type) return res.writeHead(404).end()
  res.writeHead(200, { 'content-type': type }).end(body)
})

const moduleName = name => name.replaceAll('-', '_')

// Reasons this run does not meet the profile's expectation. Infrastructure problems always count.
function problems(profile, result, assets) {
  const wanted = [...profile.pyodide, ...profile.wheels].map(moduleName)
  const found = []
  for (const name of wanted) if (!result.available[name]) found.push(`${name} was not installed`)
  for (const name of profile.absent) {
    if (result.available[name]) found.push(`${name} is installed but the profile excludes it`)
    if (assets.some(asset => asset.file.startsWith(`${name}-`))) found.push(`${name} was downloaded`)
  }
  if (profile.expect !== 'pass') return found
  if (!result.ok) found.push(`failed at ${result.stage}: ${result.error.message}`)
  else if (!result.control.ok) found.push(`control failed: ${result.control.feature}`)
  else if (result.kind !== 'compile' && JSON.stringify(result.rows) !== '[{"friend":"Dee"}]') {
    found.push(`wrong rows: ${JSON.stringify(result.rows)}`)
  }
  return found
}

const matchesBaseline = (profile, result) => !result.ok && Object.entries(profile.baseline)
  .every(([key, value]) => key === 'stage' ? result.stage === value : result.error[key]?.startsWith(value))

let chrome
try {
  await new Promise(done => server.listen(0, '127.0.0.1', done))
  const origin = `http://127.0.0.1:${server.address().port}`
  chrome = await startChrome(mkdtempSync(join(tmpdir(), 'gfql-matrix-')))
  const report = { environment: { node: process.version, browser: chrome.product, local }, profiles: {} }
  let failed = false

  for (const [name, profile] of Object.entries(profiles)) {
    const config = {
      kind: profile.kind,
      packages: [...profile.pyodide, ...profile.wheels.map(wheel => wheelURL[wheel])],
      modules: [...new Set([...profile.pyodide, ...profile.wheels, ...profile.absent].map(moduleName))]
    }
    const { value: result, requests } = await chrome.visit(`${origin}/`, 'typeof window.run === "function"',
      `window.run(${JSON.stringify(config)})`)
    const assets = requests
      .filter(({ url }) => !url.startsWith(origin) || url.includes('/wheels/'))
      .map(({ url, transferred, decoded }) => ({ file: new URL(url).pathname.split('/').pop(), transferred, decoded }))
      .sort((a, b) => b.decoded - a.decoded || a.file.localeCompare(b.file))
    const found = problems(profile, result, assets)
    failed ||= found.length > 0
    const note = profile.expect === 'pass' ? '' : result.ok ? 'now passes: update profiles.json'
      : matchesBaseline(profile, result) ? 'matches baseline' : 'differs from baseline'
    const total = key => assets.reduce((sum, asset) => sum + asset[key], 0)
    report.profiles[name] = {
      expect: profile.expect, ...result, problems: found, note,
      transferredBytes: total('transferred'), decodedBytes: total('decoded'), assets
    }
    const outcome = result.ok ? 'passes' : `fails at ${result.stage}: ${result.error.missing ?? result.error.type}` +
      ` (${result.error.at ?? 'no GFQL line'})`
    const status = found.length ? 'FAIL' : result.ok ? 'PASS' : 'UNSUPPORTED'
    console.error(`${status} ${name}: ${outcome}, ${total('transferred')} B` +
      `${note ? `, ${note}` : ''}${found.length ? ` -- ${found.join('; ')}` : ''}`)
  }
  console.log(JSON.stringify(report, null, 2))
  process.exitCode = failed ? 1 : 0
} finally {
  await chrome?.close()
  server.closeAllConnections()
  server.close()
}
