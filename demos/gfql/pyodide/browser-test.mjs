// Packs a package directory, installs the tarball into an empty project and drives headless Chrome.
// Usage: node browser-test.mjs [packageDir]    Needs Node 22+, Google Chrome (or $CHROME) and network.
import assert from 'node:assert/strict'
import { execFileSync, spawn } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { createServer } from 'node:http'
import { arch, platform, tmpdir } from 'node:os'
import { dirname, extname, join, normalize, resolve } from 'node:path'
import { setTimeout as sleep } from 'node:timers/promises'
import { fileURLToPath } from 'node:url'

const packageDir = resolve(process.argv[2] ?? dirname(fileURLToPath(import.meta.url)))
const scratch = mkdtempSync(join(tmpdir(), 'gfql-browser-'))
const project = join(scratch, 'project')
const profile = join(scratch, 'profile')

const page = `<!doctype html>
<meta charset="utf-8">
<title>GFQL packed module test</title>
<script type="importmap">{"imports":{"@graphistry/gfql":"/node_modules/@graphistry/gfql/index.js"}}</script>
<script type="module">
  import { capabilities, createGFQL, createGFQLWorker, PluginLoadError } from '@graphistry/gfql'
  import { check, data, twoHop } from '/node_modules/@graphistry/gfql/smoke.mjs'
  const timed = fn => { const start = performance.now(); const rows = fn(); return [rows, performance.now() - start] }
  // A missing optional runtime must never trigger a fallback download.
  window.preflight = async () => {
    for (const factory of [createGFQL, createGFQLWorker]) {
      try {
        await factory({ runtime: 'lite' })
        return 'unexpected fallback'
      } catch (err) {
        if (!(err instanceof RangeError)) throw err
      }
    }
    return capabilities.runtime
  }
  window.workerTest = async () => {
    const client = createGFQLWorker()
    const run = () => client.queryAsync(data, twoHop)
    const first = run().catch(err => err.name)
    client.cancel()
    if (await first !== 'AbortError') throw Error('Cancelled query succeeded')
    const active = run()
    try { await run(); throw Error('Accepted concurrent request') } catch (error) {
      if (error.name !== 'InvalidStateError') throw error
    }
    const result = await active
    let failed = false
    try { await client.queryAsync(data, 'MATCH (') } catch { failed = true }
    if (!failed) throw Error('Invalid worker query succeeded')
    const again = await run()
    client.dispose()
    try { await run() } catch (err) { return [result, again, err.name] }
    throw Error('Disposed worker restarted')
  }
  window.run = async repeats => {
    const start = performance.now()
    const runtime = await createGFQL()
    const setupMs = performance.now() - start
    try {
      const query = () => runtime.query(data, twoHop)
      const [rows, firstQueryMs] = timed(query)
      check(runtime)
      const repeatMs = Array.from({ length: repeats }, () => timed(query)[1]).sort((a, b) => a - b)
      if (!repeats) {
        window.rank = backend => runtime.queryAsync(data, 'CALL graphistry.' + backend +
          '.pagerank() YIELD nodeId, pagerank RETURN nodeId, pagerank ORDER BY pagerank DESC')
        window.failedLoad = async backend => {
          try { await window.rank(backend) } catch (err) {
            if (!(err instanceof PluginLoadError) || !err.cause) throw err
            check(runtime)
            return err.backend
          }
        }
        window.finish = () => runtime.dispose()
        await runtime.queryAsync(data, "RETURN 'CALL graphistry.igraph.pagerank()' AS text")
      }
      return { rows, setupMs, firstQueryMs, repeatMs }
    } finally {
      if (repeats) runtime.dispose()
    }
  }
</script>
`

function install() {
  mkdirSync(project)
  const npm = (args, cwd) => execFileSync('npm', args, { cwd, encoding: 'utf8', timeout: 120000 })
  const [tarball] = JSON.parse(npm(['pack', '--json', '--pack-destination', scratch], packageDir))
  writeFileSync(join(project, 'package.json'), '{"private":true,"type":"module"}\n')
  npm(['install', '--offline', '--ignore-scripts', '--no-audit', '--no-fund', join(scratch, tarball.filename)], project)
  writeFileSync(join(project, 'index.html'), page)
  return { name: tarball.name, version: tarball.version, bytes: tarball.size, files: tarball.files.map(file => file.path).sort() }
}

async function serve() {
  const types = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript' }
  const server = createServer((req, res) => {
    const path = join(project, normalize(new URL(req.url, 'http://localhost').pathname))
    if (!existsSync(path) || !extname(path)) return res.writeHead(404).end()
    res.writeHead(200, { 'content-type': types[extname(path)] ?? 'application/octet-stream' })
    res.end(readFileSync(path))
  })
  await new Promise(done => server.listen(0, '127.0.0.1', done))
  return server
}

function launch() {
  return spawn(process.env.CHROME ?? 'google-chrome', [
    '--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profile}`, '--no-first-run',
    '--no-default-browser-check', '--disable-background-networking', '--disable-component-update',
    '--disable-extensions', '--disable-sync', 'about:blank'
  ], { stdio: 'ignore' })
}

const running = chrome => Boolean(chrome?.pid) && chrome.exitCode === null && chrome.signalCode === null

async function devtoolsURL(chrome) {
  let failure
  chrome.on('error', error => { failure = error })
  const portFile = join(profile, 'DevToolsActivePort')
  for (let i = 0; i < 300; i++) {
    if (failure) throw failure
    if (chrome.pid && !running(chrome)) throw Error(`Chrome exited: ${chrome.exitCode ?? chrome.signalCode}`)
    const [port, path] = existsSync(portFile) ? readFileSync(portFile, 'utf8').split('\n') : []
    if (path) return `ws://127.0.0.1:${port}${path}`
    await sleep(100)
  }
  throw Error('Chrome did not open a DevTools port')
}

// Minimal DevTools protocol client for one page. Records every HTTP request of that page.
async function connect(url) {
  const socket = new WebSocket(url)
  await new Promise((done, fail) => {
    const timer = setTimeout(() => fail(Error('DevTools socket timed out')), 10000).unref()
    socket.onopen = () => { clearTimeout(timer); done() }
    socket.onerror = () => fail(Error('DevTools socket failed'))
  })
  const pending = new Map()
  const requests = new Map()
  const errors = []
  let next = 0
  socket.onclose = () => { for (const { fail } of pending.values()) fail(Error('DevTools socket closed')) }
  socket.onmessage = ({ data }) => {
    const { id, method, params, result, error } = JSON.parse(data)
    if (id) {
      const { done, fail } = pending.get(id)
      pending.delete(id)
      return error ? fail(Error(error.message)) : done(result)
    }
    const request = requests.get(params.requestId)
    if (method === 'Network.requestWillBeSent' && params.request.url.startsWith('http')) {
      requests.set(params.requestId, { url: params.request.url, transferred: 0, decoded: 0 })
    } else if (method === 'Network.dataReceived' && request) {
      request.decoded += params.dataLength
    } else if (method === 'Network.loadingFinished' && request) {
      request.transferred = params.encodedDataLength
    } else if (method === 'Runtime.exceptionThrown') {
      errors.push(params.exceptionDetails.exception?.description ?? params.exceptionDetails.text)
    }
  }
  const send = (method, params = {}, sessionId) => new Promise((done, fail) => {
    const timer = setTimeout(() => fail(Error(`${method} timed out`)), 240000).unref()
    pending.set(++next, {
      done: value => { clearTimeout(timer); done(value) },
      fail: error => { clearTimeout(timer); fail(error) }
    })
    socket.send(JSON.stringify({ id: next, method, params, sessionId }))
  })
  const { product } = await send('Browser.getVersion')
  const { targetId } = await send('Target.createTarget', { url: 'about:blank' })
  const { sessionId } = await send('Target.attachToTarget', { targetId, flatten: true })
  const call = (method, params) => send(method, params, sessionId)
  for (const domain of ['Network', 'Page', 'Runtime']) await call(`${domain}.enable`)
  const evaluate = async expression => {
    const { result, exceptionDetails } = await call('Runtime.evaluate',
      { expression, awaitPromise: true, returnByValue: true })
    if (exceptionDetails) throw Error(exceptionDetails.exception?.description ?? exceptionDetails.text)
    return result.value
  }
  const take = () => { const seen = [...requests.values()]; requests.clear(); return seen }
  return { product, call, evaluate, errors, take, quit: () => send('Browser.close') }
}

function traffic(requests, origin) {
  const external = requests.filter(request => !request.url.startsWith(origin))
  const total = key => external.reduce((sum, request) => sum + request[key], 0)
  const assets = external
    .map(({ url, transferred, decoded }) => ({ file: new URL(url).pathname.split('/').pop(), transferred, decoded }))
    .sort((a, b) => b.decoded - a.decoded || a.file.localeCompare(b.file))
  const pyodide = external.map(request => request.url.match(/\/pyodide\/v([\d.]+)\//)?.[1]).find(Boolean)
  const wheels = assets.map(asset => asset.file.match(/^([^-]+)-([^-]+)-.*\.whl$/)).filter(Boolean)
  return {
    externalRequests: external.length,
    transferredBytes: total('transferred'),
    decodedBytes: total('decoded'),
    versions: { pyodide, ...Object.fromEntries(wheels.map(([, name, version]) => [name, version]).sort()) },
    assets
  }
}

async function load(browser, origin, navigate, repeats) {
  await browser.evaluate('window.stale = true')
  await navigate()
  for (let i = 0; !await browser.evaluate('!window.stale && typeof window.run === "function"'); i++) {
    assert(i < 100, `test page did not load: ${browser.errors.join('; ') || 'no page error reported'}`)
    await sleep(100)
  }
  await sleep(2000)
  assert.equal(await browser.evaluate('window.preflight()'), 'pyodide')
  const before = browser.take()
  assert(before.some(request => request.url.endsWith('/gfql/index.js')), 'installed module was not loaded')
  assert.deepEqual(before.filter(request => !request.url.startsWith(origin)).map(request => request.url), [],
    'network requests before createGFQL()')
  const { rows, setupMs, firstQueryMs, repeatMs } = await browser.evaluate(`window.run(${repeats})`)
  assert.deepEqual(rows, [{ friend: 'Dee' }])
  await sleep(1000)
  return { setupMs: Math.round(setupMs), firstQueryMs: Math.round(firstQueryMs), repeatMs, ...traffic(browser.take(), origin) }
}

let server, chrome, browser
try {
  const tarball = install()
  server = await serve()
  const origin = `http://127.0.0.1:${server.address().port}`
  chrome = launch()
  browser = await connect(await devtoolsURL(chrome))
  const repeats = 21

  const { repeatMs, versions, ...cold } = await load(browser, origin,
    () => browser.call('Page.navigate', { url: `${origin}/index.html` }), repeats)
  assert(!versions.igraph && !versions.python_graphblas)
  for (const name of ['setuptools', 'pyparsing', 'palettable']) assert(!versions[name], name)
  assert(cold.externalRequests > 0, 'no runtime download was observed, so the deferral check proves nothing')
  const { repeatMs: _, versions: reloadVersions, assets, ...reload } = await load(browser, origin, () => browser.call('Page.reload'), 0)

  assert(!reloadVersions.igraph && !reloadVersions.python_graphblas)
  const backends = {}
  for (const name of ['igraph', 'graphblas']) {
    const call = `window.rank('${name}')`
    await browser.call('Network.setBlockedURLs', { urls: ['*.whl'] })
    assert.equal(await browser.evaluate(`window.failedLoad('${name}')`), name)
    await browser.call('Network.setBlockedURLs', { urls: [] })
    browser.take()
    const [rows, concurrent] = await browser.evaluate(`Promise.all([${call}, ${call}])`)
    assert.deepEqual(concurrent, rows)
    assert.equal(rows.length, 4)
    assert.equal(rows[0].nodeId, 'Dee')
    assert(Math.abs(rows[0].pagerank - 0.3648175) < 1e-6)
    const loaded = traffic(browser.take(), origin)
    assert(loaded.versions[name === 'igraph' ? 'igraph' : 'python_graphblas'])
    assert(!loaded.versions[name === 'igraph' ? 'python_graphblas' : 'igraph'])
    assert.deepEqual(await browser.evaluate(call), rows)
    assert.equal(traffic(browser.take(), origin).externalRequests, 0)
    backends[name] = loaded
  }
  await browser.evaluate('window.finish()')
  const expected = [{ friend: 'Dee' }]
  assert.deepEqual(await browser.evaluate('window.workerTest()'), [expected, expected, 'InvalidStateError'])

  console.log(JSON.stringify({
    backends,
    result: 'PASS',
    environment: { node: process.version, browser: browser.product, os: `${platform()} ${arch()}`, ...versions },
    fixture: { nodes: 4, edges: 3, rows: [{ friend: 'Dee' }] },
    tarball,
    cold,
    reload,
    repeat: {
      queries: repeats,
      medianMs: Number(repeatMs[(repeats - 1) / 2].toFixed(1)),
      maxMs: Number(repeatMs.at(-1).toFixed(1))
    }
  }, null, 2))
} finally {
  if (running(chrome)) {
    const exited = new Promise(done => chrome.once('exit', done))
    const deadline = setTimeout(() => chrome.kill('SIGKILL'), 10000)
    // Browser.close lets Chrome stop its helpers before the profile is removed.
    if (browser) browser.quit().catch(() => chrome.kill())
    else chrome.kill()
    await exited
    clearTimeout(deadline)
  }
  server?.closeAllConnections()
  server?.close()
  rmSync(scratch, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 })
}
