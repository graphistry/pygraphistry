// Headless Chrome over the DevTools protocol: one fresh browser context per page, every request recorded.
import { spawn } from 'node:child_process'
import { existsSync, readFileSync, rmSync } from 'node:fs'
import { join } from 'node:path'
import { setTimeout as sleep } from 'node:timers/promises'

const CALL_TIMEOUT_MS = 240000
const running = chrome => Boolean(chrome.pid) && chrome.exitCode === null && chrome.signalCode === null

export async function startChrome(profileDir) {
  const chrome = spawn(process.env.CHROME ?? 'google-chrome', [
    '--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profileDir}`, '--no-first-run',
    '--no-default-browser-check', '--disable-background-networking', '--disable-component-update',
    '--disable-extensions', '--disable-sync', 'about:blank'
  ], { stdio: 'ignore' })
  let failure, socket
  chrome.on('error', error => { failure = error })
  const pending = new Map()
  const sessions = new Map()
  let next = 0

  const send = (method, params = {}, sessionId) => new Promise((done, fail) => {
    const timer = setTimeout(() => fail(Error(`${method} timed out`)), CALL_TIMEOUT_MS).unref()
    pending.set(++next, {
      done: value => { clearTimeout(timer); done(value) },
      fail: error => { clearTimeout(timer); fail(error) }
    })
    socket.send(JSON.stringify({ id: next, method, params, sessionId }))
  })

  const onMessage = ({ data }) => {
    const { id, method, params, result, error, sessionId } = JSON.parse(data)
    if (id) {
      const { done, fail } = pending.get(id)
      pending.delete(id)
      return error ? fail(Error(error.message)) : done(result)
    }
    const requests = sessions.get(sessionId)
    if (!requests) return
    const request = requests.get(params.requestId)
    if (method === 'Network.requestWillBeSent' && params.request.url.startsWith('http')) {
      requests.set(params.requestId, { url: params.request.url, transferred: 0, decoded: 0 })
    } else if (method === 'Network.dataReceived' && request) {
      request.decoded += params.dataLength
    } else if (method === 'Network.loadingFinished' && request) {
      request.transferred = params.encodedDataLength
    }
  }

  async function close() {
    if (running(chrome)) {
      const exited = new Promise(done => chrome.once('exit', done))
      const deadline = setTimeout(() => chrome.kill('SIGKILL'), 10000)
      // Browser.close lets Chrome stop its helpers before the profile is removed.
      if (socket) send('Browser.close').catch(() => chrome.kill())
      else chrome.kill()
      await exited
      clearTimeout(deadline)
    }
    rmSync(profileDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 })
  }

  // Loads url in a context with an empty cache, evaluates expression there and discards the context.
  async function visit(url, ready, expression) {
    const { browserContextId } = await send('Target.createBrowserContext')
    try {
      const { targetId } = await send('Target.createTarget', { url: 'about:blank', browserContextId })
      const { sessionId } = await send('Target.attachToTarget', { targetId, flatten: true })
      const requests = new Map()
      sessions.set(sessionId, requests)
      const call = (method, params) => send(method, params, sessionId)
      const evaluate = async code => {
        const { result, exceptionDetails } = await call('Runtime.evaluate',
          { expression: code, awaitPromise: true, returnByValue: true })
        if (exceptionDetails) throw Error(exceptionDetails.exception?.description ?? exceptionDetails.text)
        return result.value
      }
      await call('Network.enable')
      await call('Network.setCacheDisabled', { cacheDisabled: true })
      await call('Page.navigate', { url })
      for (let i = 0; !await evaluate(ready); i++) {
        if (i === 300) throw Error(`page never became ready: ${url}`)
        await sleep(100)
      }
      const value = await evaluate(expression)
      await sleep(500)
      return { value, requests: [...requests.values()] }
    } finally {
      await send('Target.disposeBrowserContext', { browserContextId })
    }
  }

  try {
    const portFile = join(profileDir, 'DevToolsActivePort')
    let address
    for (let i = 0; !address; i++) {
      if (failure) throw failure
      if (chrome.pid && !running(chrome)) throw Error(`Chrome exited: ${chrome.exitCode ?? chrome.signalCode}`)
      if (i === 300) throw Error('Chrome did not open a DevTools port')
      await sleep(100)
      const [port, path] = existsSync(portFile) ? readFileSync(portFile, 'utf8').split('\n') : []
      if (path) address = `ws://127.0.0.1:${port}${path}`
    }
    socket = new WebSocket(address)
    await new Promise((done, fail) => {
      const timer = setTimeout(() => fail(Error('DevTools socket timed out')), 10000).unref()
      socket.onopen = () => { clearTimeout(timer); done() }
      socket.onerror = () => fail(Error('DevTools socket failed'))
    })
    socket.onmessage = onMessage
    socket.onclose = () => { for (const { fail } of pending.values()) fail(Error('DevTools socket closed')) }
    const { product } = await send('Browser.getVersion')
    return { product, visit, close }
  } catch (error) {
    await close()
    throw error
  }
}
