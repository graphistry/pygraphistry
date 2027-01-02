import { createGFQL } from './index.js'

let client, activeId
self.onmessage = async ({ data: { id, data, cypher, options } }) => {
  activeId = id
  try {
    client ??= await createGFQL({
      ...options,
      onBackendLoad: loading => postMessage({ id: activeId, loading })
    })
    postMessage({ id, rows: await client.queryAsync(data, cypher) })
  } catch (error) {
    postMessage({ id, error: {
      message: String(error.message || error),
      backend: error.backend,
      cause: String(error.cause)
    } })
  }
}
