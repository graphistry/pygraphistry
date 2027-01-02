import { createGFQL } from './index.js'

export async function smoke(options) {
  const runtime = await createGFQL(options)
  const data = {
    nodes: ['Ada', 'Ben', 'Cam', 'Dee'].map(id => ({ id })),
    edges: [{ src: 'Ada', dst: 'Ben' }, { src: 'Ada', dst: 'Cam' }, { src: 'Ben', dst: 'Dee' }]
  }
  const query = cypher => runtime.query(data, cypher)
  try {
    const rows = query("MATCH (a {id: 'Ada'})-[]->(b)-[]->(c) RETURN c.id AS friend")
    if (JSON.stringify(rows) !== '[{"friend":"Dee"}]') throw Error(JSON.stringify(rows))
    let rejected = false
    try { query('MATCH (') } catch { rejected = true }
    if (!rejected) throw Error('Invalid query succeeded')
    const neighbors = query("MATCH (a {id: 'Ada'})-[]->(b) RETURN b.id AS friend")
    if (neighbors.map(row => row.friend).sort().join(',') !== 'Ben,Cam') {
      throw Error(JSON.stringify(neighbors))
    }
    return rows
  } finally {
    runtime.dispose()
  }
}
