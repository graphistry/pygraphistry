import { createGFQLWorker } from './index.js'

const el = id => document.getElementById(id)
const query = el('query')
const output = el('output')
const status = el('status')
const graph = document.querySelector('form svg')
const data = {
  nodes: [...graph.querySelectorAll('text')].map(node => ({ id: node.textContent })),
  edges: [...graph.querySelectorAll('line')].map(line => {
    const [src, dst] = line.dataset.edge.split(' ')
    return { src, dst }
  })
}
const client = createGFQLWorker({
  onBackendLoad: name => { status.textContent = 'Loading ' + name + '…' }
})
let generation = 0

function clear() {
  generation++
  if (!el('stop').hidden) client.cancel()
  el('stop').hidden = true
  status.textContent = ''
  output.replaceChildren()
}

function show(rows) {
  if (!rows.length) return
  const columns = Object.keys(rows[0])
  const table = document.createElement('table')
  const header = table.insertRow()
  for (const name of columns) {
    const th = document.createElement('th')
    th.textContent = name
    header.append(th)
  }
  const visible = rows.slice(0, 100)
  for (const row of visible) {
    const tr = table.insertRow()
    for (const key of columns) {
      const value = row[key]
      tr.insertCell().textContent = key === 'pagerank' && typeof value === 'number'
        ? value.toFixed(5)
        : typeof value === 'string' ? value : JSON.stringify(value)
    }
  }
  output.append(table)
  if (columns.includes('src') && columns.includes('dst')) {
    const copy = graph.cloneNode(true)
    copy.querySelector('defs').remove()
    const matches = new Set()
    for (const { src, via, dst } of visible) {
      if (via == null) matches.add(src + ' ' + dst)
      else {
        matches.add(src + ' ' + via)
        matches.add(via + ' ' + dst)
      }
    }
    for (const line of copy.querySelectorAll('line')) {
      line.classList.toggle('match', matches.has(line.dataset.edge))
    }
    output.append(copy)
  }
}

async function run(backend) {
  clear()
  const id = generation
  if (backend) {
    query.value = 'CALL graphistry.' + backend + '.pagerank()\nYIELD nodeId, pagerank\nRETURN nodeId, pagerank\nORDER BY pagerank DESC'
  }
  if (!query.value.trim()) return
  el('stop').hidden = false
  status.textContent = 'Running GFQL in your browser…'
  try {
    const rows = await client.queryAsync(data, query.value)
    if (id !== generation) return
    status.textContent = rows.length + (rows.length === 1 ? ' row' : ' rows') +
      (rows.length > 100 ? ' · showing the first 100' : '')
    show(rows)
    if (backend && rows[0]?.nodeId === 'Dee') {
      output.append('Dee ranks first. Ben links only to Dee, while Ada splits her links between Ben and Cam.')
    }
  } catch (error) {
    if (id === generation) status.textContent = error.message.trim().split('\n').at(-1)
  } finally {
    if (id === generation) el('stop').hidden = true
  }
}

function selectPath(twoHops) {
  clear()
  query.value = twoHops
    ? "MATCH (a {id: 'Ada'})-[]->(b)-[]->(c)\nRETURN a.id AS src, b.id AS via, c.id AS dst"
    : "MATCH (a {id: 'Ada'})-[]->(b)\nRETURN a.id AS src, b.id AS dst"
}

el('run').onclick = () => run()
el('stop').onclick = () => { clear(); status.textContent = 'Stopped.' }
el('path').onclick = () => selectPath(el('hop2').checked)
el('rank').onclick = () => run('igraph')
el('gb').onclick = () => run('graphblas')
query.oninput = clear
document.querySelector('form').onreset = () => selectPath(true)
selectPath(true)
el('editor').hidden = false
document.querySelector('a[href="#editor"]').hidden = false
