export type Row = Record<string, unknown>

// Named interfaces need not declare a string index signature. The second
// union member also accepts inline literals with extra scalar properties.
type InputRow<T> = T | (T & Record<string, string | number | boolean | null>)
export interface GraphData {
  nodes: readonly InputRow<{ id: string }>[]
  edges: readonly InputRow<{ src: string, dst: string }>[]
}
export type Backend = 'igraph' | 'graphblas'
export class PluginLoadError extends Error {
  constructor(backend: Backend, cause: unknown)
  readonly backend: Backend
  readonly cause: unknown
}
export const capabilities: {
  readonly runtime: 'pyodide'
  readonly backends: readonly Backend[]
}
export interface GFQLOptions {
  runtime?: 'pyodide'
  indexURL?: string
  wheelURL?: string
  onBackendLoad?: (backend: Backend) => void
}
export function createGFQL(options?: GFQLOptions): Promise<{
  query(data: GraphData, cypher: string): Row[]
  queryAsync(data: GraphData, cypher: string): Promise<Row[]>
  dispose(): void
}>
export function createGFQLWorker(options?: GFQLOptions): {
  queryAsync(data: GraphData, cypher: string): Promise<Row[]>
  cancel(): void
  dispose(): void
}
