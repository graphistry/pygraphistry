export type Row = Record<string, unknown>

// Named interfaces need not declare a string index signature. The second
// union member also accepts inline literals with extra scalar properties.
type InputRow<T> = T | (T & Record<string, string | number | boolean | null>)
export interface GraphData {
  nodes: readonly InputRow<{ id: string }>[]
  edges: readonly InputRow<{ src: string, dst: string }>[]
}
export function createGFQL(options?: {
  indexURL?: string
  wheelURL?: string
}): Promise<{
  query(data: GraphData, cypher: string): Row[]
  dispose(): void
}>
