export type Row = Record<string, string | number | boolean | null>
export interface GraphData {
  nodes: (Row & { id: string })[]
  edges: (Row & { src: string, dst: string })[]
}
export function createGFQL(options?: {
  indexURL?: string
  wheelURL?: string
}): Promise<{
  query(data: GraphData, cypher: string): Row[]
  dispose(): void
}>
