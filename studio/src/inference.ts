export type Job = {
  image: Blob
  removeBackground: boolean
  steps: number
  seed: number
  target: number
  texture: boolean
}
export type Result = {
  positions: Float32Array
  indices: Uint32Array
  colors?: Float32Array
  timings: Record<string, number>
}
export type Reply =
  | { type: 'status'; message: string; fraction?: number }
  | { type: 'error'; message: string }
  | { type: 'done'; mesh: Result }
