import type { Profile } from './checkpoints'

export type Job = {
  profile: Profile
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
  normals: Float32Array
  maps?: { uv: Float32Array; baseColor: Uint8Array; metallicRoughness: Uint8Array }
  peakStorageBytes: number
  timings: Record<string, number>
}
export type Reply =
  | { type: 'status'; message: string; fraction?: number }
  | { type: 'error'; message: string }
  | { type: 'done'; mesh: Result }
