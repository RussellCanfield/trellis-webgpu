import dense from './models.json'
import q8 from './q8.json'

// Each worker receives one profile for the whole run. The shape and structure
// flows must stay dense for Q8 texture to preserve the original geometry.
const manifests = {
  original: dense,
  q8: { ...dense, tex: q8.tex },
  'q8-all': { ...dense, ...q8 },
}
export type Profile = keyof typeof manifests
export type Stage = keyof typeof dense
export function profile(value: unknown): Profile {
  return value === 'q8' || value === 'q8-all' || value === 'original' ? value : 'original'
}
export const defaultProfile = profile(import.meta.env.VITE_QUANT)
export function checkpoints(id: Profile) {
  const models = manifests[id]
  return {
    models,
    quantized: (key: Stage) => models[key] !== dense[key],
    prepareCommand: id === 'q8-all' ? 'models:q8-all' : 'models:q8',
    storageGB: Math.ceil(Object.values(models).reduce((sum, m) => sum + m.size, 0) / 1e9),
  }
}
