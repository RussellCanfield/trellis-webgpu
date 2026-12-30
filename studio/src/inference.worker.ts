import init, { generate } from '../trellis/pkg/trellis'
import { defaultProfile } from './checkpoints'
import { checkQuantizedFiles } from './weights'
import { GpuHost } from './gpu'
import { prepareImage } from './image'
import type { Job, Reply } from './inference'

const worker = self as unknown as DedicatedWorkerGlobalScope
const send = (reply: Reply, transfers: Transferable[] = []) => worker.postMessage(reply, transfers)

worker.onmessage = async ({ data }: MessageEvent<Job>) => {
  let gpu: GpuHost | undefined
  const start = performance.now()
  const timings: Record<string, number> = {}
  let last = '',
    tick = start
  const status = (message: string, fraction?: number) => {
    const now = performance.now()
    if (last === message && now - tick < 120) return
    if (last !== message) timings[message] = Math.round(now - start)
    last = message
    tick = now
    send({ type: 'status', message, fraction })
  }
  try {
    await checkQuantizedFiles(data.profile ?? defaultProfile, data.texture, status)
    status('Initializing WebGPU')
    await init()
    gpu = await GpuHost.create(status, data.profile)
    const { rgba, width, height } = await prepareImage(data.image, data.removeBackground, status)
    const model = await generate(gpu, rgba, width, height, data.seed, data.steps, data.texture, data.target)
    const positions = model.positions(),
      indices = model.indices()
    const normals = model.normals()
    const maps = data.texture
      ? { uv: model.uv(), baseColor: model.base_color(), metallicRoughness: model.metallic_roughness() }
      : undefined
    model.free()
    timings.total = Math.round(performance.now() - start)
    send(
      {
        type: 'done',
        mesh: { positions, indices, normals, maps, timings, peakStorageBytes: gpu.peakStorageBytes },
      },
      [
        positions.buffer,
        indices.buffer,
        normals.buffer,
        ...(maps ? [maps.uv.buffer, maps.baseColor.buffer, maps.metallicRoughness.buffer] : []),
      ] as Transferable[],
    )
  } catch (e) {
    console.error(e)
    send({ type: 'error', message: e instanceof Error ? e.message : String(e) })
  } finally {
    gpu?.dispose()
  }
}
