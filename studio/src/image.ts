import { env, InferenceSession, Tensor } from 'onnxruntime-web/wasm'
import runtimeUrl from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url'
import wasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url'
import { maskWeights, type Status } from './weights'

env.wasm.wasmPaths = {
  mjs: new URL(runtimeUrl, self.location.href).href,
  wasm: new URL(wasmUrl, self.location.href).href,
}
env.wasm.numThreads = self.crossOriginIsolated ? 4 : 1

function surface(width: number, height: number) {
  const ctx = new OffscreenCanvas(width, height).getContext('2d', { willReadFrequently: true })
  if (!ctx) throw new Error('This browser needs OffscreenCanvas support. Try a current version of Chrome.')
  ctx.imageSmoothingQuality = 'high'
  return ctx
}

// U²-Netp is small enough for CPU inference. Avoid loading it on transparent inputs.
async function cutout(ctx: OffscreenCanvasRenderingContext2D, weights: Uint8Array) {
  const { width, height } = ctx.canvas
  const size = 320
  const n = size * size
  const mask = surface(size, size)
  const scale = size / Math.max(width, height)
  const w = Math.round(width * scale),
    h = Math.round(height * scale)
  const x = Math.floor((size - w) / 2),
    y = Math.floor((size - h) / 2)
  mask.drawImage(ctx.canvas, x, y, w, h)
  const pixels = mask.getImageData(0, 0, size, size)
  const input = new Float32Array(3 * n)
  for (let i = 0; i < n; i++) {
    if (!pixels.data[4 * i + 3]) continue
    input[i] = (pixels.data[4 * i] / 255 - 0.485) / 0.229
    input[i + n] = (pixels.data[4 * i + 1] / 255 - 0.456) / 0.224
    input[i + n * 2] = (pixels.data[4 * i + 2] / 255 - 0.406) / 0.225
  }
  const session = await InferenceSession.create(weights, { executionProviders: ['wasm'] })
  try {
    const tensor = new Tensor('float32', input, [1, 3, size, size])
    const [output] = session.outputNames
    const result = await session.run({ [session.inputNames[0]]: tensor }, [output])
    const alpha = result[output].data as Float32Array
    let max = 0
    for (let i = 0; i < n; i++) {
      max = Math.max(max, alpha[i])
      pixels.data[4 * i + 3] = (alpha[i] - 0.08) * (255 / 0.84)
    }
    result[output].dispose()
    tensor.dispose()
    if (max < 0.45) throw new Error('No clear subject. Try a transparent PNG or turn off background removal.')
    mask.putImageData(pixels, 0, 0)
    ctx.globalCompositeOperation = 'destination-in'
    ctx.drawImage(mask.canvas, x, y, w, h, 0, 0, width, height)
    ctx.globalCompositeOperation = 'source-over'
  } finally {
    await session.release()
  }
}

export async function prepareImage(blob: Blob, removeBackground: boolean, status: Status) {
  const image = await createImageBitmap(blob)
  const scale = Math.min(1, 1536 / Math.max(image.width, image.height))
  const w = Math.max(1, Math.round(image.width * scale)),
    h = Math.max(1, Math.round(image.height * scale))
  const ctx = surface(w, h)
  ctx.drawImage(image, 0, 0, w, h)
  image.close()
  let data = ctx.getImageData(0, 0, w, h).data
  if (removeBackground) {
    let transparent = 0
    for (let i = 3; i < data.length; i += 4) if (data[i] < 32) transparent++
    if (transparent < w * h * 0.01) {
      const weights = await maskWeights(status)
      status('Removing background')
      await cutout(ctx, weights)
      data = ctx.getImageData(0, 0, w, h).data
    }
  }

  return { rgba: new Uint8Array(data.buffer), width: w, height: h }
}
