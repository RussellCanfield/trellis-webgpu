import { createSHA256 } from 'hash-wasm'
import manifest from './models.json'

export type Stage = keyof typeof manifest
export type Status = (message: string, fraction?: number) => void

const labels: Record<Stage, string> = {
  dino: 'image encoder',
  ss: 'structure flow',
  ssdec: 'structure decoder',
  shape: 'shape flow',
  shapedec: 'shape decoder',
  tex: 'texture flow',
  texdec: 'texture decoder',
  mask: 'background model',
}

async function cached(hash: string, size: number) {
  try {
    const dir = await navigator.storage.getDirectory()
    const file = await dir.getFileHandle(hash)
    const blob = await file.getFile()
    if (blob.size === size) return blob
  } catch {
    /* Absent or private browsing */
  }
}

// Each remote checkpoint streams into an origin-private file in the worker.
// Publish the content-addressed name only after the complete hash matches.
async function checkpoint(key: Stage, status: Status) {
  const spec = manifest[key]
  const base = import.meta.env.VITE_MODEL_BASE
  const name = key === 'mask' ? 'mask.onnx' : key + '.safetensors'
  const hit = !base && (await cached(spec.sha256, spec.size))
  if (hit) return hit.stream()
  // Both Vite workers in src/ and built workers in assets/ live one level deep.
  const url = base ? new URL(name, new URL(base, new URL('../', self.location.href))) : spec.url
  status('Loading ' + labels[key], 0)
  const response = await fetch(url, { credentials: 'omit', cache: 'no-store' })
  if (!response.ok || !response.body || response.headers.get('content-type')?.includes('text/html')) {
    throw new Error('Could not load ' + name + '. Check the model files or run npm run models.')
  }
  // Local mirrors are verified by scripts/models.mjs. Skip the disk cache.
  if (base) return response.body

  const hash = await createSHA256()
  const file = await navigator.storage
    .getDirectory()
    .then((root) => root.getFileHandle(spec.sha256, { create: true }))
    .catch(() => {
      throw new Error('Browser storage unavailable. Use a local model mirror or enable site storage.')
    })
  const sink = await file.createWritable()
  let total = 0
  try {
    for await (const bytes of response.body) {
      total += bytes.length
      if (total > spec.size) throw new Error('Unexpected checkpoint length.')
      hash.update(bytes)
      await sink.write(bytes)
      status('Downloading ' + labels[key], total / spec.size)
    }
    if (total !== spec.size || hash.digest('hex') !== spec.sha256) {
      throw new Error('Model download was incomplete. Please retry.')
    }
    await sink.close()
  } catch (e) {
    await sink.abort().catch(() => undefined)
    if (e instanceof DOMException && e.name === 'QuotaExceededError') {
      throw new Error('Free 12 GB of browser storage or use a local model mirror.')
    }
    throw e
  }
  return (await file.getFile()).stream()
}

// Consume at most one tensor at once, even for checkpoints larger than 2 GiB.
class Reader {
  private chunk: Uint8Array = new Uint8Array()
  private bytes = 0
  constructor(
    private stream: ReadableStreamDefaultReader<Uint8Array>,
    private report: (bytes: number) => void,
  ) {}
  async take(n: number) {
    const data = new Uint8Array(n)
    let at = 0
    while (at < n) {
      if (!this.chunk.length) {
        const part = await this.stream.read()
        if (part.done) throw new Error('Incomplete model file. Run npm run models again.')
        this.chunk = part.value
      }
      const count = Math.min(n - at, this.chunk.length)
      data.set(this.chunk.subarray(0, count), at)
      this.chunk = this.chunk.subarray(count)
      at += count
    }
    this.bytes += n
    this.report(this.bytes)
    return data
  }
}

interface Descriptor {
  shape: number[]
  dtype: string
  data_offsets: [number, number]
}

// The model stores small constants in half precision too. Expand them once
// so normalization, scale and bias shaders can always read float32.
function expand(raw: Uint8Array<ArrayBuffer>, dtype: string) {
  const count = raw.length / 2
  const values = new Float32Array(count)
  const words = new Uint16Array(raw.buffer)
  if (dtype === 'BF16') {
    const bits = new Uint32Array(values.buffer)
    for (let i = 0; i < count; i++) bits[i] = words[i] << 16
  } else {
    for (let i = 0; i < count; i++) {
      const x = words[i],
        e = (x >> 10) & 31
      values[i] = (x & 32768 ? -1 : 1) * ((x & 1023) + (e ? 1024 : 0)) * 2 ** ((e || 1) - 25)
    }
  }
  return new Uint8Array(values.buffer)
}

export async function loadWeights(
  key: Stage,
  status: Status,
  upload: (bytes: Uint8Array<ArrayBuffer>) => number,
) {
  const stream = await checkpoint(key, status)
  const size = manifest[key].size
  const reader = new Reader(stream.getReader(), (n) => status('Reading ' + labels[key], n / size))
  const length = Number(new DataView((await reader.take(8)).buffer).getBigUint64(0, true))
  if (length > 4_194_304) throw new Error('Invalid SafeTensors file.')
  const header: Record<string, Descriptor> = JSON.parse(new TextDecoder().decode(await reader.take(length)))
  delete header.__metadata__
  const entries = Object.entries(header).sort((a, b) => a[1].data_offsets[0] - b[1].data_offsets[0])
  const result: Record<string, unknown> = {}
  let offset = 0
  for (const [
    name,
    {
      shape,
      dtype,
      data_offsets: [a, b],
    },
  ] of entries) {
    const len = shape.reduce((x, y) => x * y, 1)
    if (
      !['F16', 'F32', 'BF16'].includes(dtype) ||
      a !== offset ||
      b - a !== len * (dtype === 'F32' ? 4 : 2) ||
      b - a > 256 * 1024 ** 2 ||
      b + length + 8 > size
    )
      throw new Error('Invalid weight ' + name)
    const data = await reader.take(b - a)
    const unpack = dtype !== 'F32' && (shape.length < 2 || len <= 65536)
    const id = upload(unpack ? expand(data, dtype) : data)
    result[name] = { id, shape, len, dtype: unpack ? 'F32' : dtype }
    offset = b
  }
  if (offset + 8 + length !== size) throw new Error('Incomplete SafeTensors file.')
  return JSON.stringify(result)
}

export async function maskWeights(status: Status) {
  return new Uint8Array(await new Response(await checkpoint('mask', status)).arrayBuffer())
}
