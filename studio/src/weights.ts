import { createSHA256 } from 'hash-wasm'
import { checkpoints, defaultProfile, type Stage, type Profile } from './checkpoints'

export type { Stage }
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

const base = import.meta.env.MODE === 'desktop' ? './models/' : import.meta.env.VITE_MODEL_BASE
function locationFor(key: Stage, profile: Profile) {
  const { models, quantized, prepareCommand } = checkpoints(profile)
  const spec = models[key]
  const name = key === 'mask' ? 'mask.onnx' : key + (quantized(key) ? '.q8' : '') + '.safetensors'
  // Both Vite workers in src/ and built workers in assets/ live one level deep.
  const root = new URL('../', self.location.href)
  const url = base ? new URL(name, new URL(base, root)) : new URL(spec.url, root)
  const command = quantized(key) ? prepareCommand : 'models'
  const missing =
    'Could not load ' + name + '. Choose Original or check the files for npm run ' + command + '.'
  return { spec, url, missing }
}

// Avoid downloading several GB of shared stages before discovering a host
// doesn't offer the optional Q8 files. Cached files also work offline.
export async function checkQuantizedFiles(profile: Profile, texture: boolean, status: Status) {
  const keys: Stage[] = texture ? ['ss', 'shape', 'tex'] : ['ss', 'shape']
  for (const key of keys.filter(checkpoints(profile).quantized)) {
    status('Checking Q8 files')
    const { spec, url, missing } = locationFor(key, profile)
    if (!base && (await cached(spec.sha256, spec.size))) continue
    const response = await fetch(url, { method: 'HEAD', credentials: 'omit', cache: 'no-store' }).catch(
      () => null,
    )
    const length = response?.headers.get('content-length')
    if (
      !response?.ok ||
      response.headers.get('content-type')?.includes('text/html') ||
      (length && Number(length) !== spec.size)
    )
      throw new Error(missing)
  }
}

// Each remote checkpoint streams into an origin-private file in the worker.
// Publish the content-addressed name only after the complete hash matches.
async function checkpoint(key: Stage, status: Status, profile: Profile) {
  const { spec, url, missing } = locationFor(key, profile)
  const hit = !base && (await cached(spec.sha256, spec.size))
  if (hit) return hit.stream()
  status('Loading ' + labels[key], 0)
  const response = await fetch(url, { credentials: 'omit', cache: 'no-store' })
  if (!response.ok || !response.body || response.headers.get('content-type')?.includes('text/html')) {
    throw new Error(missing)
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
      throw new Error(
        'Free ' + checkpoints(profile).storageGB + ' GB of browser storage or use a local model mirror.',
      )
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
  profile: Profile,
) {
  const { models, quantized } = checkpoints(profile)
  const stream = await checkpoint(key, status, profile)
  const size = models[key].size
  return readWeights(stream, size, quantized(key), (n) => status('Reading ' + labels[key], n / size), upload)
}

export async function readWeights(
  stream: ReadableStream<Uint8Array>,
  size: number,
  allowQ8: boolean,
  report: (bytes: number) => void,
  upload: (bytes: Uint8Array<ArrayBuffer>) => number,
) {
  const reader = new Reader(stream.getReader(), report)
  const length = Number(new DataView((await reader.take(8)).buffer).getBigUint64(0, true))
  if (length > 4_194_304) throw new Error('Invalid SafeTensors file.')
  const header: Record<string, Descriptor> = JSON.parse(new TextDecoder().decode(await reader.take(length)))
  delete header.__metadata__
  const entries = Object.entries(header).sort((a, b) => a[1].data_offsets[0] - b[1].data_offsets[0])
  const result: Record<string, unknown> = {}
  let offset = 0
  for (let i = 0; i < entries.length; i++) {
    const [
      name,
      {
        shape,
        dtype,
        data_offsets: [a, b],
      },
    ] = entries[i]
    const len = shape.reduce((x, y) => x * y, 1)
    if (dtype === 'I8') {
      // Read the matrix and its immediately following scale table as one
      // buffer. The Rust graph still sees the original logical dimensions.
      const scales = entries[++i]
      const end = b + len / 16
      if (
        !allowQ8 ||
        !name.endsWith('.weight') ||
        shape.length !== 2 ||
        !shape.every((x) => Number.isSafeInteger(x) && x > 0) ||
        shape[1] % 32 ||
        len % 64 ||
        a !== offset ||
        b - a !== len ||
        end - a > 256 * 1024 ** 2 ||
        end + length + 8 > size ||
        scales?.[0] !== name + '.absmax' ||
        scales[1].dtype !== 'BF16' ||
        scales[1].shape.length !== 2 ||
        scales[1].shape[0] !== shape[0] ||
        scales[1].shape[1] !== shape[1] / 32 ||
        scales[1].data_offsets[0] !== b ||
        scales[1].data_offsets[1] !== end
      )
        throw new Error('Invalid Q8 weight ' + name)
      result[name] = { id: upload(await reader.take(end - a)), shape, len, dtype: 'Q8' }
      offset = end
      continue
    }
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
  return new Uint8Array(await new Response(await checkpoint('mask', status, defaultProfile)).arrayBuffer())
}
