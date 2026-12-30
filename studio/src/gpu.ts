import { defaultProfile, type Profile } from './checkpoints'
import { loadWeights, type Stage, type Status } from './weights'

const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC

/** Resource and submission host for the Rust graph. Buffer IDs stay stable
 * until explicitly recycled. The graph never passes tensors through JS arrays. */
export class GpuHost {
  // Includes pooled storage buffers until destroyed. Excludes readback,
  // browser/driver allocations and the Three.js viewer.
  private storageBytes = 0
  peakStorageBytes = 0
  private next = 0
  private buffers = new Map<number, GPUBuffer>()
  private pool = new Map<number, GPUBuffer[]>()
  private kernels = new Map<string, GPUComputePipeline>()
  private encoder?: GPUCommandEncoder
  private pass?: GPUComputePassEncoder
  private queued = 0
  private error?: string

  constructor(
    readonly device: GPUDevice,
    readonly report: Status,
    private readonly profile: Profile = defaultProfile,
  ) {
    device.addEventListener('uncapturederror', (event) => {
      this.error ??= event.error.message
      console.error(event.error.message)
    })
    void device.lost.then((info) => {
      this.error = 'WebGPU device lost. ' + info.message
    })
  }

  static async create(report: Status, profile = defaultProfile) {
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' })
    if (!adapter) throw new Error('WebGPU is unavailable. Use Chrome with graphics acceleration enabled.')
    const { maxStorageBufferBindingSize, maxBufferSize, maxComputeWorkgroupStorageSize } = adapter.limits
    if (maxStorageBufferBindingSize < 512 * 1024 ** 2)
      throw new Error('This GPU supports less than 512 MiB per storage buffer.')
    const requiredFeatures = (['shader-f16', 'subgroups'] as GPUFeatureName[]).filter((f) =>
      adapter.features.has(f),
    )
    const device = await adapter.requestDevice({
      requiredFeatures,
      requiredLimits: { maxStorageBufferBindingSize, maxBufferSize, maxComputeWorkgroupStorageSize },
    })
    return new GpuHost(device, report, profile)
  }

  feature(name: GPUFeatureName) {
    return (
      this.device.features.has(name) &&
      (name !== 'subgroups' || !!navigator.gpu.wgslLanguageFeatures?.has('subgroup_id'))
    )
  }

  private keep(buffer: GPUBuffer) {
    this.buffers.set(++this.next, buffer)
    return this.next
  }

  private get(id: number) {
    const buffer = this.buffers.get(id)
    if (!buffer) throw new Error('Released GPU allocation ' + id)
    return buffer
  }

  private create(size: number, mappedAtCreation = false) {
    if (!size || size > this.device.limits.maxStorageBufferBindingSize) {
      throw new Error('The geometry exceeds this GPU’s buffer limit. Try a simpler input.')
    }
    const buffer = this.device.createBuffer({ size, usage: storage, mappedAtCreation })
    this.storageBytes += size
    this.peakStorageBytes = Math.max(this.peakStorageBytes, this.storageBytes)
    return buffer
  }

  allocate(len: number) {
    const bytes = len * 4
    return this.keep(this.pool.get(bytes)?.pop() ?? this.create(bytes))
  }

  write(data: Uint8Array<ArrayBuffer>) {
    // Fresh buffer because a queue.writeBuffer into a recycled allocation
    // could race commands waiting inside the current command encoder.
    const buffer = this.create(Math.ceil(data.byteLength / 4) * 4, true)
    new Uint8Array(buffer.getMappedRange()).set(data)
    buffer.unmap()
    return this.keep(buffer)
  }

  recycle(id: number) {
    const b = this.get(id)
    if (!this.pool.has(b.size)) this.pool.set(b.size, [])
    this.pool.get(b.size)!.push(b)
    this.buffers.delete(id)
  }

  clear() {
    for (const list of this.pool.values())
      for (const b of list) {
        this.storageBytes -= b.size
        b.destroy()
      }
    this.pool.clear()
  }

  dispatch(code: string, ids: Uint32Array, x: number, y: number, z: number) {
    if (this.error) throw new Error(this.error)
    let kernel = this.kernels.get(code)
    if (!kernel) {
      const module = this.device.createShaderModule({ code })
      kernel = this.device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } })
      this.kernels.set(code, kernel)
    }
    const group = this.device.createBindGroup({
      layout: kernel.getBindGroupLayout(0),
      entries: Array.from(ids, (id, binding) => ({ binding, resource: { buffer: this.get(id) } })),
    })
    this.encoder ??= this.device.createCommandEncoder()
    this.pass ??= this.encoder.beginComputePass()
    this.pass.setPipeline(kernel)
    this.pass.setBindGroup(0, group)
    this.pass.dispatchWorkgroups(x, y, z)
    if (++this.queued >= 64) this.flush()
  }

  transfer(a: number, i: number, b: number, j: number, n: number) {
    this.pass?.end()
    this.pass = undefined
    this.encoder ??= this.device.createCommandEncoder()
    this.encoder.copyBufferToBuffer(this.get(a), i * 4, this.get(b), j * 4, n * 4)
  }

  flush() {
    if (!this.encoder) return
    this.pass?.end()
    this.pass = undefined
    this.device.queue.submit([this.encoder.finish()])
    this.encoder = undefined
    this.queued = 0
  }

  async done() {
    this.flush()
    await this.device.queue.onSubmittedWorkDone()
    if (this.error) throw new Error(this.error)
  }

  async download(id: number) {
    const b = this.get(id)
    const dest = this.device.createBuffer({
      size: b.size,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    })
    try {
      this.flush()
      const encoder = this.device.createCommandEncoder()
      encoder.copyBufferToBuffer(b, 0, dest, 0, b.size)
      this.device.queue.submit([encoder.finish()])
      await dest.mapAsync(GPUMapMode.READ)
      if (this.error) throw new Error(this.error)
      return dest.getMappedRange().slice(0)
    } finally {
      dest.destroy()
    }
  }

  stage(name: Stage) {
    return loadWeights(name, this.report, (data) => this.write(data), this.profile)
  }

  dispose() {
    this.clear()
    for (const b of this.buffers.values()) b.destroy()
    this.buffers.clear()
    this.device.destroy()
  }
}
