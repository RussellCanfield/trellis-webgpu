import { expect, test } from '@playwright/test'

for (const subgroups of [false, true]) {
  const flavor = subgroups ? 'subgroup' : 'portable'
  test(`TRELLIS.2 ${flavor} kernels match scalar f64 references`, async ({ page }) => {
    await page.goto('/')
    const errors = await page.evaluate(async (useSubgroups) => {
      const adapter = await navigator.gpu?.requestAdapter()
      if (!adapter) return null
      if (
        useSubgroups &&
        (!adapter.features.has('subgroups') || !navigator.gpu.wgslLanguageFeatures?.has('subgroup_id'))
      )
        return null

      const gpuPath = '/src/gpu.ts'
      const wasmPath = '/trellis/pkg/trellis.js'
      const { GpuHost } = (await import(gpuPath)) as typeof import('../src/gpu')
      const api = await import(wasmPath)
      await api.default()
      const device = await adapter.requestDevice({ requiredFeatures: useSubgroups ? ['subgroups'] : [] })
      const host = new GpuHost(device, () => {})
      try {
        const errors: Float32Array = await api.validate_math(host)
        return Array.from(errors)
      } finally {
        host.dispose()
      }
    }, subgroups)

    test.skip(errors === null, `No WebGPU adapter supporting ${flavor} kernels.`)
    const cases = [
      'F32 GELU',
      'BF16 tanh GELU',
      'F16 SiLU',
      'timestep',
      '7-channel output',
      'Q8 partial tiles',
      'Q8 single row',
      'residual add',
      'gated residual',
      'single-token gated residual',
      'DINO self',
      'flow self',
      'flow cross',
      'single key',
    ]
    expect(errors).toHaveLength(cases.length)
    errors?.forEach((error, i) => expect(error, cases[i]).toBeLessThan(0.0002))
  })
}

test('WebGPU texel projection matches exhaustive Rust cell search', async ({ page }) => {
  await page.goto('/')
  const error = await page.evaluate(async () => {
    if (!(await navigator.gpu?.requestAdapter())) return null
    const gpuPath = '/src/gpu.ts'
    const wasmPath = '/trellis/pkg/trellis.js'
    const { GpuHost } = (await import(gpuPath)) as typeof import('../src/gpu')
    const api = await import(wasmPath)
    await api.default()
    const host = await GpuHost.create(() => {})
    try {
      return await api.validate_projection(host)
    } finally {
      host.dispose()
    }
  })
  test.skip(error === null, 'Requires WebGPU')
  expect(error).toBe(0)
})
