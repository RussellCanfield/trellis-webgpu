import { test, expect } from '@playwright/test'

test('TRELLIS.2 generates a colored indexed GLB in the browser', async ({ page }) => {
  test.skip(!process.env.TRELLIS_E2E, 'Requires local 512 checkpoints and WebGPU')
  test.setTimeout(1200_000)
  const start = Date.now()
  page.on('console', (msg) => console.log(((Date.now() - start) / 1000).toFixed(2), msg.text().slice(0, 700)))
  page.on('pageerror', (e) => console.log(e))
  await page.goto('/')
  const result = await page.evaluate(
    async (steps) => {
      const path = '/src/geometry.ts'
      const { geometryFor, exportModel } = (await import(path)) as typeof import('../src/geometry')
      const worker = new Worker('/src/inference.worker.ts', { type: 'module' })
      const image = await fetch('/scout.png').then((r) => r.blob())
      let last = ''
      const mesh = await new Promise<import('../src/inference').Result>((resolve, reject) => {
        worker.onerror = (e) => reject(new Error(e.message))
        worker.onmessage = ({ data }) => {
          if (data.type === 'done') resolve(data.mesh)
          else if (data.type === 'error') reject(new Error(data.message))
          else if (last !== data.message) console.log((last = data.message))
        }
        worker.postMessage({ image, steps, target: 300000, seed: 42, texture: true, removeBackground: true })
      })
      worker.terminate()
      console.log(JSON.stringify(mesh.timings))
      const geometry = geometryFor(mesh)
      const blob = await exportModel(geometry, 'Scout')
      const link = document.createElement('a')
      link.download = 'scout.glb'
      link.href = URL.createObjectURL(blob)
      const n = mesh.positions.length / 3
      link.id = 'save'
      link.textContent = 'Save example'
      document.body.replaceChildren(link)
      return {
        vertices: n,
        faces: mesh.indices.length / 3,
        colors: mesh.colors?.length,
        valid:
          mesh.indices.every((i) => i < n) &&
          mesh.positions.every(Number.isFinite) &&
          mesh.colors?.every((c) => c >= 0 && c <= 1),
        bytes: blob.size,
        elapsed: mesh.timings.total,
      }
    },
    Number(process.env.STEPS || 12),
  )
  console.log(result)
  expect(result.vertices).toBeGreaterThan(5000)
  expect(result.faces).toBeGreaterThan(5000)
  expect(result.colors).toBe(result.vertices * 3)
  expect(result.valid).toBe(true)
  if (process.env.SAVE_MODEL) {
    const download = page.waitForEvent('download')
    await page.locator('#save').click()
    await (await download).saveAs(process.env.SAVE_MODEL)
  }
})
