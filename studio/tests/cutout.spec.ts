import { test, expect } from '@playwright/test'

test('background removal isolates an opaque photo locally', async ({ page }) => {
  test.skip(!process.env.TRELLIS_E2E, 'Requires the local U²-Netp checkpoint')
  await page.goto('/')
  const coverage = await page.evaluate(async () => {
    const path = '/src/image.ts'
    const { prepareImage } = (await import(path)) as typeof import('../src/image')
    const source = await createImageBitmap(await fetch('/scout.png').then((r) => r.blob()))
    const canvas = new OffscreenCanvas(640, 480)
    const ctx = canvas.getContext('2d')!
    ctx.fillStyle = '#fff'
    ctx.fillRect(0, 0, 640, 480)
    ctx.drawImage(source, 80, 0, 480, 480)
    const photo = await canvas.convertToBlob({ type: 'image/jpeg' })
    const image = await prepareImage(photo, true, () => {})
    let count = 0
    for (let i = 3; i < image.rgba.length; i += 4) if (image.rgba[i] > 204) count++
    return count / (640 * 480)
  })
  expect(coverage).toBeGreaterThan(0.15)
  expect(coverage).toBeLessThan(0.65)
})
