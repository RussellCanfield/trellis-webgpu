import { test, expect } from '@playwright/test'
import { readFile } from 'node:fs/promises'

test('inspect, export and replace the example', async ({ page }, info) => {
  const crashes: Error[] = []
  page.on('pageerror', (error) => crashes.push(error))
  await page.setViewportSize({ width: 1440, height: 900 })
  await page.goto('/')
  await expect(page.locator('#stats')).toContainText('triangles')
  await expect(page.locator('#hint')).toBeHidden()
  await page.screenshot({ path: info.outputPath('desktop.png') })
  await page.getByRole('button', { name: 'Clay' }).click()
  await expect(page.locator('#clay')).toHaveAttribute('aria-pressed', 'true')
  await page.getByRole('button', { name: 'Wireframe' }).click()
  await page.locator('#expand').click()
  await expect(page.locator('#viewport')).toHaveClass('wide')
  await page.keyboard.press('Escape')
  await page.locator('#grid').click()
  await page.locator('#reset').click()
  await page.locator('#paint').click()
  const download = page.waitForEvent('download')
  await page.locator('#export').click()
  const bytes = await readFile(await (await download).path())
  expect(bytes.toString('utf8', 0, 4)).toBe('glTF')
  const gltf = JSON.parse(bytes.toString('utf8', 20, 20 + bytes.readUInt32LE(12)))
  const mesh = gltf.meshes[0].primitives[0]
  expect(mesh.attributes.TEXCOORD_0).toBeDefined()
  expect(mesh.attributes.NORMAL).toBeDefined()
  const pbr = gltf.materials[mesh.material].pbrMetallicRoughness
  expect(pbr.baseColorTexture.index).not.toEqual(pbr.metallicRoughnessTexture.index)
  for (const ref of [pbr.baseColorTexture, pbr.metallicRoughnessTexture]) {
    const image = gltf.images[gltf.textures[ref.index].source]
    expect(image.mimeType).toBe('image/png')
    const offset = 28 + bytes.readUInt32LE(12) + (gltf.bufferViews[image.bufferView].byteOffset ?? 0)
    expect(bytes.readUInt32BE(offset + 16)).toBe(2048)
    expect(bytes.readUInt32BE(offset + 20)).toBe(2048)
  }
  await page.setViewportSize({ width: 390, height: 844 })
  await page.screenshot({ path: info.outputPath('mobile.png'), fullPage: true })
  await page.locator('#clear').click()
  await expect(page.locator('#generate')).toBeDisabled()
  await page.locator('#file').setInputFiles('public/scout.png')
  await expect(page.locator('#source')).toBeVisible()
  await page.locator('#help').click()
  await expect(page.getByRole('dialog')).toBeVisible()
  expect(crashes).toEqual([])
})

test('texture toggle preserves nonmetallic geometry-only export', async ({ page }) => {
  await page.goto('/')
  const result = await page.evaluate(async () => {
    const path = '/src/geometry.ts'
    const { assetFor, exportModel, disposeAsset } = (await import(path)) as typeof import('../src/geometry')
    const asset = assetFor({
      positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
      normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
      indices: new Uint32Array([0, 1, 2]),
      timings: {},
      peakStorageBytes: 0,
    })
    const bytes = await (await exportModel(asset, 'Triangle')).arrayBuffer()
    disposeAsset(asset)
    const length = new DataView(bytes).getUint32(12, true)
    const gltf = JSON.parse(new TextDecoder().decode(bytes.slice(20, 20 + length)))
    const primitive = gltf.meshes[0].primitives[0]
    return {
      attrs: Object.keys(primitive.attributes).sort(),
      images: gltf.images?.length ?? 0,
      metallic: gltf.materials[primitive.material].pbrMetallicRoughness.metallicFactor,
    }
  })
  expect(result).toEqual({ attrs: ['NORMAL', 'POSITION'], images: 0, metallic: 0 })
})
