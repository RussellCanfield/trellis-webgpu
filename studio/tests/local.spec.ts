import { test, expect } from '@playwright/test'
import { readFile } from 'node:fs/promises'
const endpoint = process.env.TRELLIS_LOCAL_E2E
test.beforeEach(async ({ page }) => {
  test.skip(!endpoint, 'Start npm run local and set TRELLIS_LOCAL_E2E')
  const url = new URL(endpoint!)
  if (url.hostname !== '127.0.0.1') throw Error('Use loopback')
  await page.goto(url.origin)
  await expect(page.locator('#models')).toBeVisible()
})
test('model controls send explicit install and removal requests', async ({ page }) => {
  // Stub both calls so the test can never remove or install weights.
  const calls: unknown[] = []
  await page.route('**/api/v1/installs', (route) => {
    calls.push(route.request().postDataJSON())
    return route.fulfill({ json: { id: 'fake-install' } })
  })
  await page.route('**/api/v1/jobs/fake-install', (route) =>
    route.fulfill({ json: { install: true, phase: 'done' } }),
  )
  await page.route('**/api/v1/models', (route) =>
    route.fulfill({
      json: {
        models: [
          {
            id: 'triposr',
            name: 'TripoSR',
            task: 'image',
            runtime: 'CPU',
            supported: true,
            installable: true,
            installed: calls.length === 1,
            gb: 1.68,
          },
        ],
      },
    }),
  )
  await page.reload()
  page.on('dialog', (dialog) => dialog.accept())
  await page.locator('#models').click()
  await page.getByRole('button', { name: 'Install', exact: true }).click()
  await page.getByRole('button', { name: 'Remove', exact: true }).click()
  await expect(page.locator('#install-status')).toContainText('weights removed')
  expect(calls).toEqual([
    { provider: 'triposr', remove: false },
    { provider: 'triposr', remove: true },
  ])
})
test('TripoSR to Kimodo with loop, seed and skinned GLB', async ({ page }, info) => {
  test.setTimeout(240000)
  await page.selectOption('#image-model', 'triposr')
  await page.reload()
  await expect(page.locator('#image-model')).toHaveValue('triposr')
  await page.click('#generate')
  await expect(page.locator('#badge')).toContainText('TripoSR', { timeout: 100000 })
  await page.click('#rig-tab')
  await page.selectOption('#motion-source', 'kimodo')
  await page.fill('#motion-seed', '43')
  await page.fill('#prompt', 'Run')
  await page.check('#generate-loop')
  const posted = page.waitForRequest('**/api/v1/jobs')
  await page.click('#make-motion')
  expect((await posted).postDataJSON()).toMatchObject({ provider: 'kimodo', seed: 43, loop: true })
  await expect(page.locator('#motion')).toHaveValue('Loop · Run', { timeout: 90000 })
  const download = page.waitForEvent('download')
  await page.click('#export')
  const path = info.outputPath('rig.glb')
  await (await download).saveAs(path)
  const data = await readFile(path)
  const doc = JSON.parse(data.toString('utf8', 20, 20 + data.readUInt32LE(12)))
  const attributes = doc.meshes[0].primitives[0].attributes
  for (const key of ['COLOR_0', 'JOINTS_0', 'WEIGHTS_0']) expect(attributes[key]).toBeDefined()
  const clip = doc.animations.at(-1)
  expect(clip.channels).toHaveLength(18)
  for (const s of clip.samplers) {
    const a = doc.accessors[s.output],
      size = a.type === 'VEC4' ? 16 : 12
    const offset =
      28 + data.readUInt32LE(12) + (doc.bufferViews[a.bufferView].byteOffset ?? 0) + (a.byteOffset ?? 0)
    const end = offset + (a.count - 1) * size
    expect(data.subarray(offset, offset + size).equals(data.subarray(end, end + size))).toBe(true)
  }
})
