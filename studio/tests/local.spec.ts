import { test, expect } from '@playwright/test'
import { copyFile, readFile } from 'node:fs/promises'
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
  const capture = process.env.STUDIO_SCREENSHOTS === endpoint
  if (capture) {
    await page.setViewportSize({ width: 1360, height: 990 })
    await page.emulateMedia({ reducedMotion: 'reduce', colorScheme: 'light' })
  }
  await page.selectOption('#image-model', 'triposr')
  await page.reload()
  await expect(page.locator('#image-model')).toHaveValue('triposr')
  await page.click('#generate')
  if (capture) {
    await expect(page.locator('#stage')).toHaveText('Generating', { timeout: 30000 })
    await page.locator('#progress').screenshot({ path: 'benchmarks/game-progress.png' })
  }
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
  if (capture) await copyFile(path, 'benchmarks/scout-run.glb')
})

test('catalog capabilities and progress follow the current host', async ({ page }) => {
  const providers = [
    ['triposr', 'image'],
    ['unimate', 'motion'],
    ['sfx', 'fx'],
    ['ming', 'voice'],
    ['kimodo', 'motion'],
  ].map(([id, task]) => ({
    id,
    task,
    name: 'Test ' + id,
    runtime: id === 'kimodo' ? 'Metal' : 'CPU',
    installed: id !== 'kimodo',
    supported: id !== 'kimodo',
    gb: 2.7,
    loop: 'none',
    installable: id !== 'kimodo',
  }))
  await page.route('**/api/v1/models', (route) => route.fulfill({ json: { models: providers } }))
  await page.route('**/api/v1/jobs', (route) => route.fulfill({ json: { id: 'test-run' } }))
  let phase = 'queued'
  let cancelled = 0
  await page.route('**/api/v1/jobs/test-run', (route) => {
    if (route.request().method() === 'DELETE') cancelled++
    return route.fulfill({ json: { phase, error: 'Worker unavailable' } })
  })
  await page.reload()
  await page.click('#models')
  await expect(page.locator('#catalog')).not.toContainText(/Metal|Apple Silicon/)
  await expect(page.locator('#catalog')).toContainText('2.7 GB')
  await page.click('#close-catalog')
  await page.uncheck('#mask')
  for (const [index, [tab, action]] of [
    ['create', 'generate'],
    ['rig', 'make-motion'],
    ['fx', 'generate-fx'],
    ['voice', 'render-voice'],
  ].entries()) {
    await page.click('#' + tab + '-tab')
    if (tab === 'rig') {
      await expect(page.locator('#rig-status')).toContainText('joints')
      await page.selectOption('#motion-source', 'unimate')
      await page.fill('#prompt', 'Wave')
    }
    if (tab === 'fx') await page.click('#fx-ai')
    const start = page.locator('#' + action)
    phase = 'queued'
    await start.click()
    const panel = page.locator('#progress')
    await expect(panel).toBeInViewport()
    await expect(page.locator('#job-name')).toHaveText(providers[index].name)
    await expect(page.locator('#stage')).toHaveText('Queued')
    await expect(panel.locator('progress:indeterminate')).toHaveCount(1)
    phase = 'running'
    await expect(page.locator('#stage')).toHaveText('Generating')
    await expect(page.locator('#elapsed')).toHaveText(/\d+:\d\d/)
    if (process.env.REVIEW_UI && tab === 'rig')
      await page.screenshot({ path: 'test-results/review-progress.jpg' })
    await panel.getByRole('button', { name: 'Cancel generation' }).click()
    await expect.poll(() => cancelled).toBe(index + 1)
    await expect(panel).toBeHidden()
    await expect(start).toBeEnabled()
    phase = 'failed'
    await start.click()
    await expect(page.locator('#error')).toContainText('Worker unavailable')
    await expect(panel).toBeHidden()
    await expect(start).toBeEnabled()
  }
})
