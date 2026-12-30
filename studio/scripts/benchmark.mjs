// Time the built browser pipeline. Local weights, one fresh browser profile,
// no network traffic or image uploads. Stop the clock before inspecting the GLB.
import { chromium } from '@playwright/test'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { cpus, totalmem } from 'node:os'
import { preview } from 'vite'
import { inspectGLB } from './inspect-glb.mjs'

const mode = process.env.VITE_QUANT || ''
const stagesQ8 = { '': [], 'q8-all': ['ss', 'shape', 'tex'], q8: ['tex'] }[mode]
if (!stagesQ8) throw new Error('Unknown VITE_QUANT')
const dir =
  mode === 'q8'
    ? 'test-results/rust-q8-texture'
    : mode === 'q8-all'
      ? 'test-results/rust-q8'
      : 'test-results/rust'
await mkdir(dir, { recursive: true })
const server = await preview({ preview: { host: '127.0.0.1', port: 5293, strictPort: true } })
const browser = await chromium.launch({ channel: 'chrome' })
try {
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } })
  const checkpoints = {}
  page.on('response', (response) => {
    const url = new URL(response.url())
    if (response.request().method() === 'GET' && url.pathname.endsWith('.safetensors'))
      checkpoints[url.pathname.split('/').pop()] = Number(response.headers()['content-length'])
  })
  await page.route('**/*', (route) => {
    const url = new URL(route.request().url())
    return url.hostname === '127.0.0.1' ? route.continue() : route.abort()
  })
  page.on('pageerror', (e) => console.error(e))
  page.on('console', (m) => {
    if (m.type() === 'error') console.error(m.text())
  })
  await page.goto('http://127.0.0.1:5293/')
  await page
    .locator('#stats')
    .filter({ hasText: /triangles/ })
    .waitFor()
  if (!(await page.locator('#generate').isEnabled())) throw new Error('WebGPU unavailable')
  if (process.env.STEPS) await page.locator('#steps').fill(process.env.STEPS)
  const config = await page.evaluate(() => {
    const val = (id) => document.getElementById(id).value
    return {
      seed: val('seed'),
      steps: val('steps'),
      maxFaces: Number(val('target')),
      textureSize: document.getElementById('color').checked ? 2048 : 0,
      smooth: true,
      model: 'TRELLIS.2-4B',
      resolution: 512,
    }
  })
  await page.exposeFunction('logStage', (text) => console.log(text))
  const wallStart = performance.now()
  const result = page.evaluate(
    () =>
      new Promise((resolve, reject) => {
        const start = performance.now()
        const stage = document.querySelector('#stage')
        const error = document.querySelector('#error')
        new MutationObserver(() => {
          if (error.textContent) reject(new Error(error.textContent))
        }).observe(error, { childList: true })
        let last = ''
        new MutationObserver(() => {
          if (last !== stage.textContent)
            window.logStage(
              ((performance.now() - start) / 1000).toFixed(2) + ' ' + (last = stage.textContent),
            )
        }).observe(stage, { childList: true })
        window.addEventListener('trellis:complete', (event) => resolve(event.detail), { once: true })
        setTimeout(() => reject(new Error('Generation timed out')), 1800000)
        document.getElementById('generate').click()
      }),
  )
  const { peakStorageBytes, ...times } = await result
  if (
    Object.keys(checkpoints).length !== 7 ||
    ['dino', 'ss', 'ssdec', 'shape', 'shapedec', 'tex', 'texdec'].some(
      (key) => !checkpoints[key + (stagesQ8.includes(key) ? '.q8' : '') + '.safetensors'],
    )
  )
    throw new Error('Unexpected checkpoints ' + JSON.stringify(checkpoints))
  if (
    !peakStorageBytes ||
    !Object.values(checkpoints).every((bytes) => Number.isSafeInteger(bytes) && bytes > 0)
  )
    throw new Error('Missing storage or checkpoint measurements')
  const download = page.waitForEvent('download', { timeout: 60000 })
  await page.locator('#export').click()
  await (await download).saveAs(dir + '/scout.glb')
  const wallSeconds = (performance.now() - wallStart) / 1000
  const stages = {}
  for (const [stage, name] of [
    ['Structure', 'structure'],
    ['Shape', 'shape'],
    ['Texture', 'texture'],
  ]) {
    stages[stage] =
      (times['Loading ' + name + ' decoder'] - times[stage + ' · step 1 of ' + config.steps]) / 1000
  }
  const glb = await readFile(dir + '/scout.glb')
  const json = JSON.parse(glb.toString('utf8', 20, 20 + glb.readUInt32LE(12)))
  const mesh = json.meshes[0].primitives[0]
  const report = {
    chrome: browser.version(),
    processor: cpus()[0].model,
    memoryBytes: totalmem(),
    config,
    checkpoints,
    checkpointBytes: Object.values(checkpoints).reduce((a, b) => a + b, 0),
    peakStorageBytes,
    vertices: json.accessors[mesh.attributes.POSITION].count,
    triangles: json.accessors[mesh.indices].count / 3,
    bytes: glb.length,
    stages,
    samplingSeconds: Object.values(stages).reduce((a, b) => a + b),
    workerSeconds: times.total / 1000,
    repairOverlapsSampling: times['Repairing mesh'] < times['Loading texture decoder'],
    bakeSeconds: (times.total - times['Baking 2048 px PBR maps']) / 1000,
    wallSeconds,
    inspection: inspectGLB(glb),
  }
  console.log(report)
  await writeFile(dir + '/report.json', JSON.stringify({ ...report, milestonesMs: times }, null, 2) + '\n')
  await page.screenshot({ path: dir + '/studio.png' })
} finally {
  await browser.close()
  await server.close()
}
