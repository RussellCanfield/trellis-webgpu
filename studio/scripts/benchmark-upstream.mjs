// Run from studio/ after npm run models. Requires installed Chrome with WebGPU.
//   node scripts/benchmark-upstream.mjs [--probe]
// This tests the published *AOT* C# application on the same machine, with
// the bundled Scout image and the same seven local TRELLIS.2 checkpoints.
// Only the upstream app and small configuration files are fetched. A fresh
// profile can use another 11 GB of temporary disk space for its OPFS cache.
import { inspectGLB } from './inspect-glb.mjs'
import { chromium } from '@playwright/test'
import { createReadStream } from 'node:fs'
import { mkdir, mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises'
import { createServer } from 'node:http'
import { cpus, tmpdir, totalmem } from 'node:os'
import { basename, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = fileURLToPath(new URL('../', import.meta.url))
const output = join(root, 'test-results', 'upstream')
const published = 'https://lostbeard.github.io/SpawnDev.ILGPU.ML/'
const manifest = JSON.parse(await readFile(join(root, 'src/models.json'), 'utf8'))
const filenames = new Map()
const configs = new Map()
const modules = new Map()
const scout = join(root, 'public/scout.png')
let offline = false

async function fetchBytes(url) {
  const response = await fetch(url)
  if (!response.ok) throw new Error(`HTTP ${response.status} loading ${url}`)
  return Buffer.from(await response.arrayBuffer())
}

// Preload assets needed later by GPU initialization or glTF preview. The
// browser is disconnected from all external URLs before it sees Scout.
async function prepare() {
  for (const [name, spec] of Object.entries(manifest)) {
    if (name === 'mask') continue // Scout has transparency
    const path = join(root, 'models', name + '.safetensors')
    const size = (await stat(path)).size
    if (size !== spec.size) throw new Error('Check ' + path + ' with npm run models')
    filenames.set(basename(spec.url), { path, size })
    if (name !== 'dino') {
      const url = spec.url.replace(/\.safetensors$/, '.json')
      configs.set(basename(url), await fetchBytes(url))
    }
  }
  configs.set('pipeline.json', await readFile(join(root, 'trellis/src/pipeline.json')))
  const extras = [
    '_content/SpawnDev.ILGPU/webgpuDispatchPlan.js',
    'js/lib/three/three.module.min.js',
    'js/lib/three/addons/environments/RoomEnvironment.js',
    'js/lib/three/addons/loaders/GLTFLoader.js',
    'js/lib/three/addons/utils/BufferGeometryUtils.js',
  ]
  await Promise.all(
    extras.map(async (path) => {
      modules.set(path, await fetchBytes(published + path))
    }),
  )
  // The loopback server supplies isolation headers in place of the GitHub Pages
  // service worker. Leave the runtime, shaders and inference code unchanged.
  const html = (await fetchBytes(published + 'image-to-3d'))
    .toString()
    .replace(/<script src="blazor-coi-serviceworker[^>]+><\/script>/, '')
  modules.set('image-to-3d', Buffer.from(html))
}

function sendModel(req, res, name) {
  const model = filenames.get(name)
  const config = configs.get(name)
  // No remote mirror discovery. The checkpoints have already been verified
  // by npm run models and the app can only access this local set.
  if (!model && !config) return res.writeHead(404).end()
  const size = model?.size ?? config.length
  const range = req.headers.range?.match(/^bytes=(\d+)-(\d*)$/)
  const start = Number(range?.[1] || 0)
  const end = Math.min(size - 1, Number(range?.[2] || size - 1))
  if (start > end) return res.writeHead(416).end()
  if (range) res.setHeader('Content-Range', `bytes ${start}-${end}/${size}`)
  res.writeHead(range ? 206 : 200, {
    'Accept-Ranges': 'bytes',
    'Content-Length': end - start + 1,
    'Content-Type': config ? 'application/json' : 'application/octet-stream',
  })
  if (req.method === 'HEAD') return res.end()
  if (config) return res.end(config.subarray(start, end + 1))
  const stream = createReadStream(model.path, { start, end, highWaterMark: 1 << 20 })
  res.on('close', () => stream.destroy())
  stream.on('error', (err) => res.destroy(err)).pipe(res)
}

async function serve(req, res) {
  if (!['GET', 'HEAD'].includes(req.method)) return res.writeHead(405).end()
  const path = new URL(req.url, 'http://127.0.0.1').pathname.slice(1)
  res.setHeader('Cross-Origin-Opener-Policy', 'same-origin')
  res.setHeader('Cross-Origin-Embedder-Policy', 'require-corp')
  if (path.startsWith('weights/')) return sendModel(req, res, basename(path))
  if (!offline && !modules.has(path) && /^[a-zA-Z0-9._/-]+$/.test(path)) {
    const response = await fetch(published + path)
    if (!response.ok) return res.writeHead(response.status).end()
    modules.set(path, Buffer.from(await response.arrayBuffer()))
  }
  const data = modules.get(path)
  if (!data) return res.writeHead(404).end()
  const type =
    path === 'image-to-3d'
      ? 'text/html'
      : path.endsWith('.js')
        ? 'application/javascript'
        : path.endsWith('.css')
          ? 'text/css'
          : 'application/octet-stream'
  res.writeHead(200, { 'Content-Type': type, 'Content-Length': data.length })
  res.end(data)
}

async function run(context, base) {
  const logs = []
  await context.route('**/*', (route) => {
    const request = route.request()
    if (request.url().startsWith(base + '/') && ['GET', 'HEAD'].includes(request.method())) {
      return route.continue()
    }
    return route.abort()
  })
  await context.addInitScript(() => {
    const nativeFetch = window.fetch.bind(window)
    window.fetch = (input, options) => {
      const url = new URL(input instanceof Request ? input.url : String(input), location.href)
      if (['models.spawndev.com', 'huggingface.co'].includes(url.hostname)) {
        const local = '/weights/' + url.pathname.split('/').at(-1)
        return nativeFetch(input instanceof Request ? new Request(local, input) : local, options)
      }
      return nativeFetch(input, options)
    }
  })
  const page = context.pages()[0]
  page.on('console', (msg) => {
    const text = msg.text()
    if (/Build:|\[VRAM\]|\[WebGPU\]|\[Text\/Image to 3D\]/.test(text)) {
      console.log(text)
      logs.push(text)
    }
  })
  await page.goto(base + '/image-to-3d', { waitUntil: 'domcontentloaded' })
  const file = page.locator('input[type=file]').first()
  await file.waitFor({ state: 'attached', timeout: 90000 })
  offline = true
  await file.setInputFiles(scout)
  const generate = page.getByRole('button', { name: /Download & Generate|Generate 3D/ })
  await generate.waitFor()
  const settings = await page.locator('.t3d-settings').evaluate((el) => ({
    seed: el.querySelector('input[type=number]').value,
    smooth: el.querySelector('input[type=checkbox]').checked,
    options: Array.from(el.querySelectorAll('select'), (s) => s.value),
  }))
  if (settings.seed !== '42' || !settings.smooth || settings.options.join() !== '512,300000,2048') {
    throw new Error('Upstream defaults changed. Check benchmark settings before comparing.')
  }
  const size = await page.evaluate(async (url) => {
    const response = await fetch(url, { headers: { Range: 'bytes=0-7' } })
    if (response.status !== 206 || (await response.arrayBuffer()).byteLength !== 8) {
      throw new Error('Local checkpoint range request failed')
    }
    return Number(response.headers.get('content-range')?.split('/')[1])
  }, manifest.dino.url)
  if (size !== manifest.dino.size) throw new Error('Unexpected encoder file length')
  console.log('Loaded Scout', settings)
  if (process.argv.includes('--probe')) return
  const start = performance.now()
  await generate.click()
  await page.waitForFunction(
    () =>
      document.querySelector('.error-banner') ||
      document.querySelector('.t3d-result-info')?.textContent.trim(),
    null,
    { timeout: 1800000, polling: 500 },
  )
  const previewSeconds = (performance.now() - start) / 1000
  const result = await page.evaluate(() => ({
    info: document.querySelector('.t3d-result-info')?.textContent.trim(),
    error: document.querySelector('.error-banner')?.textContent.trim(),
    stages: [...document.querySelectorAll('.t3d-stage:not(.running)')].map((row) => ({
      stage: row.querySelector('.t3d-stage-name').textContent,
      seconds: parseFloat(row.querySelector('.t3d-stage-time').textContent),
    })),
  }))
  const report = {
    published,
    chrome: context.browser().version(),
    processor: cpus()[0]?.model,
    memoryBytes: totalmem(),
    config: {
      seed: settings.seed,
      steps: '12',
      model: 'TRELLIS.2-4B',
      resolution: 512,
      maxFaces: 300000,
      textureSize: 2048,
      smooth: settings.smooth,
    },
    info: result.info,
    error: result.error,
    previewSeconds,
    timings: result.stages,
    logs,
  }
  await mkdir(output, { recursive: true })
  const save = () => writeFile(join(output, 'report.json'), JSON.stringify(report, null, 2) + '\n')
  if (result.error) {
    await save()
    throw new Error(result.error)
  }
  const download = page.waitForEvent('download')
  await page.getByRole('button', { name: 'Download .glb', exact: true }).click()
  await (await download).saveAs(join(output, 'scout.glb'))
  report.wallSeconds = (performance.now() - start) / 1000
  const glb = await readFile(join(output, 'scout.glb'))
  const json = JSON.parse(glb.toString('utf8', 20, 20 + glb.readUInt32LE(12)))
  const mesh = json.meshes[0].primitives[0]
  report.vertices = json.accessors[mesh.attributes.POSITION].count
  report.triangles = json.accessors[mesh.indices].count / 3
  report.bytes = glb.length
  report.inspection = inspectGLB(glb)
  report.stages = {}
  // Use the displayed elapsed times, not the host-only values in stage labels.
  for (const [key, name] of [
    ['Structure', 'ss'],
    ['Shape', 'shape'],
    ['Texture', 'tex'],
  ]) {
    report.stages[key] = result.stages.find((s) => s.stage.startsWith(name + ' flow sample'))?.seconds
  }
  const times = Object.values(report.stages)
  if (times.every(Number.isFinite)) {
    report.samplingSeconds = Number(times.reduce((sum, s) => sum + s, 0).toFixed(1))
  }
  await save()
  console.log(report)
  await page.locator('#t3d-canvas').screenshot({ path: join(output, 'upstream.png') })
}

await prepare()
const profile = await mkdtemp(join(tmpdir(), 'trellis-upstream-'))
const server = createServer((req, res) => {
  serve(req, res).catch((err) => {
    console.error(err)
    res.destroy(err)
  })
})
let context
try {
  await new Promise((resolve, reject) => server.once('error', reject).listen(0, '127.0.0.1', resolve))
  context = await chromium.launchPersistentContext(profile, {
    channel: 'chrome',
    headless: true,
    serviceWorkers: 'block',
  })
  await run(context, 'http://127.0.0.1:' + server.address().port)
} finally {
  await context?.close()
  server.close()
  await rm(profile, { recursive: true, force: true })
}
