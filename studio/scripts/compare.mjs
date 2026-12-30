// The meshes have different UV charts. Compare visible material values
// from the same six cameras instead of subtracting the two atlases.
import { chromium } from '@playwright/test'
import assert from 'node:assert/strict'
import { readFile, writeFile } from 'node:fs/promises'

const textureOnly = process.env.VITE_QUANT !== 'q8-all'
const dir = textureOnly ? 'test-results/rust-q8-texture' : 'test-results/rust-q8'
const baseline = JSON.parse(await readFile('test-results/rust/report.json'))
const candidate = JSON.parse(await readFile(dir + '/report.json'))
assert.deepEqual(candidate.config, baseline.config, 'Use identical generation settings for both models')
// Use software rasterization so the comparison does not need a free GPU.
const browser = await chromium.launch({ channel: 'chrome', args: ['--use-angle=swiftshader'] })
try {
  const page = await browser.newPage()
  const files = new Map([
    ['/dense.glb', 'test-results/rust/scout.glb'],
    ['/q8.glb', dir + '/scout.glb'],
    ...[
      'build/three.module.js',
      'build/three.core.js',
      'examples/jsm/loaders/GLTFLoader.js',
      'examples/jsm/utils/BufferGeometryUtils.js',
      'examples/jsm/utils/SkeletonUtils.js',
    ].map((path) => ['/' + path, 'node_modules/three/' + path]),
  ])
  await page.route('**/*', (route) => {
    const path = new URL(route.request().url()).pathname
    if (path === '/')
      return route.fulfill({
        contentType: 'text/html',
        body: '<script type="importmap">{"imports":{"three":"/build/three.module.js"}}</script>',
      })
    return files.has(path) ? route.fulfill({ path: files.get(path) }) : route.abort()
  })
  await page.goto('http://localhost/')
  const { metrics, preview } = await page.evaluate(
    async (label) => {
      const T = await import('three')
      const { GLTFLoader } = await import('/examples/jsm/loaders/GLTFLoader.js')
      const loader = new GLTFLoader()
      const size = 512
      const renderer = new T.WebGLRenderer({ alpha: true })
      renderer.setSize(size, size)
      renderer.outputColorSpace = T.LinearSRGBColorSpace
      const gl = renderer.getContext()
      const camera = new T.OrthographicCamera(-0.55, 0.55, 0.55, -0.55, 0.1, 6)
      const scene = new T.Scene()
      const models = await Promise.all(
        ['/dense.glb', '/q8.glb'].map(async (path) => {
          const { scene } = await loader.loadAsync(path)
          const mesh = scene.getObjectByProperty('isMesh', true)
          const maps = [mesh.material.map, mesh.material.metalnessMap]
          // Sample encoded sRGB and linear material bytes directly, with no lighting.
          for (const map of maps) map.colorSpace = T.NoColorSpace
          mesh.material = new T.MeshBasicMaterial({ side: T.DoubleSide })
          return { mesh, maps }
        }),
      )
      // Compare geometry attributes and topology before any rendering. UV
      // coordinates must match as well to isolate changes to the two maps.
      const [ref, test] = models.map(({ mesh }) => mesh.geometry)
      const sameMesh = ['position', 'normal', 'uv', 'index'].every((key) => {
        const data = (g) => (key === 'index' ? g.index : g.attributes[key]).array
        const a = data(ref),
          b = data(test)
        return (
          a.constructor === b.constructor && a.length === b.length && a.every((v, i) => Object.is(v, b[i]))
        )
      })
      const sheet = document.createElement('canvas')
      sheet.width = 1200
      sheet.height = 870
      const ctx = sheet.getContext('2d')
      ctx.fillStyle = '#eff2f6'
      ctx.fillRect(0, 0, sheet.width, sheet.height)
      ctx.fillStyle = '#172940'
      ctx.font = 'bold 22px system-ui'
      ctx.fillText('Original weights', 30, 37)
      ctx.fillText(label, 30, 467)
      const directions = [
        [0, 0, 1],
        [1, 0, 0],
        [-1, 0, 0],
        [0, 0, -1],
        [0, 1, 0],
        [0, -1, 0],
      ]
      // Scout-specific regression check. Inspect a central 128 x 80 patch
      // on the rear helmet, above the collar. readPixels starts at the bottom.
      function rearHelmet(pixels) {
        let dark = 0,
          covered = 0
        for (let y = 350; y < 430; y++)
          for (let x = 192; x < 320; x++) {
            const p = (y * size + x) * 4
            if (!pixels[p + 3]) continue
            covered++
            if (Math.max(pixels[p], pixels[p + 1], pixels[p + 2]) < 50) dark++
          }
        return { covered, dark }
      }
      let helmet
      let overlap = 0,
        union = 0,
        rgb = 0,
        roughness = 0,
        metallic = 0
      for (const [view, dir] of directions.entries()) {
        camera.position.set(...dir).multiplyScalar(2)
        camera.up.set(0, dir[1] ? 0 : 1, -dir[1])
        camera.lookAt(0, 0, 0)
        const [[a, ma], [b, mb]] = models.map(({ mesh, maps }, row) => {
          scene.clear()
          scene.add(mesh)
          return maps.map((map, i) => {
            mesh.material.map = map
            renderer.render(scene, camera)
            const pixels = new Uint8Array(size * size * 4)
            gl.readPixels(0, 0, size, size, gl.RGBA, gl.UNSIGNED_BYTE, pixels)
            if (i === 0 && view < 3) ctx.drawImage(renderer.domElement, 400 * view, 40 + row * 430, 400, 400)
            return pixels
          })
        })
        if (dir[0] === -1) helmet = { original: rearHelmet(a), candidate: rearHelmet(b) }
        for (let i = 0; i < a.length; i += 4) {
          if (a[i + 3] || b[i + 3]) union++
          if (!a[i + 3] || !b[i + 3]) continue
          overlap++
          for (let j = 0; j < 3; j++) rgb += Math.abs(a[i + j] - b[i + j])
          roughness += Math.abs(ma[i + 1] - mb[i + 1])
          metallic += Math.abs(ma[i + 2] - mb[i + 2])
        }
      }
      if (!overlap || gl.getError() !== gl.NO_ERROR) throw new Error('Render comparison failed')
      return {
        metrics: {
          size,
          views: directions.length,
          sameMesh,
          rearHelmet: helmet,
          overlap,
          union,
          silhouetteIoU: overlap / union,
          meanAbsoluteError255: {
            baseColor: rgb / (overlap * 3),
            roughness: roughness / overlap,
            metallic: metallic / overlap,
          },
        },
        preview: sheet.toDataURL('image/png').split(',')[1],
      }
    },
    textureOnly ? 'Q8 texture only' : 'Q8 weights',
  )
  console.log(metrics)
  await writeFile(dir + '/comparison.json', JSON.stringify(metrics, null, 2) + '\n')
  await writeFile(dir + '/comparison.png', Buffer.from(preview, 'base64'))
  if (textureOnly) {
    assert(metrics.sameMesh, 'Texture-only quantization changed mesh data or UVs')
    if (baseline.config.seed === '42' && baseline.config.steps === '12') {
      const { original, candidate } = metrics.rearHelmet
      assert.equal(original.covered, 128 * 80, 'Scout helmet is outside the expected frame')
      assert.equal(original.dark, 0, 'Unexpected dark area on the reference helmet')
      assert(candidate.dark <= original.dark + 0.01 * original.covered, 'Dark panel on rear of Scout helmet')
      for (const [map, error] of Object.entries(metrics.meanAbsoluteError255))
        assert(error < 5, 'Visible material drift on Scout: ' + map + ' error was ' + error)
    }
  }
} finally {
  await browser.close()
}
