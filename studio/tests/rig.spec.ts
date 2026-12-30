import { expect, test } from '@playwright/test'
import { readFile } from 'node:fs/promises'

test('rig Scout locally, edit and export animated GLB with PBR', async ({ page }, info) => {
  const requests: string[] = [],
    errors: string[] = []
  page.on('request', (r) => {
    if (/safetensors|\.onnx/.test(r.url())) requests.push(r.url())
  })
  page.on('pageerror', (e) => errors.push(e.message))
  page.on('console', (m) => {
    if (['error', 'warning'].includes(m.type())) console.log(m.text().slice(0, 250))
  })
  await page.setViewportSize({ width: 1440, height: 900 })
  await page.goto('/')
  await expect(page.locator('#stats')).toContainText('triangles')
  await page.locator('#rig-tab').click()
  await expect(page.locator('#rig-status')).toContainText('17 joints', { timeout: 15000 })
  await page.screenshot({ path: info.outputPath('rest.png') })
  const joint = page.locator('#joint')
  await joint.selectOption('5')
  const x = page.locator('#joint-x')
  const initial = await x.inputValue()
  // Find the selected blue shoulder in the overlay, then drag on the canvas.
  const marker = await page.locator('#bones').evaluate((c: HTMLCanvasElement) => {
    const ctx = c.getContext('2d')!
    const data = ctx.getImageData(0, 0, c.width, c.height).data
    const bounds = c.getBoundingClientRect()
    for (let i = 0; i < data.length; i += 4) {
      if (data[i] === 55 && data[i + 1] === 92 && data[i + 2] === 245 && data[i + 3] === 255)
        return {
          x: bounds.left + (((i / 4) % c.width) * bounds.width) / c.width,
          y: bounds.top + (Math.floor(i / 4 / c.width) * bounds.height) / c.height,
        }
    }
    throw Error('No active shoulder marker')
  })
  await page.mouse.move(marker.x, marker.y)
  await page.mouse.down()
  await page.mouse.move(marker.x + 15, marker.y + 5)
  await page.mouse.up()
  await expect(x).not.toHaveValue(initial)
  await page.locator('#undo').click()
  await expect(x).toHaveValue(initial)
  await x.fill('20')
  await x.press('Enter')
  await joint.selectOption('8')
  await expect(x).toHaveValue('-20')
  await page.locator('#undo').click()
  await joint.selectOption('5')
  await expect(x).toHaveValue(initial)
  await page.locator('#motion').selectOption('Wave')
  await page.locator('#play').click()
  await page.screenshot({ path: info.outputPath('wave.png') })
  await page.locator('#motion').selectOption('Walk')
  await page.locator('#play').click()
  await page.screenshot({ path: info.outputPath('walk.png') })
  const download = page.waitForEvent('download', { timeout: 20000 })
  await page.locator('#export').click()
  const file = await download
  const path = info.outputPath('Scout-rigged.glb')
  await file.saveAs(path)
  const bytes = await readFile(path)
  const doc = JSON.parse(bytes.toString('utf8', 20, 20 + bytes.readUInt32LE(12)))
  expect(doc.skins[0].joints).toHaveLength(17)
  expect(doc.images).toHaveLength(2)
  expect(doc.animations.map((a: { name: string }) => a.name)).toEqual(['Idle', 'Walk', 'Run', 'Jump', 'Wave'])
  await page.route('**/animated.glb', (route) => route.fulfill({ path }))
  const result = await page.evaluate(async () => {
    const loaderPath = '/node_modules/three/examples/jsm/loaders/GLTFLoader.js'
    const { GLTFLoader } = await import(loaderPath)
    const { scene, animations } = await new GLTFLoader().loadAsync('/animated.glb')
    const mesh = scene.getObjectByProperty('isSkinnedMesh', true)
    const a = mesh.geometry.attributes
    let error = 0
    for (let i = 0; i < a.position.count; i++) {
      let total = 0
      for (let k = 0; k < 4; k++) {
        const w = a.skinWeight.getComponent(i, k)
        if (w < 0 || a.skinIndex.getComponent(i, k) >= 17) throw Error('invalid skin')
        total += w
      }
      error = Math.max(error, Math.abs(total - 1))
    }
    const threePath = '/node_modules/three/build/three.module.js'
    const T = await import(threePath)
    const mixer = new T.AnimationMixer(scene)
    const hand = scene.getObjectByName('RightHand')
    const pos = () => hand.getWorldPosition(new T.Vector3())
    const rest = pos()
    for (const clip of animations) {
      for (const track of clip.tracks) {
        const n = track.getValueSize()
        if (
          !track.values.every(Number.isFinite) ||
          track.values
            .slice(0, n)
            .some((v: number, i: number) => Math.abs(v - track.values[track.values.length - n + i]) > 1e-5)
        )
          throw Error('Invalid clip or discontinuous loop: ' + clip.name)
      }
    }
    const action = mixer.clipAction(animations.find((a: { name: string }) => a.name === 'Wave')).play()
    mixer.update(0.25)
    const travel = pos().distanceTo(rest)
    action.stop()
    return { error, travel, vertices: a.position.count }
  })
  expect(result.error).toBeLessThan(1e-5)
  expect(result.travel).toBeGreaterThan(0.15)
  expect(result.vertices).toBe(182011)
  await page.setViewportSize({ width: 390, height: 844 })
  await page.locator('#motion').selectOption('')
  await page.screenshot({ path: info.outputPath('mobile.png'), fullPage: true })
  await page.locator('#glb').setInputFiles('public/scout.glb')
  await expect(page.locator('#badge')).toHaveText('Imported', { timeout: 15000 })
  await expect(page.locator('#rig-status')).toContainText('17 joints', { timeout: 15000 })
  await page.locator('#binding').selectOption('rigid')
  await page.locator('#create-tab').click()
  await expect(page.locator('#export')).toHaveText('Export GLB')
  expect(requests).toEqual([])
  expect(errors).toEqual([])
})
