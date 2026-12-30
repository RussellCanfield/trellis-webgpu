import { test, expect } from '@playwright/test'
import { Euler, Quaternion, Vector3 } from 'three'
import { readFile } from 'node:fs/promises'

for (const prompt of [
  'Run',
  'Backflip',
  'dance with a spin',
  'A person raises a sword high with their right hand, then swings it down hard in a single powerful diagonal slash.',
])
  test('loop and export UniMate on Scout · ' + prompt, async ({ page }, info) => {
    test.skip(!process.env.TRELLIS_MOTION_E2E, 'Requires npm run models:motion and the local motion server')
    test.setTimeout(960000)
    const url = new URL(process.env.TRELLIS_MOTION_E2E!)
    if (url.hostname !== '127.0.0.1') throw Error('Use a local studio')
    const flip = prompt === 'Backflip'
    const dance = prompt === 'dance with a spin'
    const attack = !flip && !dance && prompt !== 'Run'
    let requests = 0
    page.on('request', (r) => {
      if (r.url().endsWith('/api/v1/jobs')) requests++
    })
    await page.goto(url.origin + '/#rig')
    await expect(page.locator('#rig-status')).toContainText('17 joints', { timeout: 15000 })
    await page.locator('#motion-source').selectOption('unimate')
    const denied = await page.request.post(url.origin + '/api/v1/jobs', {
      headers: { Origin: 'https://example.org' },
      data: { provider: 'unimate', prompt },
    })
    expect(denied.status()).toBe(403)
    const bad = await page.request.post(url.origin + '/api/v1/jobs', {
      headers: { Origin: url.origin },
      data: { provider: 'unimate', prompt, joints: [] },
    })
    expect(bad.status()).toBe(400)
    const loop = page.getByLabel('Loop', { exact: true })
    await expect(loop).not.toBeChecked()
    await loop.check()
    await page.locator('#prompt').fill(prompt)
    const response = page.waitForResponse('**/api/v1/jobs', { timeout: 920000 })
    const start = Date.now()
    await page.locator('#make-motion').click()
    const result = await response
    expect(result.ok(), (await result.text()).slice(0, 150)).toBe(true)
    expect(Object.keys(result.request().postDataJSON()).sort()).toEqual([
      'joints',
      'loop',
      'prompt',
      'provider',
      'seed',
    ])
    const { id } = await result.json()
    await expect(page.locator('#motion')).toHaveValue('Loop · ' + prompt.slice(0, 48), { timeout: 920000 })
    console.log('Through preview', Date.now() - start, 'ms')
    const bvh = page.waitForEvent('download')
    await page.locator('#save-bvh').click()
    const take = info.outputPath('take.bvh')
    await (await bvh).saveAs(take)
    const rows = (await readFile(take, 'utf8')).trim().split('Frame Time:')[1].split('\n').slice(1)
    expect(result.request().postDataJSON().loop).toBe(true)
    expect(await readFile(take)).toEqual(
      await (await page.request.get(url.origin + '/api/v1/jobs/' + id + '/result')).body(),
    )
    if (!flip) expect(rows.length).toBe(60)
    expect(rows[0]).toBe(rows.at(-1))
    expect(new Set(rows).size).toBe(rows.length - 1)
    await page.locator('#play').click()
    await page.screenshot({ path: info.outputPath('preview.png') })
    const download = page.waitForEvent('download')
    await page.locator('#export').click()
    const path = info.outputPath('Scout-UniMate.glb')
    await (await download).saveAs(path)
    const bytes = await readFile(path)
    const doc = JSON.parse(bytes.toString('utf8', 20, 20 + bytes.readUInt32LE(12)))
    expect(doc.animations).toHaveLength(6)
    expect(doc.images).toHaveLength(2)
    const clip = doc.animations[5]
    expect(clip.channels).toHaveLength(18)
    expect(clip.name).toMatch(/^Loop · /)
    for (const s of clip.samplers) {
      expect(doc.accessors[s.input].count).toBe(rows.length)
      const a = doc.accessors[s.output]
      const size = a.type === 'VEC4' ? 16 : 12
      const offset =
        28 + bytes.readUInt32LE(12) + (doc.bufferViews[a.bufferView].byteOffset ?? 0) + (a.byteOffset ?? 0)
      const last = offset + (a.count - 1) * size
      expect(bytes.subarray(offset, offset + size).equals(bytes.subarray(last, last + size))).toBe(true)
    }
    // Changing the generation setting must leave the current preview/export alone.
    await loop.uncheck()
    await expect(page.locator('#motion')).toHaveValue('Loop · ' + prompt.slice(0, 48), { timeout: 920000 })
    await expect(page.locator('#play')).toHaveText('Play')
    expect(requests).toBe(1)

    const plain = page.waitForResponse('**/api/v1/jobs', { timeout: 920000 })
    await page.locator('#make-motion').click()
    const reference = await plain
    expect(reference.ok()).toBe(true)
    expect(reference.request().postDataJSON().loop).toBeUndefined()
    await expect(page.locator('#motion')).toHaveValue('Motion · ' + prompt.slice(0, 48), { timeout: 920000 })
    const original = (
      await (
        await page.request.get(url.origin + '/api/v1/jobs/' + (await reference.json()).id + '/result')
      ).text()
    )
      .trim()
      .split('Frame Time:')[1]
      .split('\n')
      .slice(1)
    if (dance) {
      // A leaning spin can look like a partial flip in projected hip pitch.
      // Both paths must return ordinary takes without a takeoff extension.
      expect(original).toHaveLength(60)
      for (const take of [rows, original]) {
        const values = take.map((line) => line.split(' ').map(Number))
        expect(values.every((frame) => frame.length === 54 && frame.every(Number.isFinite))).toBe(true)
        expect(new Set(take.map((line) => line.split(' ').slice(3).join(' '))).size).toBeGreaterThan(50)
      }
      expect(requests).toBe(2)
      return
    }
    if (flip) {
      // Equal endpoints alone also pass for a half-flip played in reverse.
      for (const lines of [rows, original]) {
        const pitch = lines.map((line) => {
          const [z, x, y] = line
            .split(' ')
            .slice(3, 6)
            .map((v) => (Number(v) * Math.PI) / 180)
          const up = new Vector3(0, 1, 0).applyEuler(new Euler(x, y, z, 'ZXY'))
          return Math.atan2(up.z, up.y)
        })
        const turns = pitch.slice(1).map((a, i) => Math.atan2(Math.sin(a - pitch[i]), Math.cos(a - pitch[i])))
        expect(Math.abs(pitch[0])).toBeLessThan(0.5)
        expect(Math.abs(pitch.at(-1)!)).toBeLessThan(0.5)
        expect(Math.max(...turns.map(Math.abs))).toBeLessThan(0.6)
        expect(turns.reduce((a, b) => a + b, 0)).toBeCloseTo(-2 * Math.PI, 2)
      }
      expect(requests).toBe(2)
      return
    }
    const pose = (line: string) => line.split(' ').slice(3)
    // Check every change in angular velocity, including both edges of the
    // in-betweened region. Equal endpoint poses alone missed a hitch at key 55.
    for (const sampler of clip.samplers) {
      const a = doc.accessors[sampler.output]
      if (a.type !== 'VEC4') continue
      const start =
        28 + bytes.readUInt32LE(12) + (doc.bufferViews[a.bufferView].byteOffset ?? 0) + (a.byteOffset ?? 0)
      const q = Array.from({ length: a.count - 1 }, (_, i) =>
        new Quaternion()
          .fromArray(Array.from({ length: 4 }, (_, j) => bytes.readFloatLE(start + 16 * i + 4 * j)))
          .normalize(),
      )
      const step = q.map((v, i) => q[(i + 1) % q.length].clone().multiply(v.clone().invert()))
      const change = step.map((v, i) => (v.angleTo(step[(i + 1) % step.length]) * 180) / Math.PI)
      // Preserve the strike's fast angular acceleration. Bound only the
      // recovery and its joins for the attack, and the full stride for Run.
      const measured = attack ? change.filter((_, i) => i <= 8 || i >= 50) : change
      expect(Math.max(...measured)).toBeLessThan(15)
    }
    if (attack) {
      for (let i = 8; i <= 51; i++) {
        const before = pose(original[i]).map(Number)
        const after = pose(rows[i]).map(Number)
        expect(Math.max(...before.map((v, j) => Math.abs(v - after[j])))).toBeLessThan(0.001)
      }
      expect(requests).toBe(2)
      return
    }
    // Both feet must still alternate through a substantial stride.
    const stride = rows.map((row) => {
      const values = row.split(' ').map(Number)
      return values[4 + 3 * 11] - values[4 + 3 * 14]
    })
    expect(Math.max(...stride) - Math.min(...stride)).toBeGreaterThan(60)
    expect(pose(rows[30])).not.toEqual(pose(original[30]))
    expect(requests).toBe(2)
  })
