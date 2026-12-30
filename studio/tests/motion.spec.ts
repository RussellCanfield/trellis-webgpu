import { test, expect } from '@playwright/test'
import { readFile } from 'node:fs/promises'

// Short synthetic SOMA-style hierarchy. The parent Root moves horizontally,
// while Hips carries a full translation despite its rest offset.
function motion() {
  const bones = [
    'Root',
    'Hips',
    'Spine1',
    'Chest',
    'Neck1',
    'Head',
    'LeftArm',
    'LeftForeArm',
    'LeftHand',
    'RightArm',
    'RightForeArm',
    'RightHand',
    'LeftLeg',
    'LeftShin',
    'LeftFoot',
    'RightLeg',
    'RightShin',
    'RightFoot',
  ]
  const parents = [-1, 0, 1, 2, 3, 4, 3, 6, 7, 3, 9, 10, 1, 12, 13, 1, 15, 16]
  const channels = [0, 0, 0, 0, 0, 0, 0, 100, 0, ...Array(51).fill(0)]
  const second = channels.slice()
  second[0] = 10
  second[12 + 4 * 3] = 45
  function joint(i: number): string {
    const x = i >= 6 && i <= 8 ? 25 : i >= 9 && i <= 11 ? -25 : 0
    const y = i === 1 ? 100 : i < 6 && i > 1 ? 15 : i > 11 ? -30 : 0
    const children = bones.map((_, j) => (parents[j] === i ? joint(j) : '')).join('')
    return (
      (i ? 'JOINT ' : 'ROOT ') +
      bones[i] +
      '\n{\nOFFSET ' +
      x +
      ' ' +
      y +
      ' 0\nCHANNELS ' +
      (i < 2 ? '6 Xposition Yposition Zposition ' : '3 ') +
      'Zrotation Yrotation Xrotation\n' +
      children +
      '}\n'
    )
  }
  return [
    'HIERARCHY',
    joint(0) + 'MOTION',
    'Frames: 2',
    'Frame Time: 0.5',
    channels.join(' '),
    second.join(' '),
  ].join('\n')
}

test('use BVH without WebGPU, rebind, preserve on error and export the extra clip', async ({ page }) => {
  await page.addInitScript(() => Object.defineProperty(navigator, 'gpu', { value: undefined }))
  await page.goto('/#rig')
  await expect(page.locator('#rig-status')).toContainText('17 joints', { timeout: 15000 })
  await expect(page.locator('#generate')).toBeDisabled()
  const source = page.locator('#motion-source')
  await source.selectOption('bvh')
  const upload = (text: string) =>
    page
      .locator('#bvh')
      .setInputFiles({ name: 'Reach.bvh', mimeType: 'text/plain', buffer: Buffer.from(text) })
  await upload(motion())
  await expect(page.locator('#motion')).toHaveValue('Motion · Reach')
  await page.locator('#motion').selectOption('')
  await page.locator('#binding').selectOption('rigid')
  await upload('bad data')
  await expect(page.locator('#error')).toContainText('humanoid BVH')
  await expect(page.locator('#clip-count')).toHaveText('6 clips')
  const download = page.waitForEvent('download')
  await page.locator('#export').click()
  const bytes = await readFile(await (await download).path())
  const doc = JSON.parse(bytes.toString('utf8', 20, 20 + bytes.readUInt32LE(12)))
  expect(doc.animations).toHaveLength(6)
  const clip = doc.animations[5]
  expect(clip.name).toBe('Motion · Reach')
  expect(clip.channels).toHaveLength(18)
  const output = (name: string, path: string) => {
    const channel = clip.channels.find(
      (c: { target: { node: number; path: string } }) =>
        c.target.path === path && doc.nodes[c.target.node].name === name,
    )
    const accessor = doc.accessors[clip.samplers[channel.sampler].output]
    const offset =
      28 +
      bytes.readUInt32LE(12) +
      (doc.bufferViews[accessor.bufferView].byteOffset ?? 0) +
      (accessor.byteOffset ?? 0)
    return Array.from({ length: accessor.count * (path === 'translation' ? 3 : 4) }, (_, i) =>
      bytes.readFloatLE(offset + 4 * i),
    )
  }
  const p = output('Hips', 'translation')
  expect(p[3]).toBeGreaterThan(p[0])
  expect(p[1]).toBeCloseTo(doc.nodes.find((n: { name: string }) => n.name === 'Hips').translation[1])
  const arm = output('LeftArm', 'rotation')
  expect(Math.abs(arm.slice(0, 4).reduce((v, x, i) => v + x * arm[i + 4], 0))).toBeCloseTo(
    Math.cos(Math.PI / 8),
  )
  await page.locator('#remove-motion').click()
  await expect(page.locator('#clip-count')).toHaveText('5 clips')
})

test('import a saved UniMate clip unchanged without generation controls', async ({ page }) => {
  await page.goto('/#rig')
  await expect(page.locator('#rig-status')).toContainText('17 joints', { timeout: 15000 })
  await page.locator('#motion-source').selectOption('bvh')
  // Give a Studio-format rig a repeating arm swing and steady forward travel.
  const text = await page.evaluate(async () => {
    const path = '/src/rig.ts'
    const { names, parents } = (await import(path)) as typeof import('../src/rig')
    function joint(i: number): string {
      const x = i >= 5 && i <= 7 ? 1 : i >= 8 && i <= 10 ? -1 : 0
      const y = i === 0 ? 3 : i <= 4 ? 1 : i >= 11 ? -1 : 0
      const channels = i ? '3' : '6 Xposition Yposition Zposition'
      return [
        (i ? 'JOINT ' : 'ROOT ') + names[i],
        '{',
        'OFFSET ' + x + ' ' + y + ' 0',
        'CHANNELS ' + channels + ' Zrotation Xrotation Yrotation',
        ...parents.flatMap((p, k) => (p === i ? [joint(k)] : [])),
        '}',
      ].join('\n')
    }
    const frames = Array.from({ length: 60 }, (_, i) => {
      const row = Array(54).fill(0)
      row[2] = i / 10
      row[18] = 35 * Math.sin((i * 2 * Math.PI) / 24)
      return row.join(' ')
    })
    return ['HIERARCHY', joint(0), 'MOTION', 'Frames: 60', 'Frame Time: 0.03333333333333333', ...frames].join(
      '\n',
    )
  })
  const choose = (data: string) =>
    page
      .locator('#bvh')
      .setInputFiles({ name: 'Swing.bvh', mimeType: 'text/plain', buffer: Buffer.from(data) })
  await choose(text)
  await expect(page.getByLabel('Loop', { exact: true })).toBeHidden()
  await expect(page.locator('#motion')).toHaveValue('Motion · Swing')
  const download = page.waitForEvent('download')
  await page.locator('#save-bvh').click()
  expect(await readFile(await (await download).path(), 'utf8')).toBe(text)
})

test('MotionPersona imports absolute pelvis travel and inherits collar rotation', async ({ page }) => {
  await page.goto('/#rig')
  await expect(page.locator('#rig-status')).toContainText('17 joints', { timeout: 15000 })
  const sample = await page.evaluate(async () => {
    const path = '/src/motion.ts'
    const { prepareTake } = (await import(path)) as typeof import('../src/motion')
    const threePath = '/node_modules/three/build/three.module.js'
    const { Vector3 } = (await import(threePath)) as typeof import('three')
    const bones = [
      'pelvis',
      'spine1',
      'spine2',
      'spine3',
      'neck',
      'head',
      'left_collar',
      'left_shoulder',
      'left_elbow',
      'left_wrist',
      'right_collar',
      'right_shoulder',
      'right_elbow',
      'right_wrist',
      'left_hip',
      'left_knee',
      'left_ankle',
      'left_foot',
      'right_hip',
      'right_knee',
      'right_ankle',
      'right_foot',
    ]
    const parents = [-1, 0, 1, 2, 3, 4, 3, 6, 7, 8, 3, 10, 11, 12, 0, 14, 15, 16, 0, 18, 19, 20]
    const positions = bones.map(() => new Vector3())
    function joint(i: number): string {
      const offset = new Vector3(
        i >= 6 && i < 14 ? (i < 10 ? 10 : -10) : 0,
        !i ? 100 : i < 6 ? 10 : i >= 14 ? -30 : 0,
        0,
      )
      positions[i].copy(offset)
      if (i) positions[i].add(positions[parents[i]])
      const children = parents.flatMap((p, k) => (p === i ? [joint(k)] : []))
      return [
        (i ? 'JOINT ' : 'ROOT ') + bones[i],
        '{',
        'OFFSET ' + offset.toArray().join(' '),
        'CHANNELS ' + (i ? '3 ' : '6 Xposition Yposition Zposition ') + 'Xrotation Yrotation Zrotation',
        ...children,
        '}',
      ].join('\n')
    }
    const row = [0, 100, 0, ...Array(3 * bones.length).fill(0)]
    const next = row.slice()
    next[2] = 20
    next[3 + 6 * 3 + 2] = 45
    const text = [
      'HIERARCHY',
      joint(0),
      'MOTION',
      'Frames: 2',
      'Frame Time: 0.033334',
      row.join(' '),
      next.join(' '),
    ].join('\n')
    const rig = [0, 1, 3, 4, 5, 7, 8, 9, 11, 12, 13, 14, 15, 16, 18, 19, 20].map((i) => positions[i])
    const clip = prepareTake(text, 'test').source(rig)
    return {
      hip: Array.from(clip.tracks[0].values),
      arm: clip.tracks.find((t) => t.name === 'LeftArm.quaternion')!.values[6],
    }
  })
  expect(sample.hip).toEqual([0, 100, 0, 0, 100, 20])
  expect(sample.arm).toBeCloseTo(Math.sin(Math.PI / 8))
})
