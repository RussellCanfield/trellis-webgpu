import * as T from 'three'
import init, { bind_humanoid, fit_humanoid } from '../trellis/pkg/trellis'
import type { Motion } from './motion'
import type { Asset } from './geometry'

export const names = [
  'Hips',
  'Spine',
  'Chest',
  'Neck',
  'Head',
  'LeftArm',
  'LeftForeArm',
  'LeftHand',
  'RightArm',
  'RightForeArm',
  'RightHand',
  'LeftUpLeg',
  'LeftLeg',
  'LeftFoot',
  'RightUpLeg',
  'RightLeg',
  'RightFoot',
]
export const parents = [-1, 0, 1, 2, 3, 2, 5, 6, 2, 8, 9, 0, 11, 12, 0, 14, 15]

export function facing(asset: Asset) {
  asset.geometry.computeBoundingBox()
  const size = asset.geometry.boundingBox!.getSize(new T.Vector3())
  return size.x < size.z ? -90 : 0
}

// Every joint is stored in model space with identity rest orientation.
// Rebuild parent-relative translations when a marker moves, leaving other
// markers in place. Three needs inverse binds before applying viewer transforms.
function skeleton(g: T.BufferGeometry, material: Asset['material'], joints: T.Vector3[]) {
  const skin = new T.SkinnedMesh(g, material)
  const bones = names.map((name) => Object.assign(new T.Bone(), { name }))
  bones.forEach((b, i) => {
    const parent = parents[i]
    b.position.copy(joints[i])
    if (parent >= 0) b.position.sub(joints[parent])
    ;(parent < 0 ? skin : bones[parent]).add(b)
  })
  skin.updateMatrixWorld(true)
  skin.bind(new T.Skeleton(bones))
  skin.frustumCulled = false
  return skin
}

// Local rotations are relative to the authored pose. A T-pose needs a
// larger rest adjustment than a character whose hands are already down.
function motions(p: T.Vector3[], height: number, mesh: T.SkinnedMesh) {
  // Sample the actual soles once, including thick boots. For each keyframe
  // compensate for the lowest skinned point, preserving intentional airtime.
  const sole = new Map<number, number>()
  const attr = mesh.geometry.getAttribute('position')
  for (let i = 0; i < attr.count; i++) {
    if (attr.getY(i) > height * 0.12) continue
    const key = Math.floor((attr.getX(i) * 40) / height) * 512 + Math.floor((attr.getZ(i) * 40) / height)
    const prev = sole.get(key)
    if (prev === undefined || attr.getY(i) < attr.getY(prev)) sole.set(key, i)
  }
  const sample = new T.Vector3()
  const mixer = new T.AnimationMixer(mesh)
  function ground(animation: T.AnimationClip) {
    const root = animation.tracks.find((t) => t.name === 'Hips.position')!
    const action = mixer.clipAction(animation).play()
    const floor: number[] = []
    for (const t of root.times) {
      mixer.setTime(t)
      mesh.updateMatrixWorld(true)
      let low = Infinity
      for (const index of sole.values()) low = Math.min(low, mesh.getVertexPosition(index, sample).y)
      floor.push(Number.isFinite(low) ? low : 0)
    }
    action.stop()
    mixer.uncacheClip(animation)
    mesh.updateMatrixWorld(true)
    for (let i = 0; i < floor.length; i++) {
      const phase = ((i % 32) * Math.PI) / 16
      const air =
        animation.name === 'Jump'
          ? 0.14 * Math.max(0, -Math.cos(phase)) ** 2
          : animation.name === 'Run'
            ? 0.025 * Math.sin(phase) ** 4
            : 0
      root.values[i * 3 + 1] += height * air - floor[i]
    }
  }
  function clip(name: string, duration: number) {
    const times = Array.from({ length: 33 }, (_, i) => (i * duration) / 32)
    const tracks: T.KeyframeTrack[] = []
    const wave = name === 'Wave',
      walk = name === 'Walk',
      run = name === 'Run',
      jump = name === 'Jump'
    const gait = walk || run
    const phase = (i: number) => ((i % 32) * Math.PI) / 16
    const lift = (i: number) => Math.max(0, Math.sin(phase(i) - Math.PI / 2))
    function rotation(id: number, angles: (t: number, i: number) => [number, number, number]) {
      const data = times.flatMap((_, i) =>
        new T.Quaternion().setFromEuler(new T.Euler(...angles(phase(i), i))).toArray(),
      )
      tracks.push(new T.QuaternionKeyframeTrack(names[id] + '.quaternion', times, data))
    }
    rotation(1, (t) => [run ? 0.18 : 0.018 * Math.sin(t), gait ? 0.09 * Math.sin(t) : 0, 0])
    rotation(4, (t) => [0.02 * Math.sin(t), gait ? 0 : 0.085 * Math.sin(t), 0])
    for (const side of [1, -1]) {
      const arm = side === 1 ? 5 : 8,
        leg = side === 1 ? 11 : 14
      const d = p[arm + 1].clone().sub(p[arm])
      const hang = Math.atan2(d.x, -d.y)
      const raise = wave && side === -1
      rotation(arm, (t, i) => [
        gait ? side * (run ? 0.65 : 0.32) * Math.sin(t) : 0,
        0,
        (raise ? side * 1.5 : side * (jump ? 0.24 + 0.9 * lift(i) : 0.21 + Math.sin(t) * 0.025)) - hang,
      ])
      rotation(arm + 1, (t) => [
        raise ? -0.18 : run ? -1.05 : gait ? -0.36 : -0.09,
        0,
        raise ? side * (1.16 + 0.29 * Math.sin(t * 2)) : 0,
      ])
      if (raise) rotation(arm + 2, (t) => [0, 0, side * 0.24 * Math.sin(t * 2)])
      const bend = (t: number) => Math.max(0, -side * Math.cos(t))
      rotation(leg, (t, i) => [
        gait
          ? -side * Math.sin(t) * (run ? 0.72 : 0.39) - bend(t) * (run ? 0.6 : 0.3)
          : jump
            ? -0.54 * lift(i)
            : 0,
        0,
        0,
      ])
      rotation(leg + 1, (t, i) => [gait ? (run ? 1.25 : 0.64) * bend(t) : jump ? 1.03 * lift(i) : 0, 0, 0])
      rotation(leg + 2, (t, i) => [
        gait ? side * Math.sin(t) * (run ? 0.44 : 0.32) - 0.24 * bend(t) : jump ? -0.42 * lift(i) : 0,
        0,
        0,
      ])
    }
    tracks.push(
      new T.VectorKeyframeTrack(
        'Hips.position',
        times,
        times.flatMap((_, i) => {
          const t = phase(i)
          return [p[0].x + (gait ? 0.015 * height * Math.cos(t) : 0), p[0].y, p[0].z]
        }),
      ),
    )
    const animation = new T.AnimationClip(name, duration, tracks)
    ground(animation)
    return animation
  }
  return [clip('Idle', 3), clip('Walk', 1.15), clip('Run', 0.72), clip('Jump', 1.45), clip('Wave', 2)]
}

export class CharacterRig {
  readonly geometry: T.BufferGeometry
  readonly joints: T.Vector3[]
  readonly height: number
  readonly vertices: Float32Array
  readonly indices: Uint32Array
  mesh!: T.SkinnedMesh
  clips!: T.AnimationClip[]
  mixer!: T.AnimationMixer
  extra?: Motion

  setMotion(source?: Motion) {
    const next = source?.(this.joints)
    if (this.extra) this.mixer.uncacheClip(this.clips.pop()!)
    this.extra = source
    if (next) this.clips.push(next)
    return next
  }

  static async create(asset: Asset, yaw: number, rigid: boolean) {
    await init()
    return new CharacterRig(asset, yaw, rigid)
  }
  private constructor(
    readonly source: Asset,
    yaw: number,
    rigid: boolean,
  ) {
    const geometry = source.geometry
    if (geometry.getAttribute('position').count > 2_000_000)
      throw Error('Choose a mesh under two million vertices.')
    this.geometry = geometry.clone().rotateY((yaw * Math.PI) / 180)
    this.geometry.computeBoundingBox()
    const box = this.geometry.boundingBox!
    const center = box.getCenter(new T.Vector3())
    this.height = box.max.y - box.min.y
    if (!(this.height > 1e-7)) throw Error('Choose an upright character with a nonzero height.')
    this.geometry.translate(-center.x, -box.min.y, -center.z)
    this.vertices = Float32Array.from(this.geometry.getAttribute('position').array, (n) => n / this.height)
    this.indices = Uint32Array.from(this.geometry.index!.array)
    const fit = fit_humanoid(this.vertices, this.indices)
    this.joints = names.map((_, i) => new T.Vector3().fromArray(fit, i * 3).multiplyScalar(this.height))
    this.bind(rigid)
  }

  bind(rigid: boolean) {
    const points = new Float32Array(this.joints.flatMap((j) => j.toArray().map((v) => v / this.height)))
    const bound = bind_humanoid(this.vertices, this.indices, points, rigid)
    const indices = new Uint16Array(bound.length / 2),
      weights = new Float32Array(indices.length)
    for (let i = 0; i < indices.length; i++) {
      const src = i + 4 * Math.floor(i / 4)
      indices[i] = bound[src]
      weights[i] = bound[src + 4]
    }
    for (const [key, array] of [
      ['skinIndex', indices],
      ['skinWeight', weights],
    ] as const) {
      const attr = this.geometry.getAttribute(key)
      if (attr) {
        attr.array.set(array)
        attr.needsUpdate = true
      } else this.geometry.setAttribute(key, new T.BufferAttribute(array, 4))
    }
    this.mesh?.skeleton.dispose()
    this.mesh = skeleton(this.geometry, this.source.material, this.joints)
    this.clips = motions(this.joints, this.height, this.mesh)
    if (this.extra) this.clips.push(this.extra(this.joints))
    this.mixer = new T.AnimationMixer(this.mesh)
  }
  pose(name: string) {
    this.mixer.stopAllAction()
    const clip = this.clips.find((c) => c.name === name)
    if (clip) this.mixer.clipAction(clip).play()
    this.mixer.update(0)
  }
  dispose() {
    this.mesh.skeleton.dispose()
    this.geometry.dispose()
  }
  async export(name: string) {
    const { GLTFExporter } = await import('three/addons/exporters/GLTFExporter.js')
    const mesh = skeleton(this.geometry, this.source.material, this.joints)
    mesh.name = name + ' character'
    try {
      const output = await new GLTFExporter().parseAsync(mesh, { binary: true, animations: this.clips })
      return new Blob([output as ArrayBuffer], { type: 'model/gltf-binary' })
    } finally {
      mesh.skeleton.dispose()
    }
  }
}
