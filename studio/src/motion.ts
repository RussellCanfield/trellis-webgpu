import { AnimationClip, Quaternion, QuaternionKeyframeTrack, Vector3, VectorKeyframeTrack } from 'three'
import { BVHLoader } from 'three/addons/loaders/BVHLoader.js'
import { names, parents } from './rig'

export type Motion = (joints: Vector3[]) => AnimationClip
export type Take = { source: Motion; file: Blob; loop: boolean }

export function prepareTake(text: string, title: string, file?: File, loop = false): Take {
  return {
    source: readMotion(text, title, loop),
    file: file ?? new Blob([text], { type: 'text/plain' }),
    loop,
  }
}

export const motionLimit = 8 * 1024 * 1024

// SOMA names its upper leg "Leg" and its lower leg "Shin". Resolve
// the entire convention together so two joints never map to one bone.
const somaNames: Record<string, string> = {
  Spine: 'Spine1',
  Neck: 'Neck1',
  LeftUpLeg: 'LeftLeg',
  LeftLeg: 'LeftShin',
  RightUpLeg: 'RightLeg',
  RightLeg: 'RightShin',
}

// MotionPersona's SMPL-X export has extra collar and spine joints. Read
// world rotations to retain their movement, and use ankles rather than toes.
const personaNames: Record<string, string> = {
  Hips: 'pelvis',
  Spine: 'spine1',
  Chest: 'spine3',
  Neck: 'neck',
  Head: 'head',
  LeftArm: 'left_shoulder',
  LeftForeArm: 'left_elbow',
  LeftHand: 'left_wrist',
  RightArm: 'right_shoulder',
  RightForeArm: 'right_elbow',
  RightHand: 'right_wrist',
  LeftUpLeg: 'left_hip',
  LeftLeg: 'left_knee',
  LeftFoot: 'left_ankle',
  RightUpLeg: 'right_hip',
  RightLeg: 'right_knee',
  RightFoot: 'right_ankle',
}

function readMotion(text: string, title: string, loop = false): Motion {
  const frames = Number(/^Frames:\s*(\d+)\s*$/m.exec(text)?.[1])
  const count = text.match(/^\s*(?:ROOT|JOINT|End Site)\b/gm)?.length ?? 0
  if (
    text.length > motionLimit ||
    !text.trimStart().startsWith('HIERARCHY') ||
    !(frames >= 2 && frames <= 1800 && count >= 17 && count <= 200)
  )
    throw Error('Choose a humanoid BVH with 2–1,800 frames and up to 200 joints including end sites.')
  let bvh
  try {
    bvh = new BVHLoader().parse(text)
  } catch {
    throw Error('Could not read this BVH. Check the hierarchy and motion channels.')
  }
  const { skeleton, clip } = bvh
  if (
    !(clip.duration > 0 && clip.duration <= 60) ||
    clip.tracks.some((t) => t.times.length !== frames || !t.values.every(Number.isFinite))
  )
    throw Error('Choose a valid BVH motion of up to 60 seconds.')
  const bones = skeleton.bones.filter((b) => b.name !== 'ENDSITE')
  const map = new Map(bones.map((b) => [b.name.replace(/^mixamorig:?/, ''), b]))
  const soma = map.has('LeftShin')
  const persona = bones[0].name === 'pelvis' && map.has('left_ankle')
  const aliases: Record<string, string> = persona ? personaNames : soma ? somaNames : {}
  const mapped = names.map((name) => {
    const bone = map.get(aliases[name] ?? name) ?? (name === 'Chest' ? map.get('Spine2') : undefined)
    if (!bone)
      throw Error('Missing ' + name + '. Use a MotionPersona, SOMA or Studio-compatible humanoid BVH.')
    return bone
  })
  if (new Set(mapped).size !== names.length || map.size !== bones.length)
    throw Error('Duplicate joints in BVH.')
  const rest = mapped.map((b) => b.getWorldPosition(new Vector3()))
  const hipHeight = rest[0].y - (rest[13].y + rest[16].y) / 2
  if (!(hipHeight > 0 && rest[7].x > rest[10].x)) throw Error('Use a Y-up humanoid BVH facing +Z.')

  const times = clip.tracks[0].times
  const world = mapped.map(() => new Float32Array(4 * frames))
  const root = new Float32Array(3 * frames)
  const q = new Quaternion(),
    p = new Vector3()
  // BVHLoader adds OFFSET to every translation. MotionPersona and SOMA write the hip
  // translation in full even though the hierarchy includes its rest height.
  const hipChannel = clip.tracks.find((t) => t.name === mapped[0].name + '.position')!
  // SOMA77 from Kimodo has zero root offset but absolute heights in cm.
  // Anchor to the resting ankle plane instead of adding that height twice.
  const zeroRoot = soma && Math.abs(rest[0].y) < 1e-6
  const absoluteHip = persona || (soma && hipChannel.values[1] > 1.5 * rest[0].y)
  for (let f = 0; f < frames; f++) {
    bones.forEach((bone, i) => {
      bone.position.fromArray(clip.tracks[2 * i].values, f * 3)
      bone.quaternion.fromArray(clip.tracks[2 * i + 1].values, f * 4)
    })
    if (absoluteHip) mapped[0].position.y -= zeroRoot ? hipHeight : rest[0].y
    bones[0].updateMatrixWorld(true)
    mapped.forEach((bone, i) => q.setFromRotationMatrix(bone.matrixWorld).toArray(world[i], f * 4))
    p.setFromMatrixPosition(mapped[0].matrixWorld).toArray(root, f * 3)
  }
  const name = (loop ? 'Loop · ' : 'Motion · ') + title.trim().slice(0, 48)
  return (joints) => {
    const scale = (joints[0].y - (joints[13].y + joints[16].y) / 2) / hipHeight
    const translations = new Float32Array(root.length)
    const rotations = world.map(() => new Float32Array(frames * 4))
    // Rotate each fitted limb into the BVH rest direction before applying
    // the source world rotation. This also handles arms bound in an A-pose.
    const correction = mapped.map(() => new Quaternion())
    for (const i of [5, 6, 8, 9, 11, 12, 14, 15]) {
      correction[i].setFromUnitVectors(
        joints[i + 1].clone().sub(joints[i]).normalize(),
        rest[i + 1].clone().sub(rest[i]).normalize(),
      )
    }
    for (const i of [7, 10]) correction[i].copy(correction[i - 1])
    const posed = mapped.map(() => new Quaternion())
    const local = new Quaternion()
    for (let f = 0; f < frames; f++) {
      p.set(root[3 * f] - root[0], root[3 * f + 1] - rest[0].y, root[3 * f + 2] - root[2])
        .multiplyScalar(scale)
        .add(joints[0])
        .toArray(translations, 3 * f)
      for (const [i, parent] of parents.entries()) {
        posed[i]
          .fromArray(world[i], f * 4)
          .multiply(correction[i])
          .normalize()
        if (parent < 0) local.copy(posed[i])
        else local.copy(posed[parent]).invert().multiply(posed[i])
        local.toArray(rotations[i], f * 4)
      }
    }
    return new AnimationClip(name, -1, [
      new VectorKeyframeTrack('Hips.position', times, translations),
      ...names.map((joint, i) => new QuaternionKeyframeTrack(joint + '.quaternion', times, rotations[i])),
    ])
  }
}
