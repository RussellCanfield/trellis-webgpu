// Attach a rigid preview sword to an exported Scout GLB without changing any animation keys.
import * as T from 'three'
import { readFileSync, writeFileSync } from 'node:fs'
const [, , input, output] = process.argv
const bytes = readFileSync(input)
const size = bytes.readUInt32LE(12)
const gltf = JSON.parse(bytes.toString('utf8', 20, 20 + size))
const hand = gltf.nodes.find((n) => n.name === 'RightHand')
const parts = [bytes.subarray(28 + size)]
const grip = {
  name: 'Sword',
  children: [],
  rotation: new T.Quaternion()
    .setFromUnitVectors(new T.Vector3(0, 1, 0), new T.Vector3(-0.12, -1, 0.16).normalize())
    .toArray(),
}
;(hand.children ??= []).push(gltf.nodes.push(grip) - 1)
function material(name, color, metallic = 0.45) {
  return (
    gltf.materials.push({
      name,
      pbrMetallicRoughness: {
        baseColorFactor: [...new T.Color(color).toArray(), 1],
        metallicFactor: metallic,
        roughnessFactor: 0.32,
      },
    }) - 1
  )
}
const steel = material('Storm steel', 0x7898bc),
  edge = material('Edge', 0xe7faff),
  gold = material('Brass', 0xffae35),
  dark = material('Grip', 0x202c45, 0.1)
function attr(a, position) {
  const data = Buffer.from(a.array.buffer, a.array.byteOffset, a.array.byteLength)
  const view =
    gltf.bufferViews.push({
      buffer: 0,
      byteOffset: parts.reduce((n, b) => n + b.length, 0),
      byteLength: data.length,
      target: 34962,
    }) - 1
  parts.push(data)
  const limits = {}
  if (position) {
    const b = new T.Box3().setFromBufferAttribute(a)
    limits.min = b.min.toArray()
    limits.max = b.max.toArray()
  }
  return (
    gltf.accessors.push({ bufferView: view, componentType: 5126, count: a.count, type: 'VEC3', ...limits }) -
    1
  )
}
function add(geo, material, y) {
  const g = geo.index ? geo.toNonIndexed() : geo
  g.translate(0, y, 0)
  const attributes = { POSITION: attr(g.attributes.position, true), NORMAL: attr(g.attributes.normal, false) }
  const mesh = gltf.meshes.push({ primitives: [{ attributes, material }] }) - 1
  grip.children.push(gltf.nodes.push({ mesh }) - 1)
}
add(new T.CylinderGeometry(0.017, 0.017, 0.23, 12), dark, 0)
add(new T.IcosahedronGeometry(0.033, 1), gold, -0.119)
add(new T.BoxGeometry(0.192, 0.028, 0.044), gold, 0.105)
add(new T.CylinderGeometry(0.038, 0.038, 0.037, 8), dark, 0.13)
for (let i = 0; i < 4; i++) {
  const ring = [
    [0.044, 0],
    [0, 0.017],
    [-0.044, 0],
    [0, -0.017],
  ]
  const [x, z] = ring[i],
    [u, v] = ring[(i + 1) % 4]
  const a = [x, 0.14, z],
    b = [u, 0.14, v],
    c = [x * 0.7, 0.474, z * 0.7],
    d = [u * 0.7, 0.474, v * 0.7]
  const geo = new T.BufferGeometry()
  geo.setAttribute(
    'position',
    new T.Float32BufferAttribute([...a, ...c, ...b, ...b, ...c, ...d, ...c, 0, 0.57, 0, ...d], 3),
  )
  geo.computeVertexNormals()
  add(geo, i % 2 ? steel : edge, 0)
}
const bin = Buffer.concat(parts)
gltf.buffers[0].byteLength = bin.length
let json = Buffer.from(JSON.stringify(gltf))
json = Buffer.concat([json, Buffer.alloc((4 - (json.length % 4)) % 4, 32)])
const header = Buffer.from(bytes.subarray(0, 20))
header.writeUInt32LE(28 + json.length + bin.length, 8)
header.writeUInt32LE(json.length, 12)
const chunk = Buffer.from(bytes.subarray(20 + size, 28 + size))
chunk.writeUInt32LE(bin.length)
writeFileSync(output, Buffer.concat([header, json, chunk, bin]))
