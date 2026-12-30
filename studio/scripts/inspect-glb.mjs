// Both benchmark exporters write a single indexed primitive with tightly
// packed accessors. Rejoin identical positions across UV cuts before
// measuring edge incidence. This does not test for self-intersections.
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFile } from 'node:fs/promises'
import { pathToFileURL } from 'node:url'

export function inspectGLB(bytes) {
  assert.equal(bytes.toString('ascii', 0, 4), 'glTF')
  const size = bytes.readUInt32LE(12)
  const doc = JSON.parse(bytes.toString('utf8', 20, 20 + size))
  const mesh = doc.meshes[0].primitives[0]
  const pbr = doc.materials[mesh.material].pbrMetallicRoughness
  // Three encodes the two PNGs asynchronously. Hash by material role so
  // the order in which the encoders finish cannot change the comparison.
  const payload = createHash('sha256')
  function image(ref) {
    const img = doc.images[doc.textures[ref.index].source]
    assert.equal(img.mimeType, 'image/png')
    const view = doc.bufferViews[img.bufferView]
    const start = 28 + size + (view.byteOffset ?? 0)
    assert.equal(bytes.toString('ascii', start + 1, start + 4), 'PNG')
    payload.update(bytes.subarray(start, start + view.byteLength))
    return [bytes.readUInt32BE(start + 16), bytes.readUInt32BE(start + 20)]
  }
  const base = image(pbr.baseColorTexture)
  const mr = image(pbr.metallicRoughnessTexture)
  assert.notEqual(pbr.baseColorTexture.index, pbr.metallicRoughnessTexture.index)
  assert.deepEqual(base, [2048, 2048])
  assert.deepEqual(mr, base)
  function accessor(index, width) {
    const a = doc.accessors[index]
    const view = doc.bufferViews[a.bufferView]
    assert.equal(view.byteStride ?? 4 * width, 4 * width)
    assert.equal(a.componentType, width === 1 ? 5125 : 5126)
    const Type = width === 1 ? Uint32Array : Float32Array
    return new Type(
      bytes.buffer,
      bytes.byteOffset + 28 + size + (view.byteOffset ?? 0) + (a.byteOffset ?? 0),
      a.count * width,
    )
  }
  const position = accessor(mesh.attributes.POSITION, 3)
  const uv = accessor(mesh.attributes.TEXCOORD_0, 2)
  const normals = accessor(mesh.attributes.NORMAL, 3)
  const idx = accessor(mesh.indices, 1)
  for (const array of [position, normals, uv, idx]) payload.update(array)
  const vertices = position.length / 3
  assert.equal(uv.length, vertices * 2)
  assert.equal(normals.length, position.length)
  assert(position.every(Number.isFinite) && normals.every(Number.isFinite))
  assert(uv.every((x) => x >= 0 && x <= 1))
  assert(idx.every((i) => i < vertices))
  const unique = new Map()
  const welded = Uint32Array.from({ length: vertices }, (_, i) => {
    const key = position.subarray(i * 3, i * 3 + 3).join(',')
    if (!unique.has(key)) unique.set(key, unique.size)
    return unique.get(key)
  })
  const edges = new Map()
  let area = 0,
    zeroAreaUV = 0
  for (let i = 0; i < idx.length; i += 3) {
    const a = 2 * idx[i],
      b = 2 * idx[i + 1],
      c = 2 * idx[i + 2]
    const d = (uv[b] - uv[a]) * (uv[c + 1] - uv[a + 1]) - (uv[b + 1] - uv[a + 1]) * (uv[c] - uv[a])
    if (!d) zeroAreaUV++
    area += Math.abs(d) / 2
    for (let k = 0; k < 3; k++) {
      const x = welded[idx[i + k]],
        y = welded[idx[i + ((k + 1) % 3)]]
      const key = Math.max(x, y) * vertices + Math.min(x, y)
      const edge = edges.get(key) ?? { count: 0, balance: 0 }
      edge.count++
      edge.balance += x < y ? 1 : -1
      edges.set(key, edge)
    }
  }
  let boundary = 0,
    nonManifold = 0,
    inconsistent = 0
  for (const { count, balance } of edges.values()) {
    if (count === 1) boundary++
    else if (count !== 2) nonManifold++
    else if (balance !== 0) inconsistent++
  }
  return {
    meshAndMapsSha256: payload.digest('hex'),
    baseColor: base,
    metallicRoughness: mr,
    uvArea: Number(area.toFixed(5)),
    zeroAreaUV,
    weldedVertices: unique.size,
    edges: edges.size,
    boundary,
    nonManifold,
    inconsistent,
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  for (const path of process.argv.slice(2)) console.log(path, inspectGLB(await readFile(path)))
}
