import {
  BufferAttribute,
  BufferGeometry,
  DataTexture,
  DoubleSide,
  LinearFilter,
  LoadingManager,
  Texture,
  LinearMipmapLinearFilter,
  Mesh,
  MeshStandardMaterial,
  SRGBColorSpace,
} from 'three'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js'
import type { Result } from './inference'

export type Asset = { geometry: BufferGeometry; material: MeshStandardMaterial | MeshStandardMaterial[] }

function texture(bytes: Uint8Array) {
  const size = Math.sqrt(bytes.length / 4)
  const map = new DataTexture(bytes, size, size)
  map.flipY = false
  map.magFilter = LinearFilter
  map.minFilter = LinearMipmapLinearFilter
  map.generateMipmaps = true
  map.needsUpdate = true
  return map
}

export function assetFor(result: Result): Asset {
  const geometry = new BufferGeometry()
  geometry.setAttribute('position', new BufferAttribute(result.positions, 3))
  geometry.setAttribute('normal', new BufferAttribute(result.normals, 3))
  geometry.setIndex(new BufferAttribute(result.indices, 1))
  const material = new MeshStandardMaterial({ roughness: 0.8, side: DoubleSide })
  if (result.maps) {
    geometry.setAttribute('uv', new BufferAttribute(result.maps.uv, 2))
    material.map = texture(result.maps.baseColor)
    material.map.colorSpace = SRGBColorSpace
    material.metalnessMap = material.roughnessMap = texture(result.maps.metallicRoughness)
    material.metalness = material.roughness = 1
  }
  return { geometry, material }
}

export function disposeAsset({ geometry, material }: Asset) {
  geometry.dispose()
  for (const m of new Set(Array.isArray(material) ? material : [material])) {
    for (const value of new Set(Object.values(m))) if (value instanceof Texture) value.dispose()
    m.dispose()
  }
}

export async function exportModel({ geometry, material }: Asset, name: string) {
  const { GLTFExporter } = await import('three/addons/exporters/GLTFExporter.js')
  const model = new Mesh(geometry, material)
  model.name = name
  const glb = await new GLTFExporter().parseAsync(model, { binary: true })
  return new Blob([glb as ArrayBuffer], { type: 'model/gltf-binary' })
}

// Flatten static primitives into one indexed mesh with material groups.
// Refuse external buffers and textures so opening a local file stays local.
export async function importCharacter(file: File): Promise<Asset> {
  const manager = new LoadingManager().setURLModifier((url) => {
    if (!url.startsWith('blob:') && !url.startsWith('data:'))
      throw Error('Embed all buffers and textures in the GLB.')
    return url
  })
  const data = await file.arrayBuffer()
  if (data.byteLength < 20 || new DataView(data).getUint32(0, true) !== 0x46546c67)
    throw Error('Choose a binary GLB model.')
  const { scene } = await new GLTFLoader(manager).parseAsync(data, '')
  scene.updateMatrixWorld(true)
  const geometries: BufferGeometry[] = [],
    materials: MeshStandardMaterial[] = []
  let count = 0
  scene.traverseVisible((node) => {
    if (!(node instanceof Mesh)) return
    if (
      'isSkinnedMesh' in node ||
      'isInstancedMesh' in node ||
      node.morphTargetInfluences?.length ||
      Array.isArray(node.material)
    )
      throw Error('Import an unrigged static GLB without instances or morph targets.')
    const source = node.geometry as BufferGeometry
    const n = source.getAttribute('position').count
    count += n
    if (count > 2_000_000) throw Error('Choose a mesh under two million vertices.')
    const g = new BufferGeometry()
    for (const key of ['position', 'normal', 'uv', 'uv1', 'color', 'tangent']) {
      const attr = source.getAttribute(key)
      if (!attr) continue
      const a = new Float32Array(n * attr.itemSize)
      for (let i = 0; i < n; i++)
        for (let k = 0; k < attr.itemSize; k++) a[i * attr.itemSize + k] = attr.getComponent(i, k)
      g.setAttribute(key, new BufferAttribute(a, attr.itemSize))
    }
    const indices = source.index
      ? Uint32Array.from(source.index.array)
      : Uint32Array.from({ length: n }, (_, i) => i)
    if (indices.length % 3 || indices.some((i) => i >= n)) throw Error('Invalid triangle indices.')
    if (node.matrixWorld.determinant() < 0) {
      for (let i = 0; i < indices.length; i += 3) [indices[i], indices[i + 1]] = [indices[i + 1], indices[i]]
    }
    g.setIndex(new BufferAttribute(indices, 1))
    if (!g.hasAttribute('normal')) g.computeVertexNormals()
    g.applyMatrix4(node.matrixWorld)
    geometries.push(g)
    materials.push(node.material)
  })
  if (!count) throw Error('The GLB has no visible triangle mesh.')
  if (geometries.length === 1) return { geometry: geometries[0], material: materials[0] }
  for (const name of ['uv', 'uv1', 'color', 'tangent']) {
    const attr = geometries.find((g) => g.hasAttribute(name))?.getAttribute(name)
    if (!attr) continue
    for (const g of geometries) {
      if (name === 'tangent' && geometries.some((m) => !m.hasAttribute(name))) {
        g.deleteAttribute(name)
        continue
      }
      if (!g.hasAttribute(name))
        g.setAttribute(
          name,
          new BufferAttribute(
            new Float32Array(g.getAttribute('position').count * attr.itemSize).fill(name === 'color' ? 1 : 0),
            attr.itemSize,
          ),
        )
    }
  }
  const geometry = mergeGeometries(geometries, true)
  if (!geometry) throw Error('The GLB contains incompatible vertex attributes.')
  return { geometry, material: materials }
}
