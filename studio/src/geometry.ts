import {
  BufferAttribute,
  BufferGeometry,
  DataTexture,
  DoubleSide,
  LinearFilter,
  LinearMipmapLinearFilter,
  Mesh,
  MeshStandardMaterial,
  SRGBColorSpace,
} from 'three'
import type { Result } from './inference'

export type Asset = { geometry: BufferGeometry; material: MeshStandardMaterial }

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
  material.map?.dispose()
  material.metalnessMap?.dispose()
  if (material.roughnessMap !== material.metalnessMap) material.roughnessMap?.dispose()
  material.dispose()
}

export async function exportModel({ geometry, material }: Asset, name: string) {
  const { GLTFExporter } = await import('three/addons/exporters/GLTFExporter.js')
  const model = new Mesh(geometry, material)
  model.name = name
  const glb = await new GLTFExporter().parseAsync(model, { binary: true })
  return new Blob([glb as ArrayBuffer], { type: 'model/gltf-binary' })
}
