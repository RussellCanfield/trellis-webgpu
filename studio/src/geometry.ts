import { BufferAttribute, BufferGeometry, DoubleSide, Mesh, MeshStandardMaterial } from 'three'
import type { Result } from './inference'

export function geometryFor(result: Result) {
  const geometry = new BufferGeometry()
  geometry.setAttribute('position', new BufferAttribute(result.positions, 3))
  if (result.colors) geometry.setAttribute('color', new BufferAttribute(result.colors, 3))
  geometry.setIndex(new BufferAttribute(result.indices, 1))
  geometry.computeVertexNormals()
  return geometry
}

export async function exportModel(geometry: BufferGeometry, name: string) {
  const { GLTFExporter } = await import('three/addons/exporters/GLTFExporter.js')
  const model = new Mesh(
    geometry,
    new MeshStandardMaterial({
      vertexColors: geometry.hasAttribute('color'),
      roughness: 0.8,
      side: DoubleSide,
    }),
  )
  model.name = name
  try {
    const glb = await new GLTFExporter().parseAsync(model, { binary: true })
    return new Blob([glb as ArrayBuffer], { type: 'model/gltf-binary' })
  } finally {
    model.material.dispose()
  }
}
