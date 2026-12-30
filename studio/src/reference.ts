import { FilesetResolver, PoseLandmarker } from '@mediapipe/tasks-vision'

export async function extractPose(file: File) {
  if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type) || file.size > 12 * 1024 * 1024)
    throw Error('Choose a JPEG, PNG or WebP up to 12 MiB.')
  const image = await createImageBitmap(file)
  try {
    const files = await FilesetResolver.forVisionTasks('/node_modules/@mediapipe/tasks-vision/wasm')
    const detector = await PoseLandmarker.createFromOptions(files, {
      baseOptions: { modelAssetPath: '/models/pose/full.task', delegate: 'CPU' },
      runningMode: 'IMAGE',
      numPoses: 2,
    })
    try {
      const result = detector.detect(image)
      const points = result.worldLandmarks[0]
      if (
        result.worldLandmarks.length !== 1 ||
        !points ||
        [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28].some((i) => points[i].visibility < 0.5)
      )
        throw Error('Choose one person with both arms and legs fully visible.')
      return points.map(({ x, y, z }) => [x, y, z])
    } finally {
      detector.close()
    }
  } finally {
    image.close()
  }
}
