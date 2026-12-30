import { defineConfig } from 'vite'
import { createReadStream, statSync } from 'node:fs'
import models from './src/models.json'

// Isolate this origin for parallel background removal in ONNX Runtime.
const headers = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
}
const files = new Set(
  Object.keys(models).map((k) => '/models/' + (k === 'mask' ? 'mask.onnx' : k + '.safetensors')),
)

export default defineConfig({
  base: './',
  server: { headers, hmr: process.env.TRELLIS_FEATURES !== 'diagnostics' },
  preview: { headers },
  plugins: [
    {
      name: 'local-model-preview',
      // Keep the 11 GB of checkpoints out of dist/. Serve the optional mirror
      // directly from disk during preview, as the dev server already does.
      configurePreviewServer(server) {
        server.middlewares.use((req, res, next) => {
          if (!req.url || !files.has(req.url)) return next()
          const path = '.' + req.url
          const stat = statSync(path, { throwIfNoEntry: false })
          if (!stat) return res.writeHead(404).end()
          res.writeHead(200, { 'Content-Type': 'application/octet-stream', 'Content-Length': stat.size })
          const stream = createReadStream(path, { highWaterMark: 1024 ** 2 })
          res.on('close', () => stream.destroy())
          stream.on('error', (err) => res.destroy(err)).pipe(res)
        })
      },
    },
  ],
  worker: { format: 'es' },
  build: { target: 'es2022' },
  optimizeDeps: { exclude: ['onnxruntime-web'] },
})
