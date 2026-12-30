import { defineConfig } from '@playwright/test'

export default defineConfig({
  testDir: 'tests',
  // Preserve the GLBs used by bench:compare across browser test runs.
  outputDir: 'test-results/playwright',
  workers: 1,
  timeout: 120_000,
  use: { baseURL: 'http://127.0.0.1:5291', channel: 'chrome' },
  webServer: {
    command: 'npm run dev -- --host 127.0.0.1 --port 5291 --strictPort',
    url: 'http://127.0.0.1:5291/',
    env: { TRELLIS_FEATURES: 'diagnostics', VITE_MODEL_BASE: './models/' },
  },
})
