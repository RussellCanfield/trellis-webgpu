import { execFileSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import { createHash } from 'node:crypto'
import { mkdir, readFile, rename, rm } from 'node:fs/promises'
import { createWriteStream, createReadStream, existsSync } from 'node:fs'
import { pipeline } from 'node:stream/promises'

const quantize = process.argv.includes('--quantize')
const manifest = JSON.parse(
  await readFile(new URL(quantize ? '../src/q8.json' : '../src/models.json', import.meta.url)),
)
const output = new URL('../models/', import.meta.url)
await mkdir(output, { recursive: true })
async function digest(path) {
  const hash = createHash('sha256')
  for await (const chunk of createReadStream(path)) hash.update(chunk)
  return hash.digest('hex')
}

for (const [key, { url, sha256 }] of Object.entries(manifest)) {
  if (quantize && key !== 'tex' && !process.argv.includes('--all')) continue
  const name = quantize ? key + '.q8.safetensors' : key === 'mask' ? 'mask.onnx' : key + '.safetensors'
  const path = new URL(name, output)
  if (existsSync(path) && (await digest(path)) === sha256) {
    console.log('Verified', name)
    continue
  }
  const temp = new URL(name + '.part', output)
  try {
    if (quantize) {
      console.log('Packing', name)
      await rm(temp, { force: true })
      execFileSync(
        'cargo',
        [
          'run',
          '--release',
          '--manifest-path',
          'trellis/Cargo.toml',
          '--example',
          'quantize',
          '--',
          fileURLToPath(new URL(key + '.safetensors', output)),
          fileURLToPath(temp),
        ],
        { stdio: 'inherit' },
      )
    } else {
      console.log('Fetching', name)
      const response = await fetch(url)
      if (!response.ok) throw new Error('Download failed, HTTP ' + response.status)
      await pipeline(response.body, createWriteStream(temp))
    }
    if ((await digest(temp)) !== sha256) throw new Error('Checksum mismatch for ' + name)
    await rename(temp, path)
  } finally {
    await rm(temp, { force: true })
  }
}
console.log('Set VITE_MODEL_BASE=./models/ in .env.local to use the local files.')
