// Only known, unmodified weights may be removed. Preserve environments and shared mask.
import { realpath, unlink, readFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { createHash } from 'node:crypto'
import { createReadStream } from 'node:fs'

export async function removeVerified(files) {
  const paths = []
  for (const [name, expected] of Object.entries(files)) {
    const file = resolve('models', name)
    if ((await realpath(file)) !== file) throw Error('Refusing a redirected model path')
    const hash = createHash('sha256')
    for await (const part of createReadStream(file)) hash.update(part)
    if (hash.digest('hex') !== expected) throw Error('Modified weight file ' + name)
    paths.push(file)
  }
  for (const path of paths) await unlink(path)
}

export const mingWeights = {
  'ming/model.safetensors': '16a7086c992a6eab7d855df90c9c2edbb0f4f3a702b3cd697f6011e198d0c8b4',
  'ming/campplus.safetensors': 'a479586bd8f8f96cdb414eaa2fa07c6cd54d6d1636562e2d75a0211cb3b0a6fd',
}
export async function removeWeights(provider) {
  const dense = JSON.parse(await readFile(new URL('../src/models.json', import.meta.url)))
  const sfx = JSON.parse(await readFile(new URL('./sfx-files.json', import.meta.url)))
  const files = {
    sfx: Object.fromEntries(
      Object.entries(sfx)
        .filter(([name]) => name.endsWith('.safetensors'))
        .map(([name, hash]) => ['sfx/' + name, hash]),
    ),
    ming: mingWeights,
    trellis: Object.fromEntries(
      Object.entries(dense)
        .filter(([key]) => key !== 'mask')
        .map(([key, spec]) => [key + '.safetensors', spec.sha256]),
    ),
    triposr: { 'tripo/model.ckpt': '429e2c6b22a0923967459de24d67f05962b235f79cde6b032aa7ed2ffcd970ee' },
    unimate: {
      'unimate-v3/checkpoints/checkpoint_step_150000.pt':
        'f991ddd87262c251f4681d18297a6163ab4f139daa28c86d5ef0a66771df7bc6',
      'google/flan-t5-base/model.safetensors':
        '1dfb70afdcedceb9f9fae2f9b68e004ad934361fb35b9b2bd50b45ea90790fc8',
    },
    kimodo: {
      'kimodo/Qwen/Qwen3-Embedding-0.6B/model.safetensors':
        '0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd',
      'kimodo/nvidia/Kimodo-SOMA-RP-v1.2/model.safetensors':
        'fdcef624140a12c0a4840192ce0b75cafb4e73228a893da3864b4a990d3e919e',
      'kimodo/ubaada/kimodo-qwen3-0.6b-adapter/adapter.safetensors':
        'f629c5ce870ee4ab36db9b9351abe981495c73ca71982a77dcdfa95b59ff6bf2',
    },
  }
  if (!Object.hasOwn(files, provider)) throw Error('Unknown model')
  await removeVerified(files[provider])
}
