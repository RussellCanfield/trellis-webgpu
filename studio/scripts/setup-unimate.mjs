// Keep native motion inference optional and isolated from the web build.
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { createReadStream, createWriteStream, existsSync } from 'node:fs'
import { mkdir, rename, rm } from 'node:fs/promises'
import { dirname } from 'node:path'
import { pipeline } from 'node:stream/promises'

function run(command, ...args) {
  execFileSync(command, args, { stdio: 'inherit' })
}
await mkdir('models', { recursive: true })
for (const [repo, revision] of [
  ['Friedrich-M/UniMate', 'b78c7807df7cf4231d4e67f8d0ece29c5e11025b'],
  ['inbar-2344/Motion', 'ac236251f90e5ca37c444c53ad383fc85de6d833'],
]) {
  const dir = 'models/' + repo.split('/')[1]
  if (!existsSync(dir)) {
    run('git', 'init', dir)
    run('git', '-C', dir, 'fetch', '--depth=1', 'https://github.com/' + repo + '.git', revision)
    run('git', '-C', dir, 'checkout', '--detach', revision)
  }
  if (execFileSync('git', ['-C', dir, 'rev-parse', 'HEAD'], { encoding: 'utf8' }).trim() !== revision)
    throw Error('Check the revision of ' + dir + '. Expected ' + revision)
}
const env = 'models/unimate-env'
const python = env + (process.platform === 'win32' ? '/Scripts/python.exe' : '/bin/python')
if (!existsSync(python)) run('uv', 'venv', '--python', '3.10', env)
run(
  'uv',
  'pip',
  'install',
  '--python',
  python,
  'torch==2.5.1',
  'numpy==2.2.6',
  'scipy==1.15.3',
  'torchdiffeq==0.2.5',
  'einops==0.8.2',
  'accelerate==1.15.0',
  'transformers==4.57.6',
  'sentencepiece==0.2.3',
  'tyro==1.0.17',
  'rich',
  'loguru',
  'tqdm',
  'torch-geometric==2.8.1',
  'pillow',
  'matplotlib',
  'imageio',
)

async function hash(path) {
  const digest = createHash('sha256')
  for await (const chunk of createReadStream(path)) digest.update(chunk)
  return digest.digest('hex')
}
async function files(folder, source, manifest) {
  for (const [name, expected] of Object.entries(manifest)) {
    const path = 'models/' + folder + '/' + name
    if (existsSync(path) && (await hash(path)) === expected) continue
    console.log('Fetching', name)
    await mkdir(dirname(path), { recursive: true })
    const tmp = path + '.part'
    try {
      const response = await fetch('https://huggingface.co/' + source + '/' + name)
      if (!response.ok) throw Error(name + ' HTTP ' + response.status)
      await pipeline(response.body, createWriteStream(tmp))
      if ((await hash(tmp)) !== expected) throw Error('Invalid checksum for ' + name)
      await rename(tmp, path)
    } finally {
      await rm(tmp, { force: true })
    }
  }
}
await files(
  'unimate-v3',
  'Linzhan/UniMate/resolve/12bbb516dea4216c4b3576f78fb5b459593061cd/unimate_uniml3d_f60_v3',
  {
    'config.json': '1ffbd379d3667de7d701ed6f3418f1c9d1a66f35d2653776255008c07c051aaa',
    'dataset_stats.npy': '0ff2b9ef3ea9a15b024ab0670e55f659478251501e5596f9011d5bca4cf67773',
    'checkpoints/checkpoint_step_150000.pt':
      'f991ddd87262c251f4681d18297a6163ab4f139daa28c86d5ef0a66771df7bc6',
  },
)
await files('google/flan-t5-base', 'google/flan-t5-base/resolve/7bcac572ce56db69c1ea7c8af255c5d7c9672fc2', {
  'config.json': '7c1853dbfa0e4aac093eb109a358b6ab25fe86b7c15185a91322f0ed26f0f940',
  'model.safetensors': '1dfb70afdcedceb9f9fae2f9b68e004ad934361fb35b9b2bd50b45ea90790fc8',
  'special_tokens_map.json': '5c87151ef0f72a99d1f766a4c418bd2a1f90aaa30a8e22fe5eca9641daebb64f',
  'spiece.model': 'd60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86',
  'tokenizer.json': 'fe2ebbbbde2985be723e0ce18217853e4020c5e9d35bd07be2c27ab9d3ead57a',
  'tokenizer_config.json': '4c55124402e4ce48c7125d04b9af152a125eda9e7c80829f8f99f2ec69f3f68d',
})
console.log('Verified UniMate and FLAN-T5. Start the editor with npm run dev:motion.')
