// Fixed, project-local installers only. Model IDs are validated by the service as well.
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { createReadStream, existsSync } from 'node:fs'
import { mkdir, readFile, rename, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

const provider = process.argv[2]
const run = (command, ...args) => execFileSync(command, args, { stdio: 'inherit' })
const python = (dir) => join(dir, process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python')
function env(dir, version, ...packages) {
  const py = python(dir)
  if (!existsSync(py)) run('uv', 'venv', '--python', version, dir)
  run('uv', 'pip', 'install', '--python', py, ...packages)
  return py
}
async function hash(file) {
  const h = createHash('sha256')
  for await (const chunk of createReadStream(file)) h.update(chunk)
  return h.digest('hex')
}
async function download(file, url, digest) {
  if (existsSync(file) && (await hash(file)) === digest) return
  const tmp = file + '.part'
  run('curl', '-fLsS', '--retry', '2', '--proto', '=https', url, '-o', tmp)
  if ((await hash(tmp)) !== digest) throw Error('Checksum mismatch for ' + file)
  await rename(tmp, file)
}
if (process.argv[3] === '--remove') {
  const { removeWeights } = await import('./remove-weights.mjs')
  await removeWeights(provider)
} else
  switch (provider) {
    case 'unimate':
      await import('./setup-unimate.mjs')
      break
    case 'trellis':
      await import('./models.mjs')
      break
    case 'sfx': {
      if (process.platform !== 'darwin' || process.arch !== 'arm64') throw Error('Apple Silicon required')
      await mkdir('models/sfx/8bit', { recursive: true })
      const base =
        'https://huggingface.co/moonbox-dev/stable-audio-3-small-sfx-MLX/resolve/d653d0f82e88b592faf0d73f50c5bfda1289c413/'
      const files = JSON.parse(await readFile(new URL('./sfx-files.json', import.meta.url)))
      for (const [name, sha] of Object.entries(files))
        await download(join('models/sfx', name), base + name, sha)
      env('models/sfx-env', '3.12', 'mlx==0.33.0', 'numpy==2.6.0', 'sentencepiece==0.2.3')
      await writeFile('models/sfx/.verified', 'Stable Audio 3 Small SFX 8bit\n')
      break
    }
    case 'ming': {
      if (process.platform !== 'darwin' || process.arch !== 'arm64') throw Error('Apple Silicon required')
      await mkdir('models', { recursive: true })
      const py = env('models/ming-env', '3.12', 'mlx-audio==0.6.13', 'soundfile')
      process.env.HF_HUB_DISABLE_XET = '1'
      process.env.HF_HUB_DOWNLOAD_TIMEOUT = '300'
      run(
        py,
        '-c',
        'from huggingface_hub import snapshot_download; snapshot_download("mlx-community/Ming-3.0-tts-0.5B-bf16",revision="283b3c342c6fb69a7a87832c97f9799567efe05d",local_dir="models/ming")',
      )
      const { mingWeights } = await import('./remove-weights.mjs')
      for (const [name, digest] of Object.entries(mingWeights))
        if ((await hash(join('models', name))) !== digest) throw Error('Invalid Ming weight ' + name)
      await writeFile('models/ming/.verified', 'Ming 3.0 dense BF16 / mlx-audio 0.6.13\n')
      break
    }
    case 'kimodo': {
      if (process.platform !== 'darwin' || process.arch !== 'arm64') throw Error('Apple Silicon required')
      const py = env('models/kimodo-env', '3.12', 'kimodo-mlx==0.3.0')
      process.env.HF_HUB_DISABLE_XET = '1'
      process.env.HF_HUB_DOWNLOAD_TIMEOUT = '180'
      run(py, '-m', 'kimodo_mlx', 'download', '--models-dir', 'models/kimodo', '--text-encoder', 'qwen')
      await writeFile('models/kimodo/.verified', 'kimodo-mlx 0.3.0 / soma-rp-v1.2 / qwen\n')
      break
    }
    case 'triposr': {
      const dir = 'models/tripo/TripoSR'
      const revision = '107cefdc244c39106fa830359024f6a2f1c78871'
      await mkdir('models/tripo', { recursive: true })
      if (!existsSync(dir)) {
        run('git', 'init', dir)
        run(
          'git',
          '-C',
          dir,
          'fetch',
          '--depth=1',
          'https://github.com/VAST-AI-Research/TripoSR.git',
          revision,
        )
        run('git', '-C', dir, 'checkout', '--detach', revision)
      }
      if (execFileSync('git', ['-C', dir, 'rev-parse', 'HEAD'], { encoding: 'utf8' }).trim() !== revision)
        throw Error('Check TripoSR source revision')
      const url =
        'https://huggingface.co/stabilityai/TripoSR/resolve/5b521936b01fbe1890f6f9baed0254ab6351c04a/'
      await download(
        'models/tripo/dino.json',
        'https://huggingface.co/facebook/dino-vitb16/resolve/main/config.json',
        'b87c0270b97db085fd82cf114a761fd0f62ae7914fbd407c752a2260646b689c',
      )
      await download(
        'models/tripo/config.yaml',
        url + 'config.yaml',
        '74ca708ce086bf68e97709ea6b3d91f14717921c04691e84043f0eb8fcc68e62',
      )
      await download(
        'models/tripo/model.ckpt',
        url + 'model.ckpt',
        '429e2c6b22a0923967459de24d67f05962b235f79cde6b032aa7ed2ffcd970ee',
      )
      const { mask } = JSON.parse(await readFile('src/models.json'))
      await download('models/mask.onnx', mask.url, mask.sha256)
      const py = env(
        'models/tripo/env',
        '3.10',
        'torch==2.5.1',
        'transformers==4.46.3',
        'omegaconf==2.3.0',
        'Pillow==11.3.0',
        'einops==0.8.2',
        'trimesh==4.7.4',
        'imageio==2.37.0',
        'numpy==1.26.4',
        'scikit-image==0.25.2',
      )
      run(py, 'scripts/prepare-tripo.py')
      await writeFile('models/tripo/.verified', revision + '\n')
      break
    }
    default:
      throw Error('Unknown model')
  }
