import './style.css'
import {
  createIcons,
  Box,
  CircleQuestionMark,
  Download,
  Focus,
  Grid2x2,
  ImagePlus,
  Maximize,
  Mouse,
  Rotate3d,
  ShieldCheck,
  Shuffle,
  Upload,
  X,
} from 'lucide'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import type { Mesh } from 'three'
import type { Job, Reply } from './inference'
import { exportModel, assetFor, disposeAsset, type Asset } from './geometry'
import { createViewer } from './viewer'
import models from './models.json'

createIcons({
  icons: {
    Box,
    CircleQuestionMark,
    Download,
    Focus,
    Grid2x2,
    ImagePlus,
    Maximize,
    Mouse,
    Rotate3d,
    ShieldCheck,
    Shuffle,
    Upload,
    X,
  },
})
const el = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T
const button = (id: string) => el<HTMLButtonElement>(id)
const input = (id: string) => el<HTMLInputElement>(id)
const source = el<HTMLImageElement>('source')
const pick = input('file')
const generate = button('generate')
const save = button('export')
const dialog = document.querySelector('dialog')!
const hint = el('hint')
const bar = document.querySelector('progress')!
const message = el('error')
const modes = ['paint', 'clay', 'wire'] as const

let viewer: ReturnType<typeof createViewer> | undefined
let current: Asset | undefined
let modelName = ''
let file: File | null = null
let worker: Worker | null = null
let started = 0
let clock: number
let ready = false
let sourceVersion = 0

function error(text = '') {
  message.textContent = text
  message.hidden = !text
}
function enable() {
  generate.disabled = !worker && !(ready && file)
  for (const id of [
    'pick',
    'clear',
    'upload',
    'steps',
    'seed',
    'shuffle',
    'target',
    'mask',
    'color',
    'file',
  ]) {
    input(id).disabled = !!worker
  }
}
function mode(id: (typeof modes)[number]) {
  for (const m of modes) button(m).setAttribute('aria-pressed', String(m === id))
  viewer?.mode(id)
}
function toggle(id: string) {
  const target = button(id)
  const on = target.getAttribute('aria-pressed') !== 'true'
  target.setAttribute('aria-pressed', String(on))
  return on
}
function show(asset: Asset, name: string, badge: string) {
  if (current) disposeAsset(current)
  current = asset
  const g = asset.geometry
  viewer?.setModel(asset)
  modelName = name
  const hasColor = !!asset.material.map
  button('paint').disabled = !hasColor
  mode(hasColor ? 'paint' : 'clay')
  el('model-name').textContent = name
  el('badge').textContent = badge
  el('stats').textContent =
    g.getAttribute('position').count.toLocaleString() +
    ' vertices · ' +
    (g.index!.count / 3).toLocaleString() +
    ' triangles'
  document.querySelector<HTMLElement>('.info')!.hidden = false
  save.disabled = false
  if (viewer) hint.hidden = true
}
async function setImage(next: File | null) {
  if (worker) return
  const version = ++sourceVersion
  error()
  if (next && !['image/png', 'image/jpeg', 'image/webp'].includes(next.type)) {
    return error('Choose a PNG, JPG or WebP image.')
  }
  let size = ''
  if (next) {
    try {
      const bitmap = await createImageBitmap(next)
      size = bitmap.width + ' × ' + bitmap.height
      bitmap.close()
      if (version !== sourceVersion) return
    } catch {
      return error('Could not open this image. Choose a different one.')
    }
  }
  if (worker) return
  if (source.src.startsWith('blob:')) URL.revokeObjectURL(source.src)
  file = next
  if (file) source.src = URL.createObjectURL(file)
  else source.removeAttribute('src')
  source.hidden = !file
  el('size').textContent = size
  el('empty').hidden = !!file
  button('clear').hidden = !file
  pick.value = ''
  enable()
}
function finish() {
  worker?.terminate()
  worker = null
  window.clearInterval(clock)
  el('progress').hidden = true
  generate.classList.remove('stop')
  generate.querySelector('span')!.textContent = 'Generate model'
  enable()
}
function time() {
  const s = Math.floor((performance.now() - started) / 1000)
  el('elapsed').textContent = Math.floor(s / 60) + ':' + String(s % 60).padStart(2, '0')
}

generate.onclick = () => {
  if (worker) {
    finish()
    return
  }
  if (!file || !ready || !input('seed').reportValidity()) return
  const job: Job = {
    image: file,
    removeBackground: input('mask').checked,
    texture: input('color').checked,
    seed: Number(input('seed').value),
    target: Number(input('target').value),
    steps: Number(input('steps').value),
  }
  const name = file.name.replace(/\.[^.]+$/, '') || 'Model'
  error()
  started = performance.now()
  time()
  clock = window.setInterval(time, 500)
  el('stage').textContent = 'Starting'
  el('progress').hidden = false
  bar.removeAttribute('value')
  generate.querySelector('span')!.textContent = 'Cancel generation'
  generate.classList.add('stop')
  try {
    worker = new Worker(new URL('./inference.worker.ts', import.meta.url), { type: 'module' })
    enable()
    worker.onmessage = ({ data }: MessageEvent<Reply>) => {
      if (data.type === 'status') {
        el('stage').textContent = data.message
        if (data.fraction === undefined) bar.removeAttribute('value')
        else bar.value = data.fraction
        return
      }
      finish()
      if (data.type === 'error') return error(data.message)
      console.table(data.mesh.timings)
      const duration = ((performance.now() - started) / 1000).toFixed(1)
      show(assetFor(data.mesh), name, duration + ' s')
      window.dispatchEvent(new CustomEvent('trellis:complete', { detail: data.mesh.timings }))
      if (matchMedia('(max-width:760px)').matches) el('viewport').scrollIntoView()
    }
    worker.onerror = (event) => {
      finish()
      error(event.message || 'The inference worker stopped. Close other GPU-heavy tabs and retry.')
    }
    worker.postMessage(job)
  } catch (e) {
    finish()
    error(String(e))
  }
}

save.onclick = async () => {
  if (!current) return
  save.disabled = true
  try {
    const link = document.createElement('a')
    link.download = modelName + '.glb'
    link.href = URL.createObjectURL(await exportModel(current, modelName))
    link.click()
    window.setTimeout(() => URL.revokeObjectURL(link.href), 30_000)
  } catch {
    error('Could not export the mesh. Free some browser memory and retry.')
  } finally {
    save.disabled = false
  }
}
button('pick').onclick = button('upload').onclick = () => pick.click()
button('clear').onclick = () => void setImage(null)
pick.onchange = () => {
  if (pick.files?.length) void setImage(pick.files[0])
}
window.addEventListener('paste', (e) => {
  const f = e.clipboardData?.files[0]
  if (f) void setImage(f)
})
window.ondragover = (e) => {
  e.preventDefault()
  document.body.classList.add('drag')
}
window.ondragleave = (e) => {
  if (!e.relatedTarget) document.body.classList.remove('drag')
}
window.ondrop = (e) => {
  e.preventDefault()
  document.body.classList.remove('drag')
  if (e.dataTransfer?.files.length) void setImage(e.dataTransfer.files[0])
}
input('steps').oninput = () => {
  el('step-count').textContent = input('steps').value
}
input('seed').required = true
button('shuffle').onclick = () => {
  input('seed').value = String(crypto.getRandomValues(new Uint32Array(1))[0])
}
button('help').onclick = () => dialog.showModal()
button('close').onclick = () => dialog.close()
button('grid').onclick = () => viewer?.grid(toggle('grid'))
button('spin').onclick = () => viewer?.spin(toggle('spin'))
button('reset').onclick = () => viewer?.reset()
button('expand').onclick = () => el('viewport').classList.toggle('wide', toggle('expand'))
for (const id of modes) button(id).onclick = () => mode(id)
window.onkeydown = (e) => {
  if (e.key === 'Escape' && el('viewport').classList.contains('wide')) button('expand').click()
}

async function start() {
  try {
    viewer = createViewer(el('view'), el('axis'))
  } catch {
    hint.textContent = 'Enable WebGL 2 to preview the model. GLB export is still available.'
  }
  const adapter = await navigator.gpu
    ?.requestAdapter({ powerPreference: 'high-performance' })
    .catch(() => null)
  ready = !!adapter && adapter.limits.maxStorageBufferBindingSize >= 512 * 1024 ** 2
  el('gpu-label').textContent = ready ? 'WebGPU ready' : 'GPU unavailable'
  document.querySelector('.gpu')!.classList.toggle('ok', ready)
  if (!ready)
    el('first').textContent = 'Use desktop Chrome with WebGPU and at least 512 MiB per storage buffer.'
  else if (import.meta.env.VITE_MODEL_BASE) el('first').textContent = '512 px · Local model files'
  else {
    const textures = input('color')
    const estimate = () => {
      const geometry =
        models.dino.size + models.ss.size + models.ssdec.size + models.shape.size + models.shapedec.size
      const bytes = geometry + (textures.checked ? models.tex.size + models.texdec.size : 0)
      el('first').textContent = 'First download · ' + (bytes / 1e9).toFixed(2) + ' GB'
    }
    textures.addEventListener('change', estimate)
    estimate()
  }
  enable()
  try {
    const blob = await fetch('./scout.png').then((r) => r.blob())
    if (!sourceVersion) await setImage(new File([blob], 'Scout.png', { type: 'image/png' }))
    const { scene } = await new GLTFLoader().loadAsync('./scout.glb')
    const object = scene.getObjectByProperty('isMesh', true) as Mesh & Asset
    if (!current) show(object, 'Scout', 'Example')
    else disposeAsset(object)
  } catch (e) {
    console.error(e)
    hint.textContent = 'Generate a model to preview it here.'
  }
}
void start()
