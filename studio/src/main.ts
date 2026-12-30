import './style.css'
import { soundStudio } from './sound'
import { desktop, models, submit, localPng, recoverPending, type Model } from './local'
import {
  AudioLines,
  Mic,
  ArrowRight,
  Settings2,
  PersonStanding,
  ScanLine,
  Undo2,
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
import type { Take } from './motion'
import type { Job, Reply } from './inference'
import { CharacterRig, facing, names } from './rig'
import type { Vector3 } from 'three'
import { importCharacter, exportModel, assetFor, disposeAsset, type Asset } from './geometry'
import { createViewer } from './viewer'
import { checkpoints, defaultProfile, profile } from './checkpoints'

createIcons({
  icons: {
    AudioLines,
    Mic,
    ArrowRight,
    Settings2,
    PersonStanding,
    ScanLine,
    Undo2,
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
let worker: Pick<Worker, 'terminate'> | null = null
const imageSource = el<HTMLSelectElement>('image-model')
const localImage = () => ['triposr', 'native'].includes(imageSource.value)
const catalog = el<HTMLDialogElement>('catalog')
let choices: Model[] = []
let audioBusy = false
let audioTab: 'fx' | 'voice' | null = null
const sound = soundStudio(
  (task) => openSetup(task),
  (busy) => {
    audioBusy = busy
    enable()
  },
)
const labels: Record<string, string> = {
  triposr: 'Quick preview',
  native: 'Native PBR · Test',
  kimodo: 'Text · Kimodo',
  unimate: 'Text · UniMate',
  pose: 'Reference photo · MotionBricks',
}
function audioWorkspace(tab: 'fx' | 'voice' | null) {
  if (audioBusy || rigBusy || worker) return
  if (playing) play.click()
  if (tab && button('spin').getAttribute('aria-pressed') === 'true') button('spin').click()
  audioTab = tab
  sound.select(tab)
  el('audio-view').hidden = !tab
  el('viewport').hidden = !!tab
  el('create-panel').hidden = !!tab || rigMode
  el('rig-panel').hidden = !!tab || !rigMode
  save.hidden = !!tab
  btnWav.hidden = !tab
  for (const id of ['create', 'rig', 'voice', 'fx'])
    button(id + '-tab').setAttribute('aria-pressed', String(id === (tab ?? (rigMode ? 'rig' : 'create'))))
  error()
  document.querySelector('aside')!.scrollTop = 0
}
const btnWav = button('wav')
button('fx-tab').onclick = () => audioWorkspace('fx')
button('voice-tab').onclick = () => audioWorkspace('voice')
button('to-rig').onclick = () => workspace(true)
button('setup-image').onclick = () => openSetup('image')
button('setup-motion').onclick = () => openSetup('motion')

function remember(key: string, value: string) {
  try {
    localStorage.setItem('studio.' + key, value)
  } catch {}
}
function restore(select: HTMLSelectElement, key: string, fallback: string) {
  let saved = ''
  try {
    saved = localStorage.getItem('studio.' + key) ?? ''
  } catch {}
  select.value = Array.from(select.options).some((o) => o.value === saved)
    ? saved
    : Array.from(select.options).some((o) => o.value === fallback)
      ? fallback
      : select.options[0].value
}
function updateProviders() {
  const previousImage = imageSource.value,
    previousMotion = motionSource.value
  for (const select of [imageSource, motionSource])
    select.querySelectorAll('[data-local]').forEach((o) => o.remove())
  sound.configure(choices)
  for (const m of choices) {
    if (!m.installed || !m.supported || m.id === 'trellis' || m.task === 'voice' || m.task === 'fx') continue
    const option = new Option(labels[m.id] ?? m.name, m.id)
    option.dataset.local = 'true'
    ;(m.task === 'image' ? imageSource : motionSource).add(option)
  }
  button('setup-motion').hidden = choices.some(
    (m) => m.task === 'motion' && m.installed && m.supported && m.id !== 'pose',
  )
  imageSource.hidden = !choices.some((m) => m.task === 'image' && m.installed)
  el('browser-chip').hidden = true
  const dense = choices.some((m) => m.id === 'trellis' && m.installed)
  imageSource.options[0].disabled = !dense
  restore(imageSource, 'image', previousImage)
  if (!dense) imageSource.selectedIndex = imageSource.options.length > 1 ? 1 : 0
  restore(
    motionSource,
    'motion',
    previousMotion === 'builtin'
      ? (choices.find((m) => m.id === 'kimodo' && m.installed && m.supported)?.id ??
          choices.find((m) => m.task === 'motion' && m.installed && m.supported)?.id ??
          'builtin')
      : previousMotion,
  )
  updateProvider()
  selectSource()
}
function updateProvider() {
  const missing = imageSource.options[0].disabled && !localImage()
  el('first').hidden = missing
  el('setup-image').hidden = !desktop || (!missing && (localImage() || ready))
  el('quality-note').textContent = localImage()
    ? ''
    : missing
      ? 'Install Quick preview for CPU or High detail for WebGPU.'
      : 'TRELLIS.2 · Detailed mesh with optional UVs and PBR textures.'
  el('trellis-controls').hidden = localImage() || missing
  el('tripo-note').hidden = imageSource.value !== 'triposr'
  el('native-note').hidden = imageSource.value !== 'native'
  updateEstimate()
  enable()
}
imageSource.onchange = () => {
  remember('image', imageSource.value)
  error()
  updateProvider()
}
let installing = false
function drawCatalog() {
  deviceNote()
  const list = el('choices')
  list.replaceChildren()
  for (const task of ['image', 'motion', 'fx', 'voice']) {
    const title = document.createElement('h3')
    title.id = 'setup-' + task + '-heading'
    title.textContent =
      task === 'image'
        ? 'Image to 3D'
        : task === 'motion'
          ? 'Character animation'
          : task === 'fx'
            ? 'Sound effects'
            : 'Character voice'
    list.append(title)
    for (const m of choices.filter((c) => c.task === task && (c.id !== 'pose' || c.installed))) {
      const row = document.createElement('div'),
        text = document.createElement('div'),
        name = document.createElement('strong'),
        note = document.createElement('small')
      row.className = 'row choice'
      const purposes: Record<string, string> = {
        trellis: 'High detail',
        triposr: 'Quick preview',
        kimodo: 'Text to motion',
        unimate: 'Text to motion',
        native: 'Experimental',
        ming: 'Voice samples',
      }
      name.textContent = (purposes[m.id] ? purposes[m.id] + ' · ' : '') + m.name
      if (m.installed && m.supported) {
        const state = document.createElement('span')
        state.className = 'state'
        state.textContent =
          m.id === 'trellis' && !ready
            ? 'Needs WebGPU'
            : m.task === 'voice' || (m.task === 'image' ? imageSource : motionSource).value === m.id
              ? 'Selected'
              : 'Installed'
        name.append(state)
      }
      note.textContent = [m.runtime, m.gb ? m.gb + ' GB' : '', m.note].filter(Boolean).join(' · ')
      text.append(name, note)
      row.append(text)
      const action = document.createElement('button')
      action.className = 'outline'
      action.disabled = installing || !m.installable
      action.textContent = !m.supported
        ? 'Unavailable'
        : m.installed
          ? m.installable
            ? 'Remove'
            : 'Installed'
          : m.id === 'native'
            ? 'Needs weights'
            : m.id === 'trellis'
              ? 'Install mirror'
              : 'Install'
      action.onclick = async () => {
        if (
          !window.confirm(
            m.installed
              ? 'Remove verified ' +
                  m.name +
                  ' weights from this computer? Environments, shared mask, Q8 files and exports will stay.'
              : 'Install ' + m.name + ' on this computer? About ' + m.gb + ' GB plus dependencies. ' + m.note,
          )
        )
          return
        installing = true
        drawCatalog()
        const status = el('install-status')
        status.textContent = m.installed ? 'Checking weights…' : 'Starting installation…'
        try {
          await submit(
            { provider: m.id, remove: m.installed },
            new AbortController().signal,
            (phase) => (status.textContent = (m.installed ? 'Removing' : phase) + ' · ' + m.name),
            'installs',
          )
          choices = await models()
          updateProviders()
          status.textContent = m.name + (m.installed ? ' weights removed.' : ' installed.')
        } catch (e) {
          status.textContent = String(e)
        } finally {
          installing = false
          drawCatalog()
        }
      }
      if (
        m.installed &&
        m.supported &&
        m.task !== 'voice' &&
        m.task !== 'fx' &&
        !(m.id === 'trellis' && !ready)
      ) {
        const target = m.task === 'image' ? imageSource : motionSource
        if (target.value !== m.id) {
          const use = document.createElement('button')
          use.textContent = 'Use'
          use.className = 'use-model'
          use.disabled = installing
          use.onclick = () => {
            target.value = m.id
            target.dispatchEvent(new Event('change'))
            catalog.close()
            workspace(m.task === 'motion')
          }
          row.append(use)
        }
      }
      if (!m.installed) action.classList.add('install-model')
      if (m.id === 'trellis' && !ready && !m.installed && !choices.some((c) => c.id === 'native')) {
        action.disabled = true
        action.textContent = 'Needs WebGPU'
      }
      if (m.installable || !m.installed) row.append(action)
      list.append(row)
    }
  }
}
button('models').onclick = () => openSetup()
function deviceNote() {
  const total = choices.reduce((sum, m) => sum + (m.installed ? m.gb || 0 : 0), 0)
  el('device-note').textContent = [
    choices.find((m) => m.id === 'ming')?.supported ? 'Apple Silicon' : 'Local computer',
    ready ? 'WebGPU ready' : 'WebGPU unavailable',
    '≈ ' + total.toFixed(1) + ' GB of installed weights',
  ].join(' · ')

  const apple = choices.some((m) => m.id === 'ming' && m.supported)
  el('recommendation').textContent =
    'Start with Quick preview for shapes. ' +
    (ready
      ? 'Choose High detail for textured assets. '
      : 'High detail requires browser hardware acceleration. ') +
    (apple
      ? 'Try Kimodo for animation and Ming for speech.'
      : 'UniMate can animate on CPU for noncommercial projects.')
}
function openSetup(task?: string) {
  drawCatalog()
  catalog.showModal()
  catalog.scrollTop = 0
  if (task) document.getElementById('setup-' + task + '-heading')?.scrollIntoView({ block: 'center' })
}
button('close-catalog').onclick = () => catalog.close()
let started = 0
let clock: number
let ready = false
let sourceVersion = 0

function error(text = '') {
  message.textContent = text
  message.hidden = !text
}
function enable() {
  button('rig-tab').disabled = !!worker || !viewer || rigBusy
  button('create-tab').disabled = rigBusy
  button('open-glb').disabled = rigBusy
  button('fit').disabled = rigBusy || !current
  facingSelect.disabled = rigBusy || !current
  save.disabled = !current || rigBusy || (rigMode && !rig)
  button('models').disabled = !!worker || rigBusy || audioBusy
  for (const id of ['voice-tab', 'fx-tab']) button(id).disabled = !!worker || rigBusy || audioBusy
  if (audioBusy) button('create-tab').disabled = button('rig-tab').disabled = true
  button('to-rig').disabled = !!worker || !current || !viewer
  button('setup-image').disabled = !!worker
  generate.disabled = !worker && !((localImage() || (ready && !imageSource.options[0].disabled)) && file)
  for (const id of [
    'image-model',
    'profile',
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
  resetPlayback()
  rig?.dispose()
  rig = undefined
  updateClips()
  historyJoints = []
  facingSelect.value = String(facing(asset))
  buttonsForRig()
  if (current) disposeAsset(current)
  current = asset
  const g = asset.geometry
  viewer?.setModel(asset)
  modelName = name
  const hasColor =
    Array.isArray(asset.material) ||
    !!asset.material.map ||
    asset.material.vertexColors ||
    badge === 'Imported'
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
  enable()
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
  if (!file || (!localImage() && (!ready || !input('seed').reportValidity()))) return
  const job: Job = {
    profile: profile(weights.value),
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
    if (localImage()) {
      const controller = new AbortController()
      worker = { terminate: () => controller.abort() }
      enable()
      const signal = controller.signal
      const status = (s: string) => {
        if (!signal.aborted) el('stage').textContent = s
      }
      void (async () => {
        try {
          status('Preparing image')
          const png = await localPng(job.image, job.removeBackground, status)
          const result = await submit(
            png,
            signal,
            status,
            imageSource.value === 'native' ? 'native' : 'triposr',
          )
          const asset = await importCharacter(new File([result], name + '.glb'))
          if (signal.aborted) {
            disposeAsset(asset)
            return
          }
          finish()
          show(
            asset,
            name,
            (imageSource.value === 'triposr' ? 'TripoSR' : 'TRELLIS.2 native') +
              ' · ' +
              ((performance.now() - started) / 1000).toFixed(1) +
              ' s',
          )
        } catch (e) {
          if (!signal.aborted) {
            finish()
            error(String(e))
          }
        }
      })()
      return
    }
    const browserWorker = new Worker(new URL('./inference.worker.ts', import.meta.url), { type: 'module' })
    worker = browserWorker
    enable()
    browserWorker.onmessage = ({ data }: MessageEvent<Reply>) => {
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
      window.dispatchEvent(
        new CustomEvent('trellis:complete', {
          detail: { ...data.mesh.timings, peakStorageBytes: data.mesh.peakStorageBytes },
        }),
      )
      if (matchMedia('(max-width:760px)').matches) el('viewport').scrollIntoView()
    }
    browserWorker.onerror = (event) => {
      finish()
      error(event.message || 'The inference worker stopped. Close other GPU-heavy tabs and retry.')
    }
    browserWorker.postMessage(job)
  } catch (e) {
    finish()
    error(String(e))
  }
}

save.onclick = async () => {
  if (!current || rigBusy) return
  save.disabled = true
  try {
    const link = document.createElement('a')
    link.download = modelName + (rigMode ? '-rigged' : '') + '.glb'
    link.href = URL.createObjectURL(
      rigMode && rig ? await rig.export(modelName) : await exportModel(current, modelName),
    )
    link.click()
    window.setTimeout(() => URL.revokeObjectURL(link.href), 30_000)
  } catch {
    error('Could not export the mesh. Free some browser memory and retry.')
  } finally {
    enable()
  }
}
button('pick').onclick = button('upload').onclick = () => pick.click()
button('clear').onclick = () => void setImage(null)
pick.onchange = () => {
  if (pick.files?.length) void setImage(pick.files[0])
}
window.addEventListener('paste', (e) => {
  const f = e.clipboardData?.files[0]
  if (f && !audioTab) void setImage(f)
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
  const f = e.dataTransfer?.files[0]
  if (f && !worker && !rigBusy && !audioBusy) {
    if (audioTab) audioWorkspace(null)
    if (/\.glb$/i.test(f.name)) void openCharacter(f)
    else {
      workspace(false)
      void setImage(f)
    }
  }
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

const facingSelect = el<HTMLSelectElement>('facing')
const motion = el<HTMLSelectElement>('motion')
const joint = el<HTMLSelectElement>('joint')
const binding = el<HTMLSelectElement>('binding')
const fields = ['joint-x', 'joint-y', 'joint-z'].map(input)
const bones = input('show-bones')
const play = button('play')
const rigStatus = el('rig-status')
let rig: CharacterRig | undefined
let rigMode = false,
  rigBusy = false,
  playing = false
let historyJoints: Vector3[][] = []
let before: Vector3[] | undefined
for (const [i, name] of names.entries())
  joint.add(new Option(name.replace(/([a-z])([A-Z])/g, '$1 $2'), String(i)))

function buttonsForRig() {
  el<HTMLFieldSetElement>('rig-options').disabled = !rig || rigBusy
  const moving = !!motion.value
  binding.disabled = joint.disabled = input('mirror').disabled = moving
  for (const f of fields) f.disabled = moving
  button('undo').disabled = moving || !historyJoints.length
  play.disabled = !moving
  play.textContent = playing ? 'Pause' : 'Play'
  button('fit').querySelector('span')!.textContent = rig ? 'Refit skeleton' : 'Auto-fit skeleton'
  if (!rigBusy)
    rigStatus.textContent = rig ? '17 joints bound · Local rig' : 'Open a GLB or fit the current model.'
  save.lastChild!.textContent = rigMode ? 'Export rig' : 'Export GLB'
  enable()
}

function coordinates() {
  if (!rig) return
  const p = rig.joints[Number(joint.value)]
  fields.forEach((f, i) => (f.value = String(Number(((100 * p.getComponent(i)) / rig!.height).toFixed(2)))))
}
function resetPlayback() {
  motion.value = ''
  playing = false
  bones.checked = true
  viewer?.motion('', false)
  viewer?.bones(true)
}
function displayRig() {
  if (!rig || !viewer) return
  viewer.setModel({ geometry: rig.geometry, material: rig.source.material }, rig)
  viewer.select(Number(joint.value))
  coordinates()
}
function workspace(on: boolean, autoFit = true) {
  if (worker || rigBusy || audioBusy) return
  if (audioTab) audioWorkspace(null)
  if (on === rigMode) return
  document.querySelector('aside')!.scrollTop = 0
  rigMode = on
  error()
  el('create-panel').hidden = on
  el('rig-panel').hidden = !on
  button('create-tab').setAttribute('aria-pressed', String(!on))
  button('rig-tab').setAttribute('aria-pressed', String(on))
  resetPlayback()
  if (on) {
    if (rig) displayRig()
    else if (current && autoFit) void fit()
  } else if (current) viewer?.setModel(current)
  buttonsForRig()
}
button('create-tab').onclick = () => workspace(false)
button('rig-tab').onclick = () => workspace(true)

async function fit() {
  if (!current || !viewer || rigBusy) return
  rigBusy = true
  error()
  rigStatus.textContent = 'Fitting joints and binding vertices…'
  buttonsForRig()
  try {
    await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()))
    const next = await CharacterRig.create(current, Number(facingSelect.value), binding.value === 'rigid')
    next.setMotion(rig?.extra)
    resetPlayback()
    rig?.dispose()
    rig = next
    updateClips()
    joint.value = '0'
    historyJoints = []
    before = undefined
    displayRig()
  } catch (e) {
    error(String(e))
  } finally {
    rigBusy = false
    buttonsForRig()
  }
}
button('fit').onclick = () => void fit()
facingSelect.onchange = () => void fit()

async function openCharacter(f: File) {
  if (worker || rigBusy || !viewer) return
  workspace(true, false)
  rigBusy = true
  error()
  rigStatus.textContent = 'Opening local GLB…'
  buttonsForRig()
  try {
    const asset = await importCharacter(f)
    show(asset, f.name.replace(/\.glb$/i, '') || 'Character', 'Imported')
  } catch (e) {
    error(e instanceof Error ? e.message : 'Could not load this GLB.')
    return
  } finally {
    rigBusy = false
    buttonsForRig()
  }
  await fit()
}
button('open-glb').onclick = () => input('glb').click()
input('glb').onchange = () => {
  const f = input('glb').files?.[0]
  input('glb').value = ''
  if (f) void openCharacter(f)
}
function rebind() {
  if (!rig) return
  rig.bind(binding.value === 'rigid')
  viewer?.rebind()
  coordinates()
  buttonsForRig()
}
function editJoint(index: number, p: Vector3, commit: boolean) {
  if (!rig || rigBusy || motion.value) return
  before ??= rig.joints.map((v) => v.clone())
  joint.value = String(index)
  const dst = rig.joints[index]
  const changed = !p.equals(dst)
  dst.copy(p)
  fields.forEach((f, i) =>
    dst.setComponent(
      i,
      Math.min(
        (Number(f.max) * rig!.height) / 100,
        Math.max((Number(f.min) * rig!.height) / 100, dst.getComponent(i)),
      ),
    ),
  )
  if (changed && input('mirror').checked && index >= 5) {
    const other = index + ((index - 5) % 6 < 3 ? 3 : -3)
    rig.joints[other].set(-dst.x, dst.y, dst.z)
  }
  coordinates()
  if (commit) {
    const old = before
    before = undefined
    if (!rig.joints.every((v, i) => v.equals(old[i]))) {
      historyJoints.push(old)
      if (historyJoints.length > 50) historyJoints.shift()
      rebind()
    }
  }
}
button('undo').onclick = () => {
  const previous = historyJoints.pop()
  if (!previous || !rig) return
  rig.joints.forEach((v, i) => v.copy(previous[i]))
  rebind()
}
binding.onchange = rebind
joint.onchange = () => {
  viewer?.select(Number(joint.value))
  coordinates()
}
fields.forEach(
  (f, i) =>
    (f.onchange = () => {
      if (!rig || !Number.isFinite(f.valueAsNumber)) return coordinates()
      const k = Number(joint.value)
      editJoint(k, rig.joints[k].clone().setComponent(i, (f.valueAsNumber * rig.height) / 100), true)
    }),
)
bones.onchange = () => viewer?.bones(bones.checked)
motion.onchange = () => previewMotion()
function previewMotion(paused = false) {
  playing = !!motion.value && !paused
  bones.checked = !motion.value
  viewer?.bones(bones.checked)
  viewer?.motion(motion.value, playing)
  buttonsForRig()
}
play.onclick = () => {
  playing = !playing
  viewer?.motion(motion.value, playing)
  buttonsForRig()
}

const motionSource = el<HTMLSelectElement>('motion-source')
const generateLoop = input('generate-loop')
let take: Take | undefined

function applyTake(next: Take) {
  if (!rig) return
  resetPlayback()
  const clip = rig.setMotion(next.source)!
  take = next
  updateClips()
  motion.value = clip.name
  previewMotion()
  motion.scrollIntoView({ block: 'nearest' })
}

button('save-bvh').onclick = () => {
  if (!take) return
  const link = document.createElement('a')
  link.download = modelName + (take.loop ? '-loop.bvh' : '-motion.bvh')
  link.href = URL.createObjectURL(take.file)
  link.click()
  window.setTimeout(() => URL.revokeObjectURL(link.href), 30_000)
}

function updateClips() {
  const extra = rig?.extra && rig.clips.at(-1)
  motion.querySelector('[data-extra]')?.remove()
  if (extra) {
    const option = new Option(extra.name, extra.name)
    option.dataset.extra = 'true'
    motion.add(option)
  }
  el('clip-count').textContent = (rig?.clips.length ?? 5) + ' clips'
  el('extra-actions').hidden = !extra
  if (!extra) take = undefined
  el('motion-note').textContent = extra
    ? extra.duration.toFixed(2) +
      ' s · Export includes all six clips. Adding another motion replaces the extra clip.'
    : 'Export includes the skeleton, materials and all five looping clips.'
}
motionSource.onchange = () => {
  remember('motion', motionSource.value)
  selectSource()
}
selectSource()
function selectSource() {
  const source = motionSource.value
  error()
  el('motion-import').hidden = source !== 'bvh'
  el('motion-photo').hidden = source !== 'pose'
  el('motion-generate').hidden = source === 'pose' || source === 'builtin' || source === 'bvh'
  button('make-motion').hidden = source === 'builtin' || source === 'bvh'
  el('duration-field').hidden = source !== 'kimodo'
  el('loop-options').hidden = !choices.some((m) => m.id === source && m.loop !== 'none')
  el('loop-info').textContent =
    source === 'kimodo'
      ? 'Experimental. Kimodo can cut out most of an action. Check the duration and try another seed if needed.'
      : 'Experimental. UniMate matches endpoint poses. Check timing and foot contact before exporting.'
  el('motion-cost').textContent =
    source === 'kimodo'
      ? 'Metal · Qwen · 30 fps. Only your prompt and settings go to local Kimodo.'
      : source === 'custom'
        ? 'Only the prompt goes to your configured local command.'
        : '30 fps · Noncommercial weights. Only your prompt and 17 joints go to local UniMate.'
}
button('remove-motion').onclick = () => {
  resetPlayback()
  rig?.setMotion()
  updateClips()
  buttonsForRig()
  error()
}
button('open-bvh').onclick = () => input('bvh').click()
input('bvh').onchange = () => {
  const file = input('bvh').files?.[0]
  input('bvh').value = ''
  if (file) void addMotion(file)
}
button('make-motion').onclick = () => void addMotion()

async function addMotion(file?: File) {
  if (!rig || rigBusy) return
  const provider = motionSource.value
  const photo = provider === 'pose' && !file ? input('pose-photo').files?.[0] : undefined
  if (!file && provider === 'pose' && !photo) return error('Choose a full-body reference first.')
  const prompt = photo ? 'Reference pose' : input('prompt').value.trim()
  const loop = !file && !el('loop-options').hidden && generateLoop.checked
  if (!file && ['unimate', 'kimodo'].includes(provider) && !input('motion-seed').reportValidity()) return
  if (!file && !prompt) return error('Describe the motion first.')
  const controller = new AbortController()
  const cancel = button('cancel-motion')
  cancel.hidden = !!file
  const start = performance.now()
  function timer() {
    cancel.textContent = 'Cancel motion · ' + Math.floor((performance.now() - start) / 1000) + ' s'
  }
  timer()
  const interval = window.setInterval(timer, 1000)
  cancel.onclick = () => controller.abort()
  rigBusy = true
  rigStatus.textContent = file
    ? 'Reading BVH…'
    : loop
      ? 'Generating reference and loop…'
      : 'Generating local motion…'
  error()
  buttonsForRig()
  if (!file) cancel.scrollIntoView({ block: 'nearest' })
  try {
    const { prepareTake, motionLimit } = await import('./motion')
    let text
    if (file) {
      if (file.size > motionLimit) throw Error('Choose a BVH up to 8 MiB.')
      text = await file.text()
    } else {
      const pose = photo ? await (await import('./reference')).extractPose(photo) : undefined
      const response = await submit(
        {
          provider,
          pose,
          prompt,
          seed: ['unimate', 'kimodo'].includes(provider) ? input('motion-seed').valueAsNumber : undefined,
          loop: loop || undefined,
          duration: provider === 'kimodo' ? Number(input('duration').value) : undefined,
          joints: provider === 'unimate' ? rig.joints.map((j) => j.toArray()) : undefined,
        },
        controller.signal,
        (phase) => (rigStatus.textContent = phase + ' · ' + motionSource.selectedOptions[0].text),
      )
      text = await response.text()
    }
    const next = prepareTake(text, file ? file.name.replace(/\.bvh$/i, '') : prompt, file, loop)
    applyTake(next)
  } catch (e) {
    if (!controller.signal.aborted) error(e instanceof Error ? e.message : 'Could not add motion.')
  } finally {
    window.clearInterval(interval)
    cancel.hidden = true
    cancel.onclick = null
    rigBusy = false
    buttonsForRig()
  }
}

const weights = el<HTMLSelectElement>('profile')
const preference = 'trellis.weights.' + defaultProfile
weights.value = defaultProfile
try {
  weights.value = profile(localStorage.getItem(preference) ?? defaultProfile)
} catch {
  /* Private storage may be disabled. */
}
weights.onchange = () => {
  try {
    localStorage.setItem(preference, weights.value)
  } catch {
    /* Keep the selection for this page. */
  }
  updateEstimate()
  error()
}
input('color').onchange = updateEstimate
function updateEstimate() {
  const { models } = checkpoints(profile(weights.value))
  const geometry =
    models.dino.size + models.ss.size + models.ssdec.size + models.shape.size + models.shapedec.size
  const pbr = models.tex.size + models.texdec.size
  const textured = input('color').checked
  const gb = (bytes: number) => (bytes / 1e9).toFixed(2) + ' GB'
  el('geometry-size').textContent = gb(geometry)
  el('texture-size').textContent = gb(pbr)
  const note = el('profile-note')
  note.textContent =
    weights.value === 'q8-all'
      ? 'Experimental. Smaller download, but shapes and colors can change.'
      : weights.value === 'q8'
        ? textured
          ? 'Original geometry with smaller texture weights.'
          : 'Uses original weights with PBR off.'
        : ''
  note.hidden = !note.textContent
  el('first').textContent = localImage()
    ? imageSource.selectedOptions[0].text + ' · Installed locally'
    : imageSource.options[0].disabled
      ? 'Choose a model in Setup to start.'
      : ready
        ? (desktop || import.meta.env.VITE_MODEL_BASE ? 'Local weights · ' : 'First download · ') +
          gb(geometry + (textured ? pbr : 0))
        : 'Generation needs WebGPU with 512 MiB per buffer. You can still rig a GLB with WebGL 2.'
}

async function start() {
  try {
    viewer = createViewer(el('view'), el('axis'))
    viewer.onEdit(editJoint)
  } catch {
    hint.textContent = 'Enable WebGL 2 to preview the model. GLB export is still available.'
  }
  if (desktop) {
    el<HTMLDetailsElement>('trellis-controls').open = false
    el('weight-help').hidden = true
    el('local-help').hidden = false
    try {
      choices = await models()
      updateProviders()
      button('models').hidden = false
      recoverPending(button('recover'))
    } catch (e) {
      error('Local service unavailable. ' + String(e))
    }
  }
  const adapter = await navigator.gpu
    ?.requestAdapter({ powerPreference: 'high-performance' })
    .catch(() => null)
  ready = !!adapter && adapter.limits.maxStorageBufferBindingSize >= 512 * 1024 ** 2
  el('gpu-label').textContent = desktop ? 'Local studio' : ready ? 'WebGPU ready' : 'WebGPU unavailable'
  document.querySelector('.gpu')!.classList.toggle('ok', ready || (desktop && choices.length > 0))
  if (desktop && !ready && !localImage() && choices.some((m) => m.id === 'triposr' && m.installed)) {
    let stored = false
    try {
      stored = !!localStorage.getItem('studio.image')
    } catch {}
    if (!stored) imageSource.value = 'triposr'
  }
  updateProvider()
  if (location.hash === '#voice' || location.hash === '#fx' || location.hash === '#sfx')
    audioWorkspace(location.hash === '#voice' ? 'voice' : 'fx')
  if (location.hash === '#sfx') button('fx-ai').click()
  if (viewer && location.hash === '#rig') workspace(true)
  try {
    const blob = await fetch('./scout.png').then((r) => r.blob())
    if (!sourceVersion) await setImage(new File([blob], 'Scout.png', { type: 'image/png' }))
    const { scene } = await new GLTFLoader().loadAsync('./scout.glb')
    const object = scene.getObjectByProperty('isMesh', true) as Mesh & Asset
    if (!current) {
      show(object, 'Scout', 'Example')
      if (rigMode && !rigBusy) void fit()
    } else disposeAsset(object)
  } catch (e) {
    console.error(e)
    hint.textContent = 'Generate a model to preview it here.'
  }
}
void start()
