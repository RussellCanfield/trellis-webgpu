import { generation } from './progress'
import { effects, synth, type Effect } from './effects'
import { desktop, submit, type Model } from './local'

type Tab = 'fx' | 'voice'
type Clip = { name: string; file: Blob; detail: string }
export function soundStudio(
  error: (text?: string) => void,
  openSetup: (task: Tab) => void,
  lock: (busy: boolean) => void,
) {
  const byId = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T
  const btn = (id: string) => byId<HTMLButtonElement>(id)
  const field = (id: string) => byId<HTMLInputElement>(id)
  const player = byId<HTMLAudioElement>('listen')
  const wave = byId<HTMLCanvasElement>('wave')
  const clips: Record<Tab, Clip[]> = { fx: [], voice: [] }
  let tab: Tab = 'fx',
    url = '',
    active: Clip | undefined,
    controller: AbortController | undefined
  let ming: Model | undefined
  let seed = 42
  let samples = new Float32Array(0)
  const voice = field('speaker')
  function draw() {
    const ctx = wave.getContext('2d')!
    const w = wave.width,
      h = wave.height
    ctx.clearRect(0, 0, w, h)
    const progress = tools.hidden
      ? player.currentTime / (player.duration || 1)
      : (start + player.currentTime * 1000) / lengthMs
    for (let x = 0; x < w; x += 6) {
      let peak = 0
      for (let i = Math.floor((x / w) * samples.length); i < Math.floor(((x + 6) / w) * samples.length); i++)
        peak = Math.max(peak, Math.abs(samples[i]))
      const size = Math.max(3, h * peak)
      ctx.fillStyle = x / w < progress ? '#92eadb' : '#99afff'
      ctx.fillRect(x, (h - size) / 2, 4, size)
    }
    byId('playhead').textContent =
      player.currentTime.toFixed(2) + ' / ' + (player.duration || 0).toFixed(2) + ' s'
  }
  const tools = byId('trim-tools')
  const bounds = byId('bounds')
  const handles = bounds.querySelectorAll('input')
  const times = tools.querySelectorAll('input')
  let lengthMs = 0,
    start = 0,
    end = 0
  let source: ArrayBuffer
  let previewFile: Blob
  function listen(file: Blob) {
    player.pause()
    URL.revokeObjectURL(url)
    previewFile = file
    player.src = url = URL.createObjectURL(file)
  }
  // Both effect generators emit canonical 44.1 kHz PCM16 WAVs. Copy whole
  // interleaved frames without resampling, decoding or re-encoding the audio.
  function previewTrim() {
    const header = source.slice(0, 44)
    const view = new DataView(header)
    const stride = view.getUint16(32, true)
    const offset = (ms: number) => 44 + Math.round(ms * 44.1) * stride
    const pcm = source.slice(offset(start), end === lengthMs ? source.byteLength : offset(end))
    view.setUint32(4, 36 + pcm.byteLength, true)
    view.setUint32(40, pcm.byteLength, true)
    listen(new Blob([header, pcm], { type: 'audio/wav' }))
  }
  function selection() {
    for (const [i, ms] of [start, end].entries()) {
      handles[i].value = String(ms)
      times[i].value = (ms / 1000).toFixed(3)
    }
    bounds.style.setProperty('--start', (100 * start) / lengthMs + '%')
    bounds.style.setProperty('--end', (100 * end) / lengthMs + '%')
    btn('keep-trim').disabled = start === 0 && end === lengthMs
  }
  handles.forEach((handle, i) => {
    function move(ms: number) {
      if (i === 0) start = Math.max(0, Math.min(end - 1, ms))
      else end = Math.min(lengthMs, Math.max(start + 1, ms))
      selection()
    }
    handle.oninput = () => {
      player.pause()
      move(handle.valueAsNumber)
    }
    handle.onchange = previewTrim
    times[i].onchange = () => {
      const ms = Math.round(times[i].valueAsNumber * 1000)
      if (Number.isFinite(ms)) move(ms)
      else selection()
      previewTrim()
    }
  })
  btn('trim').onclick = () => {
    player.pause()
    start = 0
    end = lengthMs
    handles.forEach((handle) => (handle.max = String(lengthMs)))
    times.forEach((time) => (time.max = String(lengthMs / 1000)))
    selection()
    tools.hidden = bounds.hidden = false
    btn('trim').hidden = true
  }
  btn('cancel-trim').onclick = () => show(active)
  btn('keep-trim').onclick = () => {
    if (!active) return
    add('fx', {
      name: active.name + ' · Trim',
      detail: ((end - start) / 1000).toFixed(3) + ' s · Trimmed',
      file: previewFile,
    })
  }
  player.ontimeupdate = player.onloadedmetadata = draw
  wave.onclick = (e) => {
    if (!player.duration) return
    const fraction = e.offsetX / wave.clientWidth
    const position = tools.hidden ? fraction : (fraction * lengthMs - start) / (end - start)
    player.currentTime = player.duration * Math.max(0, Math.min(1, position))
  }
  function show(clip?: Clip) {
    player.pause()
    tools.hidden = bounds.hidden = btn('trim').hidden = true
    active = clip
    byId('wave-panel').hidden = !clip
    byId('empty-sound').hidden = !!clip
    btn('wav').disabled = !clip
    const list = byId('takes')
    list.replaceChildren()
    for (const item of clips[tab]) {
      const b = document.createElement('button')
      const label = document.createElement('strong'),
        info = document.createElement('small')
      label.textContent = item.name
      info.textContent = item.detail
      b.append(label, info)
      b.setAttribute('aria-pressed', String(item === active))
      b.onclick = () => show(item)
      list.append(b)
    }
    if (!clip) {
      URL.revokeObjectURL(url)
      player.removeAttribute('src')
      player.load()
      byId('empty-sound').textContent =
        tab === 'voice' ? 'Loading Scout’s sample…' : 'Create a take to hear it here.'
      return
    }
    listen(clip.file)
    byId('sound-title').textContent = clip.name
    byId('sound-detail').textContent = clip.detail
    void clip.file.arrayBuffer().then((data) => {
      // Workers emit interleaved PCM16. Plot peaks across both stereo channels.
      if (active !== clip) return
      const header = new DataView(data)
      const stride = header.getUint16(32, true)
      if (
        tab === 'fx' &&
        header.getUint32(36) === 0x64617461 &&
        header.getUint16(20, true) === 1 &&
        header.getUint32(24, true) === 44100 &&
        header.getUint16(34, true) === 16 &&
        (stride === 2 || stride === 4)
      ) {
        source = data
        lengthMs = Math.round((data.byteLength - 44) / stride / 44.1)
        btn('trim').hidden = lengthMs < 2
      }
      samples = Float32Array.from(new Int16Array(data, 44), (n) => n / 32768)
      draw()
    })
  }
  function add(type: Tab, clip: Clip) {
    const bank = clips[type]
    bank.unshift(clip)
    // Keep the source when trimming the oldest take in a full session.
    if (bank.length > 12) bank.splice(bank[12] === active && !tools.hidden ? 11 : 12, 1)
    if (tab === type) show(clip)
  }
  const kind = byId<HTMLSelectElement>('effect')
  effects.forEach((value) => kind.add(new Option(value, value)))
  function render() {
    const duration = field('length').valueAsNumber
    const pitch = field('pitch').valueAsNumber
    const grit = field('grit').valueAsNumber
    add('fx', {
      name: kind.value + ' ' + String(seed),
      detail: duration + ' s · ' + pitch + ' st · ' + grit + '% texture',
      file: synth(kind.value as Effect, duration, pitch, grit, seed),
    })
  }
  for (const [id, unit] of [
    ['length', ' s'],
    ['pitch', ' st'],
    ['grit', '%'],
  ]) {
    const update = () => (byId(id + '-value').textContent = field(id).value + unit)
    field(id).oninput = update
    update()
  }
  kind.onchange = () => {
    field('length').value = String([0.45, 0.5, 0.65, 0.35, 0.3, 0.36, 1.6, 0.1][kind.selectedIndex])
    field('length').dispatchEvent(new Event('input'))
  }
  btn('render-fx').onclick = () => {
    seed++
    render()
    void player.play().catch(() => {})
  }
  btn('wav').onclick = () => {
    if (!active) return
    const link = document.createElement('a')
    link.href = url
    link.download =
      active.name
        .replace(/[^\p{L}\d _-]/gu, '')
        .trim()
        .slice(0, 60) + '.wav'
    link.click()
  }
  voice.onchange = () => {
    byId('direction').hidden = voice.value !== 'design'
  }
  const line = field('line')
  line.oninput = () => (byId('count').textContent = line.value.length + ' / 220')
  line.dispatchEvent(new Event('input'))
  for (const id of ['speaker', 'language']) {
    const select = byId<HTMLSelectElement>(id)
    try {
      const saved = localStorage.getItem('studio.' + id)
      if (saved && Array.from(select.options).some((o) => o.value === saved)) select.value = saved
    } catch {}
    select.addEventListener('change', () => {
      try {
        localStorage.setItem('studio.' + id, select.value)
      } catch {}
    })
  }
  voice.dispatchEvent(new Event('change'))
  let sfx: Model | undefined
  let sampleLoaded = false
  const description = field('fx-description'),
    seconds = field('fx-seconds'),
    fxSeed = field('fx-seed')
  const fxButton = btn('generate-fx')
  seconds.oninput = () => (byId('fx-time').textContent = seconds.value + ' s')
  btn('fx-random').onclick = () => {
    fxSeed.value = String(crypto.getRandomValues(new Uint32Array(1))[0])
  }
  function changeMode(ai: boolean) {
    byId('synth-form').hidden = ai
    byId('ai-form').hidden = !ai
    btn('fx-ai').setAttribute('aria-pressed', String(ai))
    btn('fx-synth').setAttribute('aria-pressed', String(!ai))
    error()
    if (ai && !sampleLoaded) {
      sampleLoaded = true
      void fetch('./shield.wav')
        .then((r) => {
          if (!r.ok) throw Error()
          return r.blob()
        })
        .then((file) => {
          const clip = { name: 'Sword on shield', detail: 'Sample · 3 s · Stereo · Seed 11', file }
          clips.fx.push(clip)
          if (tab === 'fx' && !byId('ai-form').hidden && !controller && clips.fx.length === 2) show(clip)
        })
        .catch(() => {
          sampleLoaded = false
        })
    }
  }
  btn('fx-ai').onclick = () => changeMode(true)
  btn('fx-synth').onclick = () => changeMode(false)
  fxButton.onclick = async () => {
    if (controller) return
    if (!sfx?.installed) return openSetup('fx')
    const prompt = description.value.trim().replace(/\s+/g, ' ')
    error()
    if (!prompt) {
      error('Describe the sound first.')
      return
    }
    if (!fxSeed.reportValidity()) return
    const duration = seconds.valueAsNumber,
      seed = fxSeed.valueAsNumber
    controller = new AbortController()
    const progress = generation(fxButton, sfx.name, () => controller?.abort())
    lock(true)
    update()
    try {
      const file = await submit(
        { provider: 'sfx', prompt, duration, seed },
        controller.signal,
        progress.report,
      )
      add('fx', { file, name: prompt.slice(0, 64), detail: duration + ' s · Stereo · Seed ' + seed })
    } catch (e) {
      if (!controller.signal.aborted) error(String(e))
    } finally {
      progress.finish()
      controller = undefined
      lock(false)
      update()
    }
  }
  function update() {
    for (const control of [description, seconds, fxSeed, btn('fx-synth'), btn('fx-ai'), btn('fx-random')])
      control.disabled = !!controller
    for (const id of ['line', 'speaker', 'language', 'direction-text']) field(id).disabled = !!controller
    for (const [model, action, status, label] of [
      [sfx, fxButton, 'fx-status', 'effect'],
      [ming, btn('render-voice'), 'voice-status', 'voice'],
    ] as const) {
      const enabled = model?.supported && (model.installed || model.installable)
      action.disabled = !enabled
      byId(status).hidden = !!controller
      action.querySelector('span')!.textContent = !enabled
        ? 'Preview only'
        : model.installed
          ? 'Generate ' + label
          : 'Set up ' + label + (model.gb ? ' · ' + model.gb + ' GB' : '')
      byId(status).textContent = !enabled
        ? desktop
          ? model?.note || 'Generation unavailable on this host.'
          : 'Open local Studio to generate audio.'
        : model.installed
          ? [model.name, model.runtime].filter(Boolean).join(' · ')
          : 'Preview the sample before installing ' + model.name + '.'
    }
  }
  btn('render-voice').onclick = async () => {
    if (controller) return
    if (!ming?.installed) return openSetup('voice')
    error()
    const style = field('direction-text').value.trim()
    const prompt = line.value.trim().replace(/\s+/g, ' ')
    if (!prompt || (voice.value === 'design' && !style)) {
      error('Enter a line and a voice description.')
      return
    }
    controller = new AbortController()
    const progress = generation(btn('render-voice'), ming.name, () => controller?.abort())
    lock(true)
    update()
    const speaker = voice.value
    try {
      const file = await submit(
        {
          provider: 'ming',
          prompt,
          voice: speaker,
          language: field('language').value,
          style: speaker === 'design' ? style : undefined,
        },
        controller.signal,
        progress.report,
      )
      add('voice', { file, name: prompt.slice(0, 64), detail: ming.name + ' · ' + speaker.replace('_', ' ') })
    } catch (e) {
      if (!controller.signal.aborted) error(String(e))
    } finally {
      progress.finish()
      controller = undefined
      lock(false)
      update()
    }
  }
  render()
  let preview = false
  return {
    configure(models: Model[]) {
      sfx = models.find((m) => m.id === 'sfx')
      ming = models.find((m) => m.id === 'ming')
      update()
    },
    select(next: Tab | null) {
      player.pause()
      byId('fx-panel').hidden = next !== 'fx'
      byId('voice-panel').hidden = next !== 'voice'
      error()
      if (!next) return
      tab = next

      show(clips[tab][0])
      update()
      if (next === 'voice' && !preview) {
        preview = true
        void fetch('./scout-voice.wav')
          .then((r) => {
            if (!r.ok) throw Error()
            return r.blob()
          })
          .then((file) => {
            const sample = { name: 'Scout online', detail: 'Sample · Ming 3.0 · US Emma', file }
            clips.voice.push(sample)
            if (tab === 'voice' && !active) show(sample)
          })
          .catch(() => {
            preview = false
            byId('empty-sound').textContent = 'Could not load the Scout sample.'
          })
      }
    },
  }
}
