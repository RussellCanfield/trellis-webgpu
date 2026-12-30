import { effects, synth, type Effect } from './effects'
import { desktop, submit, type Model } from './local'

type Tab = 'fx' | 'voice'
type Clip = { name: string; file: Blob; detail: string }
export function soundStudio(openSetup: (task: Tab) => void, lock: (busy: boolean) => void) {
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
  let installed = false,
    available = false,
    seed = 42
  let samples = new Float32Array(0)
  const error = byId('sound-error')
  const voice = field('speaker')
  function draw() {
    const ctx = wave.getContext('2d')!
    const w = wave.width,
      h = wave.height
    ctx.clearRect(0, 0, w, h)
    const progress = player.currentTime / (player.duration || 1)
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
  const audition = btn('audition')
  audition.onclick = () => {
    if (player.paused)
      void player.play().catch(() => {
        error.textContent = 'Playback unavailable. Save the WAV to listen.'
      })
    else player.pause()
  }
  player.onplay = () => {
    audition.textContent = 'Pause'
  }
  player.onpause = () => {
    audition.textContent = 'Play'
  }
  player.ontimeupdate = player.onloadedmetadata = draw
  wave.onclick = (e) => {
    if (player.duration) player.currentTime = (player.duration * e.offsetX) / wave.clientWidth
  }
  function show(clip?: Clip) {
    player.pause()
    URL.revokeObjectURL(url)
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
      player.removeAttribute('src')
      player.load()
      byId('empty-sound').textContent =
        tab === 'voice' ? 'Loading Scout’s sample…' : 'Create a take to hear it here.'
      return
    }
    player.src = url = URL.createObjectURL(clip.file)
    byId('sound-title').textContent = clip.name
    byId('sound-detail').textContent = clip.detail
    void clip.file.arrayBuffer().then((data) => {
      // Workers emit interleaved PCM16. Plot peaks across both stereo channels.
      if (active !== clip) return
      samples = Float32Array.from(new Int16Array(data, 44), (n) => n / 32768)
      draw()
    })
  }
  function add(type: Tab, clip: Clip) {
    const bank = clips[type]
    bank.unshift(clip)
    if (bank.length > 12) bank.pop()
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
    error.textContent = ''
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
    if (controller) return controller.abort()
    if (!sfx?.installed) return openSetup('fx')
    const prompt = description.value.trim().replace(/\s+/g, ' ')
    error.textContent = ''
    if (!prompt) {
      error.textContent = 'Describe the sound first.'
      return
    }
    if (!fxSeed.reportValidity()) return
    const duration = seconds.valueAsNumber,
      seed = fxSeed.valueAsNumber
    controller = new AbortController()
    lock(true)
    update()
    try {
      const file = await submit(
        { provider: 'sfx', prompt, duration, seed },
        controller.signal,
        (s) => (byId('fx-status').textContent = s + ' · Stable Audio 3'),
      )
      add('fx', { file, name: prompt.slice(0, 64), detail: duration + ' s · Stereo · Seed ' + seed })
    } catch (e) {
      if (!controller.signal.aborted) error.textContent = String(e)
    } finally {
      controller = undefined
      lock(false)
      update()
    }
  }
  function update() {
    for (const control of [description, seconds, fxSeed, btn('fx-synth'), btn('fx-ai'), btn('fx-random')])
      control.disabled = !!controller
    fxButton.disabled = !sfx?.supported
    fxButton.textContent = controller
      ? 'Cancel generation'
      : sfx?.installed
        ? 'Generate effect'
        : sfx?.supported
          ? 'Set up AI effects · 1.31 GB'
          : 'Requires local Apple Silicon'
    byId('fx-status').textContent = sfx?.installed
      ? '8-bit MLX · 44.1 kHz stereo WAV'
      : sfx?.supported
        ? 'Preview the shield sample before installing.'
        : 'Play the sample or use the synthesizer. Generation requires local Studio on an Apple Silicon Mac.'

    for (const id of ['line', 'speaker', 'language', 'direction-text']) field(id).disabled = !!controller

    btn('render-voice').disabled = !installed && !available
    btn('render-voice').textContent = controller
      ? 'Cancel voice'
      : installed
        ? 'Generate voice'
        : available
          ? 'Set up voice · 3 GB'
          : 'Requires Apple Silicon'
    byId('voice-status').textContent = controller
      ? 'Generating locally with Ming 3.0…'
      : installed
        ? 'Ming 3.0 · Installed on this Mac'
        : available
          ? 'Listen to Scout before installing Ming 3.0.'
          : desktop
            ? 'The Ming MLX worker needs Apple Silicon. You can still play and save Scout.'
            : 'For voice generation, start local Studio on an Apple Silicon Mac.'
  }
  btn('render-voice').onclick = async () => {
    if (controller) return controller.abort()
    if (!installed) return openSetup('voice')
    error.textContent = ''
    const style = field('direction-text').value.trim()
    const prompt = line.value.trim().replace(/\s+/g, ' ')
    if (!prompt || (voice.value === 'design' && !style)) {
      error.textContent = 'Enter a line and a voice description.'
      return
    }
    controller = new AbortController()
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
        (s) => (byId('voice-status').textContent = s + ' · Ming 3.0'),
      )
      add('voice', { file, name: prompt.slice(0, 64), detail: 'Ming 3.0 · ' + speaker.replace('_', ' ') })
    } catch (e) {
      if (!controller.signal.aborted) error.textContent = String(e)
    } finally {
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
      const ming = models.find((m) => m.id === 'ming')
      available = !!ming?.supported
      installed = available && !!ming?.installed
      update()
    },
    select(next: Tab | null) {
      player.pause()
      byId('fx-panel').hidden = next !== 'fx'
      byId('voice-panel').hidden = next !== 'voice'
      error.textContent = ''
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
