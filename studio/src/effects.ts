// Short, non-musical game cues. Render at a fixed sample rate for repeatable WAV exports.
export const effects = [
  'Laser',
  'Impact',
  'Whoosh',
  'Jump',
  'Pickup',
  'Footstep',
  'Explosion',
  'Click',
] as const
export type Effect = (typeof effects)[number]
export const rate = 44100
export function synth(effect: Effect, seconds: number, pitch: number, texture: number, seed: number) {
  const samples = new Float32Array(Math.round(seconds * rate))
  const tone = 2 ** (pitch / 12)
  const rough = texture / 100
  function random() {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
    return seed / 2147483648 - 1
  }
  let low = 0,
    mid = 0,
    phase = 0,
    peak = 0.001
  for (let i = 0; i < samples.length; i++) {
    const t = i / rate,
      u = i / samples.length,
      noise = random()
    const swell = Math.sin(u * Math.PI) ** 2
    low += (noise - low) * Math.min(0.7, 0.04 * tone)
    mid += (noise - mid) * Math.min(0.85, (0.18 + 0.26 * swell) * tone)
    const air = mid - low
    let hz = 0,
      env = 0,
      body = 0
    switch (effect) {
      case 'Laser':
        hz = 110 + 1580 * Math.exp(-5 * u)
        env = (1 - u) ** 1.6
        body = 0.5 * rough * air
        break
      case 'Impact':
        hz = 49 + 210 * Math.exp(-24 * u)
        env = Math.exp(-7 * u)
        body = (3 * rough * air + low) * Math.exp(-13 * u)
        break
      case 'Whoosh':
        hz = 130 + 320 * swell
        env = 0.05 * swell
        body = swell * (3 * low + rough * air)
        break
      case 'Jump':
        hz = 180 + 610 * u ** 0.7
        env = Math.sin(Math.PI * u) ** 0.6
        body = 0.11 * rough * mid * env
        break
      case 'Pickup':
        hz = 680 + 650 * (1 - Math.exp(-13 * u))
        env = Math.exp(-4 * u)
        body = 0.15 * rough * air * env
        break
      case 'Footstep':
        hz = 86 + 42 * Math.exp(-16 * u)
        env = 0.32 * Math.exp(-9 * u)
        body = (2 * low + rough * mid) * (Math.exp(-10 * u) + 0.55 * Math.exp(-21 * Math.abs(u - 0.28)))
        break
      case 'Explosion':
        hz = 36 + 92 * Math.exp(-17 * u)
        env = 0.3 * Math.exp(-6 * u)
        body = 6 * low * Math.exp(-4 * u) + rough * air * Math.exp(-12 * u)
        break
      case 'Click':
        hz = 1450
        env = Math.exp(-23 * u)
        body = rough * noise * Math.exp(-32 * u)
        break
    }
    phase += (2 * Math.PI * hz * tone) / rate
    const value = Math.tanh(env * (Math.sin(phase) + 0.25 * rough * Math.sin(phase * 2.03)) + body)
    samples[i] = value * Math.min(1, t / 0.002, (seconds - t) / 0.018)
    peak = Math.max(peak, Math.abs(samples[i]))
  }
  const buffer = new ArrayBuffer(44 + 2 * samples.length)
  const view = new DataView(buffer)
  const string = (at: number, text: string) => {
    for (let i = 0; i < text.length; i++) view.setUint8(at + i, text.charCodeAt(i))
  }
  const u32 = (at: number, n: number) => view.setUint32(at, n, true)
  string(0, 'RIFF')
  u32(4, buffer.byteLength - 8)
  string(8, 'WAVEfmt ')
  u32(16, 16)
  view.setUint16(20, 1, true)
  view.setUint16(22, 1, true)
  u32(24, rate)
  u32(28, rate * 2)
  view.setUint16(32, 2, true)
  view.setUint16(34, 16, true)
  string(36, 'data')
  u32(40, buffer.byteLength - 44)
  samples.forEach((v, i) => view.setInt16(44 + i * 2, Math.round((29000 * v) / peak), true))
  return new Blob([buffer], { type: 'audio/wav' })
}
