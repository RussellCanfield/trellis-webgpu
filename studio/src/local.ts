// The static build has no local-service dependency.
export const desktop = import.meta.env.MODE === 'desktop'
export type Model = {
  id: string
  name: string
  task: 'image' | 'motion' | 'voice' | 'fx'
  runtime: string
  gb?: number
  installed: boolean
  installable: boolean
  supported: boolean
  note?: string
  loop: 'none' | 'cycle' | 'inbetween'
}
async function request(path: string, init?: RequestInit) {
  const response = await fetch('./api/v1/' + path, { ...init, redirect: 'error', mode: 'same-origin' })
  if (!response.ok) throw Error((await response.text()).slice(0, 220) || 'Local service unavailable.')
  return response
}
export async function models(): Promise<Model[]> {
  return (await (await request('models')).json()).models
}
const lastJob = 'studio.pending'
export async function submit(
  body: Blob | object,
  signal: AbortSignal,
  report: (phase: string) => void,
  route: 'jobs' | 'installs' | 'triposr' | 'native' = 'jobs',
) {
  const image = body instanceof Blob
  const install = route === 'installs'
  signal.throwIfAborted()
  const response = await request(install ? 'installs' : 'jobs', {
    method: 'POST',
    headers: image
      ? { 'Content-Type': 'image/png', 'X-Studio-Provider': route }
      : { 'Content-Type': 'application/json' },
    body: image ? body : JSON.stringify(body),
  })
  const { id } = await response.json()
  if (!install)
    try {
      sessionStorage.setItem(lastJob, id)
    } catch {}
  return waitForJob(id, signal, report)
}
async function waitForJob(id: string, signal: AbortSignal, report: (phase: string) => void) {
  const url = 'jobs/' + encodeURIComponent(id)
  const cancel = () => {
    void request(url, { method: 'DELETE' }).catch(() => {})
  }
  if (signal.aborted) cancel()
  signal.addEventListener('abort', cancel, { once: true })
  try {
    while (true) {
      signal.throwIfAborted()
      const status = await (await request(url, { signal })).json()
      if (status.phase === 'done')
        return status.install ? new Blob() : await (await request(url + '/result', { signal })).blob()
      if (status.phase === 'failed' || status.phase === 'cancelled') throw Error(status.error || 'Cancelled.')
      report(status.phase === 'queued' ? 'Queued' : status.install ? 'Installing' : 'Generating')
      await new Promise((r) => setTimeout(r, 450))
    }
  } finally {
    signal.removeEventListener('abort', cancel)
    try {
      if (sessionStorage.getItem(lastJob) === id) sessionStorage.removeItem(lastJob)
    } catch {}
  }
}
export function recoverPending(button: HTMLButtonElement) {
  let id
  try {
    id = sessionStorage.getItem(lastJob)
  } catch {
    return
  }
  if (!id) return
  button.hidden = false
  button.onclick = async () => {
    button.disabled = true
    try {
      const file = await waitForJob(id, new AbortController().signal, (phase) => (button.textContent = phase))
      const link = document.createElement('a')
      link.href = URL.createObjectURL(file)
      link.download = file.type.startsWith('model/')
        ? 'Recovered.glb'
        : file.type.startsWith('audio/')
          ? 'Recovered.wav'
          : 'Recovered.bvh'
      link.click()
      setTimeout(() => URL.revokeObjectURL(link.href), 30000)
      button.hidden = true
    } catch {
      button.textContent = 'Job unavailable'
    }
  }
}
export async function localPng(file: Blob, mask: boolean, report: (msg: string) => void) {
  const { prepareImage } = await import('./image')
  const { rgba, width, height } = await prepareImage(file, mask, report)
  const canvas = new OffscreenCanvas(width, height)
  canvas.getContext('2d')!.putImageData(new ImageData(new Uint8ClampedArray(rgba), width, height), 0, 0)
  return canvas.convertToBlob({ type: 'image/png' })
}
