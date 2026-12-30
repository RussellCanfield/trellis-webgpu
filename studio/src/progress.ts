// The editor allows a single generation job at a time. Keep its controls
// outside the disabled settings fieldsets so Cancel stays accessible.
const panel = document.getElementById('progress')!
const stage = document.getElementById('stage')!
const bar = panel.querySelector('progress')!
const elapsed = document.getElementById('elapsed')!
const percent = document.getElementById('percent')!
const cancel = panel.querySelector('button')!

export function generation(action: HTMLButtonElement, name: string, abort: () => void) {
  const started = performance.now()
  function tick() {
    const seconds = Math.floor((performance.now() - started) / 1000)
    elapsed.textContent = Math.floor(seconds / 60) + ':' + String(seconds % 60).padStart(2, '0')
  }
  function report(message: string, fraction?: number) {
    if (cancel.disabled || panel.hidden) return
    if (stage.textContent !== message) stage.textContent = message
    if (fraction === undefined) bar.removeAttribute('value')
    else bar.value = fraction
    percent.textContent = fraction === undefined ? '' : Math.round(bar.value * 100) + '%'
  }
  document.getElementById('job-name')!.textContent = name
  action.hidden = true
  cancel.disabled = false
  cancel.onclick = () => {
    report('Cancelling…')
    cancel.disabled = true
    abort()
  }
  panel.hidden = false
  tick()
  const interval = window.setInterval(tick, 500)
  report('Starting…')
  if (matchMedia('(max-width: 760px)').matches) panel.scrollIntoView({ block: 'nearest' })
  return {
    started,
    report,
    finish() {
      window.clearInterval(interval)
      cancel.onclick = null
      panel.hidden = true
      action.hidden = false
    },
  }
}
