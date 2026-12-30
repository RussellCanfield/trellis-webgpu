import { test, expect, type Page } from '@playwright/test'
import { readFile } from 'node:fs/promises'
async function wav(page: Page) {
  const download = page.waitForEvent('download')
  await page.click('#wav')
  const b = await readFile(await (await download).path())
  expect(b.toString('ascii', 0, 4)).toBe('RIFF')
  expect(b.readUInt32LE(4) + 8).toBe(b.length)
  expect(b.readUInt32LE(24)).toBe(44100)
  expect(b.readUInt16LE(34)).toBe(16)
  expect(b.length).toBeGreaterThan(4000)
  expect(b.subarray(44).some((x) => x > 0)).toBe(true)
  return b
}
test('playable Scout sample, all effects, responsive tabs and WAV downloads', async ({ page }) => {
  const failures: string[] = []
  page.on('pageerror', (e) => failures.push(e.message))
  await page.goto('/')
  await page.locator('#stats').waitFor()
  await page.click('#voice-tab')
  await expect(page.locator('#sound-title')).toHaveText('Scout online')
  const audio = page.locator('#listen[controls]')
  await audio.focus()
  await audio.press('Space')
  await expect(audio).toHaveJSProperty('paused', false)
  await wav(page)
  await page.click('#fx-tab')
  const sizes = []
  for (const kind of await page.locator('#effect option').allTextContents()) {
    await page.selectOption('#effect', kind)
    await page.click('#render-fx')
    sizes.push((await wav(page)).length)
  }
  expect(sizes).toHaveLength(8)
  expect(new Set(sizes).size).toBeGreaterThan(5)
  await page.setViewportSize({ width: 390, height: 844 })
  for (const tab of ['voice', 'fx', 'create']) {
    await page.click('#' + tab + '-tab')
    await expect(page.locator('aside .panel:visible')).toHaveCount(1)
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390)
  }
  await expect(page.locator('#export')).toBeVisible()
  expect(failures).toEqual([])
})
test('Ming voice design produces a local WAV', async ({ page }) => {
  const host = process.env.TRELLIS_MING_E2E
  test.skip(!host, 'Requires local Ming on Apple Silicon')
  expect(new URL(host!).hostname).toBe('127.0.0.1')
  await page.goto(host! + '/#voice')
  await page.selectOption('#speaker', 'design')
  await page.fill('#direction-text', 'A calm, confident explorer speaking clearly.')
  await page.fill('#line', 'The path is clear.')
  await page.click('#render-voice')
  await expect(page.locator('#sound-title')).toHaveText('The path is clear.', { timeout: 90000 })
  await wav(page)
})
test('Stable Audio generates a stereo game effect and keeps the synth available', async ({ page }, info) => {
  const host = process.env.TRELLIS_SFX_E2E
  test.skip(!host, 'Requires Stable Audio 3 Small SFX on Apple Silicon')
  expect(new URL(host!).hostname).toBe('127.0.0.1')
  await page.goto(host! + '/#sfx')
  await expect(page.locator('#sound-title')).toHaveText('Sword on shield')
  await page.fill('#fx-description', 'A wooden door creaking slowly open, close up.')
  await page.fill('#fx-seed', '41')
  await page.locator('#fx-seconds').press('ArrowRight')
  const sent = page.waitForRequest('**/api/v1/jobs')
  await page.click('#generate-fx')
  expect((await sent).postDataJSON()).toMatchObject({
    provider: 'sfx',
    duration: 4,
    seed: 41,
    prompt: 'A wooden door creaking slowly open, close up.',
  })
  await expect(page.locator('#sound-title')).toHaveText('A wooden door creaking slowly open, close up.', {
    timeout: 60000,
  })
  const audio = await wav(page)
  expect(audio.readUInt16LE(22)).toBe(2)
  expect(audio.length).toBe(44100 * 4 * 4 + 44)
  await page.screenshot({ path: info.outputPath('sfx.jpg') })
  await page.click('#fx-synth')
  await expect(page.locator('#render-fx')).toBeVisible()
  await page.click('#fx-ai')
  await expect(page.locator('#takes button')).toHaveCount(3)
})

test('trim effects locally with native playback and keep the original PCM', async ({ page }) => {
  await page.goto('/')
  await page.click('#fx-tab')
  await expect(page.locator('#wave-panel audio[controls]')).toBeVisible()
  await expect(page.locator('#wave-panel').getByRole('button', { name: 'Play' })).toHaveCount(0)
  for (const channels of [2, 1]) {
    if (channels === 2) {
      await page.click('#fx-ai')
      await expect(page.locator('#sound-title')).toHaveText('Sword on shield')
    } else {
      await page.click('#fx-synth')
      await page.click('#render-fx')
    }
    const title = await page.locator('#sound-title').innerText()
    const original = await wav(page)
    expect(original.readUInt16LE(22)).toBe(channels)
    await page.click('#trim')
    await page.locator('#bounds input').first().press('ArrowRight')
    await expect(page.getByLabel('Start (s)', { exact: true })).toHaveValue('0.001')
    const box = (await page.locator('#wave').boundingBox())!
    await page.mouse.move(box.x + box.width, box.y + box.height / 2)
    await page.mouse.down()
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2, { steps: 8 })
    await page.mouse.up()
    const duration = (original.length - 44) / (channels * 2 * 44100)
    await expect
      .poll(() => page.locator('#listen').evaluate((el: HTMLAudioElement) => el.duration))
      .toBeCloseTo(duration / 2 - 0.001, 2)
    await page.click('#cancel-trim')
    expect((await wav(page)).equals(original)).toBe(true)
    await page.click('#trim')
    for (const [label, value] of [
      ['Start (s)', '0.05'],
      ['End (s)', '0.2'],
    ]) {
      const input = page.getByLabel(label, { exact: true })
      await input.fill(value)
      await input.press('Tab')
    }
    const audio = page.locator('#listen')
    await expect(audio).toHaveJSProperty('duration', 0.15)
    const preview = await wav(page)
    expect(
      preview.subarray(44).equals(original.subarray(44 + 2205 * channels * 2, 44 + 8820 * channels * 2)),
    ).toBe(true)
    await page.click('#keep-trim')
    expect((await wav(page)).equals(preview)).toBe(true)
    await page.locator('#takes').getByText(title, { exact: true }).click()
    expect((await wav(page)).equals(original)).toBe(true)
  }
})
