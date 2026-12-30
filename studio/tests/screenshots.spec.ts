import { test, expect } from '@playwright/test'

// Capture real editor states from a running local Studio without starting inference.
test('capture the Studio guide', async ({ page }) => {
  const origin = process.env.STUDIO_SCREENSHOTS
  test.skip(!origin, 'Set STUDIO_SCREENSHOTS to the local Studio URL to refresh documentation')
  const url = new URL(origin!)
  expect(url.hostname).toBe('127.0.0.1')
  await page.setViewportSize({ width: 1360, height: 990 })
  await page.goto(url.origin)
  await expect(page.locator('#stats')).toContainText('triangles')
  await page.evaluate(() => document.fonts.ready.then(() => true))
  const capture = (name: string) => page.screenshot({ path: 'benchmarks/game-' + name + '.jpg', quality: 90 })
  await capture('studio')
  await page.setViewportSize({ width: 1360, height: 1440 })
  await page.click('#models')
  await expect(page.locator('#choices')).toContainText('TripoSR')
  await page.locator('#catalog').screenshot({ path: 'benchmarks/game-setup.jpg', quality: 92 })
  await page.click('#close-catalog')
  await page.setViewportSize({ width: 1360, height: 990 })
  await page.click('#rig-tab')
  await expect(page.locator('#rig-status')).toContainText('17 joints', { timeout: 20000 })
  await capture('character')
  for (const [tab, title] of [
    ['sfx', 'Sword on shield'],
    ['voice', 'Scout online'],
  ]) {
    await page.click(tab === 'sfx' ? '#fx-tab' : '#voice-tab')
    if (tab === 'sfx') await page.click('#fx-ai')
    await expect(page.locator('#sound-title')).toHaveText(title)
    await expect(page.locator('#playhead')).toContainText(tab === 'sfx' ? '3.00 s' : '2.80 s')
    await capture(tab)
  }
})
