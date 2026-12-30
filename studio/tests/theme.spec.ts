import { test, expect } from '@playwright/test'

test('theme follows the system, remembers overrides and fits each workspace', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' })
  await page.goto(process.env.TRELLIS_LOCAL_E2E || '/')
  await expect(page.locator('#stats')).toContainText('triangles')
  const theme = page.getByLabel('Theme', { exact: true })
  const root = page.locator('html')
  await expect(theme).toHaveValue('system')
  await expect(root).toHaveCSS('color-scheme', 'dark')
  await page.emulateMedia({ colorScheme: 'light' })
  await expect(root).toHaveCSS('color-scheme', 'light')
  await theme.selectOption('dark')
  await page.reload()
  await expect(theme).toHaveValue('dark')
  await expect(root).toHaveCSS('color-scheme', 'dark')
  await expect(page.locator('#stats')).toContainText('triangles')
  await page.evaluate(() => document.fonts.ready.then(() => true))
  for (const width of [1360, 1180, 992, 768, 390, 320]) {
    await page.setViewportSize({ width, height: 900 })
    for (const tab of ['create', 'rig', 'fx', 'voice']) {
      await page.click('#' + tab + '-tab')
      if (tab === 'rig')
        await expect(page.locator('#rig-status')).toContainText('17 joints', { timeout: 12000 })
      if (process.env.REVIEW_UI && [1360, 390].includes(width))
        await page.screenshot({ path: 'test-results/review-' + width + tab + '.jpg' })
      expect
        .soft(await page.evaluate(() => document.documentElement.scrollWidth), tab + ' ' + width)
        .toBeLessThanOrEqual(width)
      expect
        .soft(
          await page.locator('header').evaluate((el) => el.scrollHeight - el.clientHeight),
          tab + ' header ' + width,
        )
        .toBeLessThanOrEqual(1)
    }
  }
  await theme.selectOption('light')
  await expect(root).toHaveCSS('color-scheme', 'light')
  await theme.selectOption('system')
  await page.emulateMedia({ colorScheme: 'dark' })
  await expect(root).toHaveCSS('color-scheme', 'dark')
})
