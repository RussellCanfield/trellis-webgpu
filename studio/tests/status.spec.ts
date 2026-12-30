import { test, expect } from '@playwright/test'

test('cancel a pending checkpoint read without losing the last model', async ({ page }) => {
  let release!: () => void
  const pending = new Promise<void>((resolve) => {
    release = resolve
  })
  let first = true
  await page.route('**/models/dino.safetensors', async (route) => {
    if (!first) await pending
    first = false
    await route.abort()
  })
  await page.goto('/')
  const generate = page.locator('#generate')
  await expect(page.locator('#stats')).toContainText('triangles')
  test.skip(!(await generate.isEnabled()), 'Requires a WebGPU adapter')
  await generate.click()
  await expect(page.locator('#error')).toBeVisible()
  await expect(page.locator('#export')).toBeEnabled()
  await generate.click()
  await page.getByRole('button', { name: 'Cancel generation' }).click()
  release()
  await expect(generate).toHaveText('Generate model')
  await expect(page.locator('#export')).toBeEnabled()
})
