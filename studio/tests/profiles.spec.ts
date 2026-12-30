import { test, expect } from '@playwright/test'

test('switch model weights, keep preferences and preflight optional files before any large download', async ({
  page,
}) => {
  const requests: string[] = []
  await page.route('**/models/*.safetensors', (route) => {
    requests.push(route.request().method() + ' ' + route.request().url().split('/').pop())
    return route.fulfill({ status: 404 })
  })
  await page.goto('/')
  await expect(page.locator('#stats')).toContainText('triangles')
  const weights = page.locator('#profile')
  await expect(weights).toHaveValue('original')
  await expect(page.locator('#geometry-size')).toHaveText('7.48 GB')
  await weights.selectOption('q8')
  await expect(page.locator('#texture-size')).toHaveText('2.32 GB')
  await page.reload()
  await expect(weights).toHaveValue('q8')
  await expect(page.locator('#stats')).toContainText('triangles')
  await page.locator('#color').uncheck()
  await expect(page.locator('#profile-note')).toContainText('original weights')
  await weights.selectOption('q8-all')
  await expect(page.locator('#geometry-size')).toHaveText('5.06 GB')
  await expect(page.locator('#profile-note')).toContainText('Experimental')
  expect(requests).toEqual([])
  if (await page.locator('#generate').isEnabled()) {
    await expect(page.locator('#first')).toContainText('5.06 GB')
    await page.locator('#generate').click()
    await expect(page.locator('#error')).toContainText('models:q8-all')
    await weights.selectOption('q8')
    await page.locator('#color').check()
    await expect(page.locator('#first')).toContainText('9.80 GB')
    await page.locator('#generate').click()
    await expect(page.locator('#error')).toContainText('tex.q8.safetensors')
    expect(requests).toEqual(['HEAD ss.q8.safetensors', 'HEAD tex.q8.safetensors'])
  }
})
