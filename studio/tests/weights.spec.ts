import { expect, test } from '@playwright/test'

test('stream Q8 values and scales as one projection and keep dense bias separate', async ({ page }) => {
  await page.goto('/')
  const result = await page.evaluate(async () => {
    const path = '/src/weights.ts'
    const { readWeights } = (await import(path)) as typeof import('../src/weights')
    async function run(q8: boolean, cols: number) {
      const header = new TextEncoder().encode(
        JSON.stringify({
          'p.bias': { dtype: 'BF16', shape: [2], data_offsets: [68, 72] },
          'p.weight': { dtype: 'I8', shape: [2, 32], data_offsets: [0, 64] },
          'p.weight.absmax': { dtype: 'BF16', shape: [2, cols], data_offsets: [64, 68] },
        }),
      )
      const size = new Uint8Array(8)
      new DataView(size.buffer).setBigUint64(0, BigInt(header.length), true)
      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          for (const chunk of [
            size,
            header,
            new Uint8Array(64).fill(127),
            new Uint8Array([128]),
            new Uint8Array([63, 0, 64, 0, 63, 128, 191]),
          ])
            controller.enqueue(chunk)
          controller.close()
        },
      })
      const buffers: Uint8Array<ArrayBuffer>[] = []
      try {
        const meta = JSON.parse(
          await readWeights(
            stream,
            header.length + 80,
            q8,
            () => {},
            (b) => buffers.push(b),
          ),
        )
        return { meta, tail: [...buffers[0].slice(63)], bias: [...new Float32Array(buffers[1].buffer)] }
      } catch (e) {
        return { error: String(e), uploads: buffers.length }
      }
    }
    return [await run(true, 1), await run(false, 1), await run(true, 2)]
  })
  expect(result[0]).toEqual({
    meta: {
      'p.weight': { id: 1, shape: [2, 32], len: 64, dtype: 'Q8' },
      'p.bias': { id: 2, shape: [2], len: 2, dtype: 'F32' },
    },
    tail: [127, 128, 63, 0, 64],
    bias: [0.5, -1],
  })
  for (const failure of result.slice(1))
    expect(failure).toEqual({ error: 'Error: Invalid Q8 weight p.weight', uploads: 0 })
})
