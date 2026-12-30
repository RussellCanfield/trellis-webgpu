import test from 'node:test'
import assert from 'node:assert/strict'
import { mkdir, mkdtemp, readFile, writeFile, symlink, rm } from 'node:fs/promises'
import { basename, join } from 'node:path'
import { createHash } from 'node:crypto'
import { removeVerified } from '../scripts/remove-weights.mjs'

test('verify the entire set before deleting any weights and reject links', async () => {
  await mkdir('models', { recursive: true })
  const dir = await mkdtemp('models/removal-test-')
  const key = basename(dir) + '/a'
  const hash = createHash('sha256').update('example').digest('hex')
  try {
    await writeFile(join(dir, 'a'), 'example')
    await writeFile(join(dir, 'b'), 'modified')
    await symlink('a', join(dir, 'link'))
    await assert.rejects(removeVerified({ [key]: hash, [basename(dir) + '/b']: hash }), /Modified/)
    await assert.rejects(removeVerified({ [basename(dir) + '/link']: hash }), /redirected/)
    assert.equal(await readFile(join(dir, 'a'), 'utf8'), 'example')
    await removeVerified({ [key]: hash })
    await assert.rejects(readFile(join(dir, 'a')), { code: 'ENOENT' })
    assert.equal(await readFile(join(dir, 'b'), 'utf8'), 'modified')
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
})
