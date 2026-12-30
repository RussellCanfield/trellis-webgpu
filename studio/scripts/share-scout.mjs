// Serve only the rendered Scout clips on the selected LAN interface.
import { createServer } from 'node:http'
import { networkInterfaces } from 'node:os'
import { BlockList } from 'node:net'
import { createReadStream, statSync } from 'node:fs'

const iface = process.argv[2] || 'en0'
const wifi = networkInterfaces()[iface]?.find((a) => !a.internal && a.family === 'IPv4')
if (!wifi?.cidr || !/^(192\.168\.|10\.|172\.(1[6-9]|2\d|3[01])\.)/.test(wifi.address))
  throw Error('Choose a connected private LAN interface.')
const lan = new BlockList()
lan.addSubnet(wifi.address, Number(wifi.cidr.split('/')[1]))
const files = new Map()
for (const [ext, type] of [
  ['html', 'text/html; charset=utf-8'],
  ['mp4', 'video/mp4'],
  ['webm', 'video/webm'],
]) {
  for (const [name, route] of [
    ['Scout-Run-Inbetween', '/'],
    ['Scout-Persona', '/persona'],
    ['Scout-Bricks', '/bricks'],
    ['Scout-Reference', '/reference'],
  ]) {
    const path = name + '.' + ext
    const file = new URL('../benchmarks/models/' + path, import.meta.url)
    files.set(ext === 'html' ? route : '/' + path, { file, type })
  }
}
const port = 8787
createServer((req, res) => {
  const stop = (status) => res.writeHead(status).end()
  if (!lan.check(req.socket.remoteAddress) || req.headers.host !== wifi.address + ':' + port) return stop(403)
  if (!['GET', 'HEAD'].includes(req.method)) return stop(405)
  const asset = files.get(req.url)
  if (!asset) return stop(404)
  const { file, type } = asset
  const stat = statSync(file, { throwIfNoEntry: false })
  if (!stat) return stop(404)
  const { size } = stat
  let start = 0,
    end = size - 1
  const range = req.headers.range
  if (range) {
    const m = /^bytes=(\d*)-(\d*)$/.exec(range)
    if (m && m[1]) {
      start = Number(m[1])
      if (m[2]) end = Math.min(end, Number(m[2]))
    } else if (m && m[2]) start = Math.max(0, size - Number(m[2]))
    else start = size
    if (start > end) {
      res.setHeader('Content-Range', 'bytes */' + size)
      return stop(416)
    }
    res.setHeader('Content-Range', `bytes ${start}-${end}/${size}`)
  }
  res.writeHead(range ? 206 : 200, {
    'Accept-Ranges': 'bytes',
    'Content-Type': type,
    'Content-Length': end - start + 1,
    'X-Content-Type-Options': 'nosniff',
    'Cache-Control': 'private, no-cache',
  })
  if (req.method === 'HEAD') return res.end()
  const stream = createReadStream(file, { start, end })
  res.on('close', () => stream.destroy())
  stream.on('error', () => res.destroy()).pipe(res)
}).listen(port, wifi.address, () => console.log(`http://${wifi.address}:${port}/`))
