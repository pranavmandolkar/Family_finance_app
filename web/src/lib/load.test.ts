import { afterEach, expect, test, vi } from 'vitest'
import { load } from './load'

const reply = (body: BodyInit, init: ResponseInit) => vi.stubGlobal('fetch', async () => new Response(body, init))
const get = () => load('/api/x', new AbortController().signal)
afterEach(() => vi.unstubAllGlobals())

test('JSON 200 is live data', async () => {
  reply('[1]', { headers: { 'content-type': 'application/json' } })
  expect(await get()).toEqual({ status: 'live', data: [1] })
})
test('API unreachable (network error) falls back to demo', async () => {
  vi.stubGlobal('fetch', async () => { throw new TypeError('failed') })
  expect(await get()).toEqual({ status: 'demo' })
})
test('the dev server answering with its HTML page falls back to demo', async () => {
  reply('<html></html>', { headers: { 'content-type': 'text/html' } })
  expect(await get()).toEqual({ status: 'demo' })
})
test('a reachable API that refuses is an error, never demo data', async () => {
  reply('{"error":"unauthorized"}', { status: 401, headers: { 'content-type': 'application/json' } })
  expect(await get()).toEqual({ status: 'error', message: '401 unauthorized' })
  reply('{"error":"auth not configured"}', { status: 500, headers: { 'content-type': 'application/json' } })
  expect(await get()).toEqual({ status: 'error', message: '500 auth not configured' })
})
test('an aborted request reports nothing', async () => {
  const ctl = new AbortController(); ctl.abort()
  vi.stubGlobal('fetch', async () => { throw new DOMException('aborted', 'AbortError') })
  expect(await load('/api/x', ctl.signal)).toBeNull()
})
