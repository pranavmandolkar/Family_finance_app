import { renderToString } from 'react-dom/server'
import { afterEach, expect, test, vi } from 'vitest'
import { UploadPanel } from './UploadPanel'
import { summary, uploadFile } from './upload'

afterEach(() => vi.unstubAllGlobals())
const file = (text = 'a,b\n1,2\n', name = 'd.csv') => new File([text], name)
const reply = (status: number, body: unknown) => vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify(body), { status })))

test('the panel offers every bank and a multiple-file chooser', () => {
  const html = renderToString(<UploadPanel onUploaded={() => {}} />)
  for (const t of ['Upload Transaction Files', 'Discover', 'Capital One', 'Saver One', 'Best Buy', 'Bilt', 'type="file"', 'multiple']) expect(html).toContain(t)
})

test('uploadFile sends the bank, file name and text as JSON and returns the counts', async () => {
  reply(200, { added: 2, replaced: 0, duplicates: 1, skipped: [] })
  const r = await uploadFile('discover', file('x,y\n', 'jan.csv'))
  expect(r).toEqual({ ok: true, result: { added: 2, replaced: 0, duplicates: 1, skipped: [] } })
  const [url, init] = (fetch as ReturnType<typeof vi.fn>).mock.calls[0] as [string, RequestInit]
  expect(url).toBe('/api/upload')
  expect(init.headers).toEqual({ 'Content-Type': 'application/json' })
  expect(JSON.parse(init.body as string)).toEqual({ bank: 'discover', fileName: 'jan.csv', text: 'x,y\n' })
})

test('the API\'s message is passed on; an unreadable reply and a dead API are explained', async () => {
  reply(400, { error: 'jan.csv has no "Trans. Date" column.' })
  expect(await uploadFile('discover', file())).toEqual({ ok: false, error: 'jan.csv has no "Trans. Date" column.' })
  vi.stubGlobal('fetch', vi.fn(async () => new Response('oops', { status: 500 })))
  expect(await uploadFile('discover', file())).toEqual({ ok: false, error: 'The upload failed (500).' })
  vi.stubGlobal('fetch', vi.fn(async () => { throw new TypeError('down') }))
  expect(await uploadFile('discover', file())).toEqual({ ok: false, error: 'Could not reach the API.' })
})

test('a file over the limit is refused without a request', async () => {
  const fetchMock = vi.fn()
  vi.stubGlobal('fetch', fetchMock)
  const big = file(); Object.defineProperty(big, 'size', { value: 5_000_001 })
  expect(await uploadFile('discover', big)).toEqual({ ok: false, error: 'The file is too large (limit 5 MB).' })
  expect(fetchMock).not.toHaveBeenCalled()
})

test('the summary leaves out what is zero', () => {
  expect(summary({ added: 3, replaced: 0, duplicates: 0, skipped: [] })).toBe('3 added')
  expect(summary({ added: 0, replaced: 2, duplicates: 5, skipped: [{ line: 3, reason: 'x' }] })).toBe('0 added, 2 replaced, 5 already there, 1 skipped')
})
