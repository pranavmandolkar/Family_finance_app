import { renderToString } from 'react-dom/server'
import { afterEach, expect, test, vi } from 'vitest'
import { CategoriesPanel } from './CategoriesPanel'
import { api, recategorized } from './rules'

afterEach(() => vi.unstubAllGlobals())

test('the panel shows its three sections and loads while the rules arrive', () => {
  const html = renderToString(<CategoriesPanel descriptions={['A']} onChanged={() => {}} />)
  for (const t of ['Category Management', 'Vendor Rules', 'Manual Categories', 'Test Categorization', 'Loading…']) expect(html).toContain(t)
})

test('api returns the data, the API\'s message, or an explanation', async () => {
  vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify({ id: 4, recategorized: 2 }), { status: 201 })))
  expect(await api('POST', '/api/rules', { pattern: 'X' })).toEqual({ ok: true, data: { id: 4, recategorized: 2 } })
  const [, init] = (fetch as ReturnType<typeof vi.fn>).mock.calls[0] as [string, RequestInit]
  expect(init.headers).toEqual({ 'Content-Type': 'application/json' })
  vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify({ error: 'A rule for "X" already exists.' }), { status: 409 })))
  expect(await api('POST', '/api/rules', {})).toEqual({ ok: false, error: 'A rule for "X" already exists.' })
  vi.stubGlobal('fetch', vi.fn(async () => new Response('nope', { status: 500 })))
  expect(await api('GET', '/api/rules')).toEqual({ ok: false, error: 'The request failed (500).' })
  vi.stubGlobal('fetch', vi.fn(async () => { throw new TypeError('down') }))
  expect(await api('GET', '/api/rules')).toEqual({ ok: false, error: 'Could not reach the API.' })
})

test('the re-categorized note counts correctly', () => {
  expect(recategorized(0)).toBe(' No existing transactions changed.')
  expect(recategorized(1)).toBe(' 1 transaction was re-categorized.')
  expect(recategorized(5)).toBe(' 5 transactions were re-categorized.')
})

test('previewText says what changes, and names matches an earlier rule already handles', async () => {
  const { previewText, tooBroad } = await import('./rules')
  const p = { willChange: 2, alreadyHandled: 1, matched: 3, total: 10, sample: ['SIXT PARIS', 'SIXT NICE'] }
  expect(previewText(p)).toBe('2 transactions will change (e.g. SIXT PARIS, SIXT NICE). 1 more transaction matches but is already handled by an earlier rule or a manual category.')
  expect(previewText({ ...p, willChange: 1, alreadyHandled: 0, sample: ['SIXT PARIS'] })).toBe('1 transaction will change (e.g. SIXT PARIS).')
  expect(previewText({ ...p, willChange: 0, alreadyHandled: 2, sample: [] })).toContain('No transaction will change. 2 more transactions match but are already handled')
  expect(previewText({ ...p, matched: 0, willChange: 0, alreadyHandled: 0, sample: [] })).toBe('This pattern matches no transactions.')
  expect(tooBroad({ ...p, matched: 5, total: 10 })).toBe(false) // exactly half is allowed
  expect(tooBroad({ ...p, matched: 6, total: 10 })).toBe(true)
})
