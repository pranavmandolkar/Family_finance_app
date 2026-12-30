import { expect, test } from 'vitest'
import { renameBank } from './banks'
import { app } from './index'
import { runSync } from './simplefin'
import { sqliteD1 } from './sqlite-d1'

const env = () => ({ DB: sqliteD1(), ACCESS_TEAM_DOMAIN: '', ACCESS_AUD: '', DEV_BYPASS_AUTH: '1', SIMPLEFIN_ACCESS_URL: 'https://u:p@bridge.example/simplefin' })
type E = ReturnType<typeof env>
const call = async (e: E, method: string, path: string, body?: unknown) => {
  const r = await app.request(path, { method, headers: { 'Content-Type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body) }, e)
  return { status: r.status, json: (await r.json()) as any }
}
const at = (day: string) => Date.parse(`${day}T12:00:00Z`) / 1000
const tx = (id: string, day: string, description: string, amount: string, happened?: string) => ({ id, posted: at(day), description, amount, ...(happened ? { transacted_at: at(happened) } : {}) })
const sync = (e: E, ...transactions: object[]) => runSync(e, new Date('2026-03-10T12:00:00Z'),
  (async () => Response.json({ accounts: [{ id: 'A', name: 'Card', org: { name: 'Chase' }, balance: '0', transactions }] })) as unknown as typeof fetch)
const hotel = (id = 'H') => tx(id, '2026-03-06', 'HOTEL', '-400.00', '2026-03-04')
const seed = (e: E) => sync(e, hotel(), tx('D', '2026-03-05', 'DINNER', '-90.00', '2026-03-05'), tx('R', '2026-03-07', 'REFUND', '20.00'))
const trip = { name: 'Austin', start: '2026-03-03', end: '2026-03-05' }
const state = async (e: E) => (await call(e, 'GET', '/api/trips')).json
const inTrip = async (e: E) => (await state(e)).expenses.filter((x: any) => x.trip_id).map((x: any) => [x.id, x.amount])

test('a trip holds expenses at my share, with the day they happened, and reports stay the same', async () => {
  const e = env(); await seed(e)
  const before = (await call(e, 'GET', '/api/transactions')).json
  await call(e, 'POST', '/api/friend-expenses', { date: '2026-03-04', description: 'TAXI', amount: 15, category: 'Travel' })
  const all = (await state(e)).expenses
  expect(all.map((x: any) => [x.description, x.date, x.exact, x.friend]).sort()).toEqual([['DINNER', '2026-03-05', false, false], ['HOTEL', '2026-03-04', true, false], ['TAXI', '2026-03-04', true, true]])
  const { json: { id } } = await call(e, 'POST', '/api/trips', { ...trip, expenses: all.map((x: any) => x.id) })
  await call(e, 'PUT', '/api/shares', { ids: ['D'], share: 30 })
  await call(e, 'PUT', '/api/prepaid', { id: 'H', start: '2026-03-04', end: '2026-05-03', cancelled: '2026-04-01', refund: 100 })
  expect((await inTrip(e)).map((x: any) => x[1]).sort((a: number, b: number) => a - b)).toEqual([15, 30, 300]) // whole, not by month
  await call(e, 'DELETE', '/api/prepaid/H'); await call(e, 'PUT', '/api/shares', { ids: ['D'], share: null })
  expect((await call(e, 'GET', '/api/transactions')).json.filter((x: any) => x.Description !== 'TAXI')).toEqual(before)
  await call(e, 'DELETE', `/api/trips/${id}`)
  expect([await inTrip(e), (await state(e)).trips]).toEqual([[], []])
})

test('an expense stays in one trip, and saving replaces the list', async () => {
  const e = env(); await seed(e)
  const { json: { id } } = await call(e, 'POST', '/api/trips', { ...trip, expenses: ['H', 'D'] })
  expect((await call(e, 'POST', '/api/trips', { ...trip, name: 'Other', expenses: ['D'] })).status).toBe(409)
  expect((await state(e)).trips).toHaveLength(1)
  expect((await call(e, 'PUT', `/api/trips/${id}`, { ...trip, name: 'Austin 2', expenses: ['H'] })).status).toBe(200)
  expect((await state(e)).trips).toEqual([{ id, ...trip, name: 'Austin 2' }])
  expect(await inTrip(e)).toEqual([['H', 400]])
})

test('an expense stays in its trip when the bank reissues its id or the bank is renamed', async () => {
  const e = env(); await seed(e)
  await call(e, 'POST', '/api/trips', { ...trip, expenses: ['H'] })
  await sync(e, hotel('H2'))
  expect(await inTrip(e)).toEqual([['H2', 400]])
  await e.DB.prepare("INSERT INTO transactions(id, date, description, amount_cents, bank, account, is_expense) SELECT 'COPY', date, description, amount_cents, 'Two', account, 1 FROM transactions WHERE id = 'H2'").run()
  await renameBank(e.DB, { bank: 'Chase', account: 'Card', into: 'Two' })
  expect(await inTrip(e)).toEqual([['COPY', 400]])
})

test('a trip that makes no sense is refused, and a long list is saved', async () => {
  const e = env(); await seed(e)
  for (const bad of [{ name: ' ' }, { end: '2026-03-02' }, { start: '2026-02-30' }, { expenses: 'H' }]) expect((await call(e, 'POST', '/api/trips', { ...trip, expenses: [], ...bad })).status).toBe(400)
  for (const id of ['gone', 'R']) expect((await call(e, 'POST', '/api/trips', { ...trip, expenses: [id] })).status).toBe(404)
  expect((await call(e, 'PUT', '/api/trips/gone', { ...trip, expenses: [] })).status).toBe(404)
  expect((await state(e)).trips).toEqual([])
  const many = Array.from({ length: 200 }, (_, i) => tx(`M${i}`, '2026-03-05', `SHOP ${i}`, '-1.00'))
  await sync(e, ...many)
  expect((await call(e, 'POST', '/api/trips', { ...trip, expenses: many.map((m) => m.id) })).status).toBe(200)
  expect(await inTrip(e)).toHaveLength(200)
})

test('a kind picked for an expense survives an edit of the trip and a reissued id', async () => {
  const e = env(); await seed(e)
  const { json: { id } } = await call(e, 'POST', '/api/trips', { ...trip, expenses: ['H', 'D'] })
  const kinds = async () => (await state(e)).expenses.filter((x: any) => x.trip_id).map((x: any) => [x.id, x.kind]).sort()
  expect((await call(e, 'PUT', `/api/trips/${id}/kind`, { expense: 'H', kind: 'Activities' })).status).toBe(200)
  await call(e, 'PUT', `/api/trips/${id}`, { ...trip, name: 'Renamed', expenses: ['D', 'H'] })
  expect(await kinds()).toEqual([['D', null], ['H', 'Activities']])
  await sync(e, hotel('H2'))
  expect(await kinds()).toEqual([['D', null], ['H2', 'Activities']])
  for (const bad of [{ expense: 'H2' }, { expense: 'H2', kind: ' ' }, { kind: 'Other' }]) expect((await call(e, 'PUT', `/api/trips/${id}/kind`, bad)).status).toBe(400)
  expect((await call(e, 'PUT', `/api/trips/${id}/kind`, { expense: 'gone', kind: 'Other' })).status).toBe(404)
})
