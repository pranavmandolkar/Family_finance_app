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
  expect((await state(e)).trips).toEqual([{ id, ...trip, name: 'Austin 2', family: null, people: null, payments: [] }])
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

test('a group trip: full bills, my share, who paid, and payments that settle it', async () => {
  const e = env(); await seed(e)
  await e.DB.prepare("INSERT INTO p2p_payments VALUES ('in', '2026-03-09', 'ZEL FROM SAM', 'Spend', 30000), ('out', '2026-03-09', 'ZEL TO SAM', 'Spend', -4000)").run()
  const { json: { id } } = await call(e, 'POST', '/api/trips', { ...trip, family: 3, people: 7, expenses: ['H', 'D'] })
  await call(e, 'PUT', '/api/shares', { ids: ['H'], share: 100 }); await call(e, 'PUT', '/api/shares', { ids: ['D'], share: 0 }) // dinner was wholly for others
  const taxi = { date: '2026-03-04', description: 'BOAT', amount: 90, total: 210, paid_by: 'Sam', category: 'Entertainment', trip_id: id, kind: 'Activities' }
  const { json: { id: boat } } = await call(e, 'POST', '/api/friend-expenses', taxi)
  const list = async () => (await state(e)).expenses.filter((x: any) => x.trip_id).map((x: any) => [x.description, x.full, x.amount, x.shared, x.paid_by, x.kind]).sort()
  expect(await list()).toEqual([['BOAT', 210, 90, true, 'Sam', 'Activities'], ['DINNER', 90, 0, true, null, null], ['HOTEL', 400, 100, true, null, null]])
  expect((await call(e, 'GET', '/api/transactions')).json.map((x: any) => [x.Description, x.Amount])).toEqual([['BOAT', 90], ['HOTEL', 100]])
  const settle = (incoming: object[], outgoing: object[] = []) => call(e, 'PUT', `/api/trips/${id}/payments`, { incoming, outgoing })
  const pay = (payment_id: string | null, amount: number) => ({ payment_id, date: '2026-03-09', description: 'Sam', amount })
  expect((await settle([pay('in', 200), pay(null, 25)], [pay('out', 40)])).status).toBe(200)
  expect((await state(e)).trips[0].payments.map((x: any) => [x.incoming, x.payment_id, x.amount])).toEqual([[true, 'in', 200], [true, null, 25], [false, 'out', 40]])
  // the rest of the same Zelle can go to a bill, but not more, and the trip cannot then take it back
  const bill = (amount: number) => call(e, 'PUT', '/api/shared/bills', { bills: [{ id: 'H', share: 100, repayments: [pay('in', amount)] }] })
  expect((await bill(100.01)).json.error).toContain('Only $100.00'); expect((await bill(100)).status).toBe(200)
  expect((await settle([pay('in', 200.01)])).status).toBe(400); expect((await settle([pay('out', 10)])).status).toBe(400)
  expect((await state(e)).trips[0].payments).toHaveLength(3)
  const s = (await call(e, 'GET', '/api/shared')).json
  expect([s.payments.map((p: any) => p.left), s.friends[0].trip, s.bills.map((b: any) => b.trip)]).toEqual([[0, 0], 'Austin', ['Austin', 'Austin']])
  // an edit from the Shared Expenses screen keeps the full bill, who paid and the kind
  await call(e, 'PUT', `/api/friend-expenses/${boat}`, { date: '2026-03-04', description: 'BOAT', amount: 80, category: 'Entertainment', repayments: [] })
  expect((await list())[0]).toEqual(['BOAT', 210, 80, true, 'Sam', 'Activities'])
  await call(e, 'DELETE', `/api/trips/${id}`)
  expect((await call(e, 'GET', '/api/shared')).json.payments.map((p: any) => p.left)).toEqual([200, 40])
})

test('group details that make no sense are refused', async () => {
  const e = env(); await seed(e)
  for (const bad of [{ family: 3 }, { family: 3, people: 2 }, { family: 0, people: 2 }, { family: 1.5, people: 2 }, { family: '1', people: 2 }]) expect((await call(e, 'POST', '/api/trips', { ...trip, expenses: [], ...bad })).status, JSON.stringify(bad)).toBe(400)
  const { json: { id } } = await call(e, 'POST', '/api/trips', { ...trip, expenses: [] })
  const bill = { date: '2026-03-04', description: 'BOAT', amount: 90, category: 'Travel', trip_id: id }
  expect((await call(e, 'POST', '/api/friend-expenses', { ...bill, total: 89 })).status).toBe(400)
  expect((await call(e, 'POST', '/api/friend-expenses', { ...bill, trip_id: 'gone' })).status).toBe(404)
  expect((await call(e, 'PUT', '/api/trips/gone/payments', { incoming: [], outgoing: [] })).status).toBe(404)
  expect((await call(e, 'PUT', `/api/trips/${id}/payments`, { incoming: [] })).status).toBe(400)
  expect((await call(e, 'GET', '/api/shared')).json.friends).toEqual([])
})
