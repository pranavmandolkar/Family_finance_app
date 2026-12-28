import { expect, test } from 'vitest'
import { renameBank } from './banks'
import { app } from './index'
import { recategorize } from './rules'
import { runSync } from './simplefin'
import { sqliteD1 } from './sqlite-d1'

const env = () => ({ DB: sqliteD1(), ACCESS_TEAM_DOMAIN: '', ACCESS_AUD: '', DEV_BYPASS_AUTH: '1', SIMPLEFIN_ACCESS_URL: 'https://u:p@bridge.example/simplefin' })
type E = ReturnType<typeof env>
const call = async (e: E, method: string, path: string, body?: unknown) => {
  const r = await app.request(path, { method, headers: { 'Content-Type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body) }, e)
  return { status: r.status, json: (await r.json()) as any }
}
const spent = async (e: E) => ((await call(e, 'GET', '/api/transactions')).json as { Description: string; Amount: number }[]).map((r) => [r.Description, r.Amount])
const tx = (id: string, day: string, description: string, amount: string) => ({ id, posted: Date.parse(`${day}T12:00:00Z`) / 1000, description, amount })
const sync = (e: E, ...transactions: object[]) => runSync(e, new Date('2026-03-10T12:00:00Z'),
  (async () => Response.json({ accounts: [{ id: 'A', name: 'Card', org: { name: 'Chase' }, balance: '0', transactions }] })) as unknown as typeof fetch)
const dinner = (id = 'T1', day = '2026-03-05', amount = '-200.00') => tx(id, day, 'DINNER', amount)

test('reports count the share, a settlement and money coming in count nothing, the transaction keeps its full amount', async () => {
  const e = env()
  await sync(e, dinner(), tx('T2', '2026-03-06', 'ZELLE TO SAM', '-65.00'), tx('T3', '2026-03-07', 'ZELLE FROM FRIENDS', '240.00'))
  expect(await spent(e)).toEqual([['DINNER', 200], ['ZELLE TO SAM', 65]])
  expect((await call(e, 'PUT', '/api/shares', { ids: ['T1'], share: 50.25 })).json).toEqual({ updated: 1 })
  await call(e, 'PUT', '/api/shares', { ids: ['T2'], share: 0 })
  expect(await spent(e)).toEqual([['DINNER', 50.25]])
  expect((await call(e, 'GET', '/api/overview')).json.expenses.map((x: any) => x.Amount)).toEqual([50.25])
  expect((await call(e, 'GET', '/api/transaction-details')).json.map((x: any) => [x.Amount, x.Share])).toEqual([[200, 50.25], [65, 0], [-240, null]])
  await call(e, 'PUT', '/api/shares', { ids: ['T1', 'T2'], share: null })
  expect(await spent(e)).toEqual([['DINNER', 200], ['ZELLE TO SAM', 65]])
})

test('a share that makes no sense is refused and nothing is saved', async () => {
  const e = env()
  await sync(e, dinner(), tx('T3', '2026-03-07', 'ZELLE FROM FRIENDS', '240.00'))
  for (const share of [-1, 200.01, '50', undefined]) expect((await call(e, 'PUT', '/api/shares', { ids: ['T1'], share })).status).toBe(400)
  expect((await call(e, 'PUT', '/api/shares', { ids: ['T1', 'T3'], share: 0 })).status).toBe(400) // money coming in
  expect((await call(e, 'PUT', '/api/shares', { ids: ['T1', 'gone'], share: 5 })).status).toBe(404)
  expect((await call(e, 'PUT', '/api/shares', { ids: [], share: 5 })).status).toBe(400)
  expect(await spent(e)).toEqual([['DINNER', 200]])
})

test('a share survives a sync: same id, tip added, and an id the bank reissued', async () => {
  const e = env()
  await sync(e, dinner())
  await call(e, 'PUT', '/api/shares', { ids: ['T1'], share: 50 })
  await sync(e, dinner())
  expect(await spent(e)).toEqual([['DINNER', 50]])
  await sync(e, dinner('T1', '2026-03-06', '-230.00'))
  expect(await spent(e)).toEqual([['DINNER', 50]])
  await sync(e, dinner('T1-REISSUED', '2026-03-07', '-230.00'))
  expect(await spent(e)).toEqual([['DINNER', 50]])
  await sync(e, dinner('T1-REISSUED', '2026-03-07', '-30.00')) // posted lower than the share
  expect(await spent(e)).toEqual([['DINNER', 30]])
})

test('two identical bills: only the one with a share keeps it when both ids are reissued', async () => {
  const e = env()
  await sync(e, dinner('T1'), dinner('T2'))
  await call(e, 'PUT', '/api/shares', { ids: ['T2'], share: 50 })
  await sync(e, dinner('N1'), dinner('N2'))
  expect((await spent(e)).map((x) => x[1]).sort()).toEqual([200, 50])
})

test('a bank rename that drops the row as a duplicate moves its share to the row that stays', async () => {
  const e = env()
  const ins = e.DB.prepare("INSERT INTO transactions(id, date, description, amount_cents, bank, is_expense) VALUES (?, '2026-03-05', 'DINNER', 20000, ?, 1)")
  await e.DB.batch([ins.bind('old', 'Venture X'), ins.bind('new', 'Capital One')])
  await call(e, 'PUT', '/api/shares', { ids: ['old'], share: 50 })
  expect(await renameBank(e.DB, { bank: 'Venture X', account: '', into: 'Capital One' })).toEqual({ renamed: 0, duplicates: 1 })
  expect(await spent(e)).toEqual([['DINNER', 50]])
})

test('an expense a friend paid for counts on its own date and category, survives re-categorizing, and can be deleted', async () => {
  const e = env()
  const brunch = { date: '2026-02-14', description: 'Brunch', amount: 40, category: 'Food & Dining', sub_category: '' }
  const { status, json } = await call(e, 'POST', '/api/friend-expenses', brunch)
  expect(status).toBe(201)
  await recategorize(e.DB)
  expect((await call(e, 'GET', '/api/transactions')).json).toEqual([{ Date: '2026-02-14', Description: 'Brunch', Amount: 40, Enhanced_Category: 'Food & Dining', Sub_Category: 'General' }])
  expect((await call(e, 'GET', '/api/friend-expenses')).json).toEqual([{ ...brunch, id: json.id, sub_category: 'General' }])
  for (const bad of [{ date: '2026-02-30' }, { date: '' }, { amount: 0 }, { amount: -4 }, { amount: '40' }, { category: ' ' }, { description: '' }])
    expect((await call(e, 'POST', '/api/friend-expenses', { ...brunch, ...bad })).status).toBe(400)
  expect((await call(e, 'DELETE', `/api/friend-expenses/${json.id}`)).status).toBe(200)
  expect((await call(e, 'DELETE', `/api/friend-expenses/${json.id}`)).status).toBe(404)
  expect(await spent(e)).toEqual([])
})
