import { expect, test, vi } from 'vitest'
import { renameBank } from './banks'
import { app } from './index'
import { recategorize } from './rules'
import { householdTest } from './shared'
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
  expect((await call(e, 'GET', '/api/shared')).json.friends).toEqual([{ ...brunch, id: json.id, sub_category: 'General', repayments: [], total: null, paid_by: null, trip: null }])
  for (const bad of [{ date: '2026-02-30' }, { date: '' }, { amount: 0 }, { amount: -4 }, { amount: '40' }, { category: ' ' }, { description: '' }])
    expect((await call(e, 'POST', '/api/friend-expenses', { ...brunch, ...bad })).status).toBe(400)
  expect((await call(e, 'DELETE', `/api/friend-expenses/${json.id}`)).status).toBe(200)
  expect((await call(e, 'DELETE', `/api/friend-expenses/${json.id}`)).status).toBe(404)
  expect(await spent(e)).toEqual([])
})

// A checking account with Transactions off, next to the card.
const checking = (e: E, card: object[], ...lines: object[]) => runSync(e, new Date('2026-03-10T12:00:00Z'), (async () => Response.json({ accounts: [
  { id: 'A', name: 'Card', org: { name: 'Chase' }, balance: '0', transactions: card }, { id: 'C', name: 'Checking', org: { name: 'Chase' }, balance: '0', transactions: lines }] })) as unknown as typeof fetch)
const off = (e: E) => e.DB.prepare("INSERT INTO settings(key, value) VALUES ('simplefin_accounts', ?)").bind(JSON.stringify({ C: { name: 'Checking', org: 'Chase', custom_bank: '', net_worth: true, transactions: false, last_seen: '' } })).run()
const state = async (e: E) => (await call(e, 'GET', '/api/shared')).json
const fromSam = tx('Z1', '2026-03-06', 'Zelle payment from SAM', '240.00'), toAmy = tx('Z2', '2026-03-07', 'VENMO PAYMENT', '-65.00')
const pay = (payment_id: string | null, amount: number) => ({ payment_id, date: '2026-03-06', description: 'Sam', amount })

test('a sync keeps only person-to-person lines of accounts with Transactions off, and none of them is spending', async () => {
  const e = env(); await off(e)
  await checking(e, [dinner()], fromSam, toAmy, tx('R', '2026-03-01', 'RENT', '-1800.00'))
  expect((await state(e)).payments.map((p: any) => [p.id, p.incoming, p.amount, p.left])).toEqual([['C:Z2', false, 65, 65], ['C:Z1', true, 240, 240]])
  expect(await spent(e)).toEqual([['DINNER', 200]])
})

test('one payment tallies against two bills, never for more than it was, and spending follows the share only', async () => {
  const e = env(); await off(e)
  await checking(e, [dinner(), tx('T2', '2026-03-05', 'BOWLING', '-120.00')], fromSam, toAmy)
  const bill = (id: string, share: number, ...repayments: object[]) => call(e, 'PUT', '/api/shared/bills', { bills: [{ id, share, repayments }] })
  expect((await bill('T1', 50, pay('C:Z1', 150))).status).toBe(200)
  expect((await bill('T2', 30, pay('C:Z1', 90.01))).json.error).toContain('Only $90.00')
  expect((await bill('T2', 30, pay('C:Z1', 90))).status).toBe(200)
  expect((await bill('T1', 50, pay('C:Z1', 140), pay(null, 10))).status).toBe(200) // editing frees its own part first
  expect((await state(e)).payments.find((p: any) => p.id === 'C:Z1').left).toBe(10)
  for (const bad of [[pay('C:Z2', 5)], [pay('gone', 5)], [pay('C:Z1', 1), pay('C:Z1', 1)], [pay(null, 0)], [{ ...pay(null, 5), date: 'x' }], 'x']) expect((await call(e, 'PUT', '/api/shared/bills', { bills: [{ id: 'T1', share: 1, repayments: bad }] })).status).toBe(400)
  expect((await bill('T1', 201)).status).toBe(400)
  expect((await spent(e)).map((x) => x[1])).toEqual([50, 30])
  expect((await state(e)).bills.find((b: any) => b.id === 'T1').repayments).toHaveLength(2)
  await call(e, 'PUT', '/api/shares', { ids: ['T1'], share: null }) // back to the full amount frees the payment
  expect((await state(e)).payments.find((p: any) => p.id === 'C:Z1').left).toBe(150)
})

test('the tally survives the bank reissuing the ids of the bill and of the payment', async () => {
  const e = env(); await off(e)
  await checking(e, [dinner()], fromSam)
  await call(e, 'PUT', '/api/shared/bills', { bills: [{ id: 'T1', share: 50, repayments: [pay('C:Z1', 150)] }] })
  await checking(e, [dinner('T1-NEW')], { ...fromSam, id: 'Z1-NEW' })
  const s = await state(e)
  expect(s.bills.map((b: any) => [b.id, b.share, b.repayments.length])).toEqual([['T1-NEW', 50, 1]])
  expect(s.payments.map((p: any) => [p.id, p.left])).toEqual([['C:Z1', 90]])
  await checking(e, [dinner('T1-NEW')], fromSam, { ...fromSam, id: 'Z9' }) // a real second payment of the same amount
  expect((await state(e)).payments).toHaveLength(2)
})

test('something a friend paid for takes an outgoing payment, can be edited, and deleting it frees the payment', async () => {
  const e = env(); await off(e)
  await checking(e, [], fromSam, toAmy)
  const brunch = { date: '2026-02-14', description: 'Brunch', amount: 40, category: 'Dining' }
  expect((await call(e, 'POST', '/api/friend-expenses', { ...brunch, repayments: [pay('C:Z1', 40)] })).status).toBe(400) // money in
  const { json: { id } } = await call(e, 'POST', '/api/friend-expenses', { ...brunch, repayments: [pay('C:Z2', 40)] })
  expect((await call(e, 'PUT', `/api/friend-expenses/${id}`, { ...brunch, amount: 65, repayments: [pay('C:Z2', 65)] })).status).toBe(200)
  expect(await spent(e)).toEqual([['Brunch', 65]])
  expect((await call(e, 'PUT', '/api/friend-expenses/gone', brunch)).status).toBe(404)
  await call(e, 'DELETE', `/api/friend-expenses/${id}`)
  expect((await state(e)).payments.find((p: any) => p.id === 'C:Z2').left).toBe(65)
})

test('the 90-day bank check adds only what is new, from accounts with Transactions off, and says so when there is no bank link', async () => {
  const e = env(); await off(e)
  let url = ''
  vi.stubGlobal('fetch', async (u: string) => { url = u; return Response.json({ accounts: [{ id: 'A', name: 'Card', transactions: [tx('X', '2026-01-02', 'VENMO *COFFEE', '-5.00')] }, { id: 'C', name: 'Checking', transactions: [fromSam, toAmy] }] }) })
  try {
    expect((await call(e, 'POST', '/api/shared/payments/refresh', {})).json).toEqual({ added: 2 })
    expect((await call(e, 'POST', '/api/shared/payments/refresh', {})).json).toEqual({ added: 0 })
    expect(Math.round((Date.now() / 1000 - Number(new URL(url).searchParams.get('start-date'))) / 86400)).toBe(89)
  } finally { vi.unstubAllGlobals() }
  expect((await call({ ...e, SIMPLEFIN_ACCESS_URL: '' }, 'POST', '/api/shared/payments/refresh', {})).json.error).toContain('not linked')
})

test('several bills are saved together against one payment, all or none', async () => {
  const e = env(); await off(e)
  await checking(e, [dinner(), tx('T2', '2026-03-05', 'BOWLING', '-120.00')], fromSam)
  const put = (...bills: object[]) => call(e, 'PUT', '/api/shared/bills', { bills })
  const one = { id: 'T1', share: 50, repayments: [pay('C:Z1', 150)] }, two = { id: 'T2', share: 30, repayments: [pay('C:Z1', 90)] }
  expect((await put(one, { ...two, repayments: [pay('C:Z1', 90.01)] })).json.error).toContain('Only $240.00') // too much over both together
  for (const bad of [{ ...two, share: 121 }, { ...two, id: 'gone' }, one]) expect((await put(one, bad)).status).toBeGreaterThanOrEqual(400)
  expect((await state(e)).bills).toEqual([])
  expect((await put()).status).toBe(400)
  expect((await put(one, two)).status).toBe(200)
  expect((await spent(e)).map((x) => x[1])).toEqual([50, 30])
  expect((await put({ ...one, repayments: [pay('C:Z1', 140)] }, { ...two, repayments: [pay('C:Z1', 100)] })).status).toBe(200) // moved between them
  expect((await state(e)).payments[0].left).toBe(0)
})

test('"ZEL" lines are kept too, and transfers inside the household are marked by the names in the Inputs tab', async () => {
  const e = env(); await off(e)
  await e.DB.prepare("INSERT INTO recurring_items(id, kind, person, amount_cents) VALUES ('1', 'income', 'Pat Doe', 1), ('2', 'income', 'Jo', 1), ('3', 'income', ' ', 1)").run()
  const line = (id: string, d: string) => tx(id, '2026-03-05', d, '-10.00')
  await checking(e, [], line('1', 'ZEL TO SAM SMITH'), line('2', 'ZEL TO PAT D'), line('3', 'Zelle payment to jo 123'), line('4', 'ZEL TO JOHN'), line('5', 'ZELDA GAMES'))
  expect((await state(e)).payments.map((p: any) => [p.description, p.household])).toEqual([
    ['ZEL TO SAM SMITH', false], ['ZEL TO PAT D', true], ['Zelle payment to jo 123', true], ['ZEL TO JOHN', false]])
  expect(householdTest([])('ZEL TO PAT')).toBe(false)
  expect(householdTest(['A.'])('ZEL TO AB')).toBe(false) // a name is text, not a pattern
})
