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
const sync = (e: E, id = 'P1', amount = '-900.00') => runSync(e, new Date('2026-03-10T12:00:00Z'), (async () => Response.json({ accounts: [{ id: 'A', name: 'Card', org: { name: 'Chase' }, balance: '0',
  transactions: [{ id, posted: Date.parse('2026-03-05T12:00:00Z') / 1000, description: 'CAR INSURANCE', amount }, { id: 'R1', posted: Date.parse('2026-03-09T12:00:00Z') / 1000, description: 'INSURANCE REFUND', amount: '450.00' }] }] })) as unknown as typeof fetch)
const spent = async (e: E) => ((await call(e, 'GET', '/api/transactions')).json as { Date: string; Amount: number }[]).map((r) => [r.Date, r.Amount])
const put = (e: E, body: object) => call(e, 'PUT', '/api/prepaid', { id: 'P1', start: '2025-01-17', end: '2025-07-16', ...body })
const six = ['2025-01-17', '2025-02-17', '2025-03-17', '2025-04-17', '2025-05-17', '2025-06-17']

test('a prepaid charge counts in equal parts, and in full again once the plan is removed', async () => {
  const e = env(); await sync(e)
  expect((await put(e, {})).status).toBe(200)
  expect(await spent(e)).toEqual(six.map((d) => [d, 150]))
  const o = (await call(e, 'GET', '/api/overview')).json.expenses
  expect(o.map((x: any) => [x.Amount, x.Prepaid])).toEqual(six.map(() => [150, true]))
  expect((await call(e, 'GET', '/api/transaction-details')).json.map((x: any) => [x.Amount, x.Prepaid])).toEqual([[900, { start: '2025-01-17', end: '2025-07-16', cancelled: null, refund: 0 }], [-450, null]])
  await call(e, 'DELETE', '/api/prepaid/P1')
  expect(await spent(e)).toEqual([['2026-03-05', 900]])
})

test('cancelled early: the cost less the refund is spread over the months used', async () => {
  const e = env(); await sync(e)
  await put(e, { cancelled: '2025-03-20', refund: 450 })
  expect(await spent(e)).toEqual(six.slice(0, 3).map((d) => [d, 150]))
  await put(e, { cancelled: '2025-03-20', refund: 400 }) // the insurer kept a fee; every cent is still counted
  const parts = (await spent(e)).map((x) => x[1] as number)
  expect(parts).toHaveLength(3)
  expect(Math.round(parts.reduce((a, b) => a + b, 0) * 100)).toBe(50000)
  await put(e, { cancelled: '2025-01-17', refund: 900 }) // everything came back
  expect(await spent(e)).toEqual([])
})

test('months that have not come yet do not count, a month-end start stays at month ends, and only my share is spread', async () => {
  const e = env(); await sync(e)
  await put(e, { start: '2090-01-01', end: '2090-06-30' })
  expect(await spent(e)).toEqual([])
  await put(e, { start: '2025-01-31', end: '2025-04-29' })
  await call(e, 'PUT', '/api/shares', { ids: ['P1'], share: 100 })
  expect(await spent(e)).toEqual([['2025-01-31', 33.33], ['2025-02-28', 33.33], ['2025-03-31', 33.34]])
  await put(e, { start: '2015-01-01', end: '2024-12-31' })
  expect(await spent(e)).toHaveLength(120)
})

test('a plan and a share follow the charge when the bank reissues its id or the bank is renamed', async () => {
  const e = env(); await sync(e)
  await put(e, {}); await call(e, 'PUT', '/api/shares', { ids: ['P1'], share: 600 })
  await sync(e, 'P1-NEW')
  expect(await spent(e)).toEqual(six.map((d) => [d, 100]))
  await e.DB.prepare("INSERT INTO transactions(id, date, description, amount_cents, bank, account, is_expense) SELECT 'COPY', date, description, amount_cents, 'Chase Two', account, 1 FROM transactions WHERE id = 'P1-NEW'").run()
  await renameBank(e.DB, { bank: 'Chase', account: 'Card', into: 'Chase Two' }) // P1-NEW is dropped as a copy
  expect(await spent(e)).toEqual(six.map((d) => [d, 100]))
})

test('a plan that makes no sense is refused', async () => {
  const e = env(); await sync(e)
  for (const bad of [{ start: '2025-02-30' }, { end: '2025-01-16' }, { end: '2035-01-17' }, { cancelled: '2025-07-17' }, { cancelled: '2025-01-16' }, { cancelled: 'soon' }, { refund: 10 }, { cancelled: '2025-02-01', refund: 900.01 },
    { cancelled: '2025-02-01', refund: -1 }, { id: 'R1' }]) expect((await put(e, bad)).status, JSON.stringify(bad)).toBe(400)
  expect((await put(e, { id: 'gone' })).status).toBe(404)
  expect(await spent(e)).toEqual([['2026-03-05', 900]])
})
