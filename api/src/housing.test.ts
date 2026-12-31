import { afterEach, beforeEach, expect, test, vi } from 'vitest'
import { app } from './index'
import { runSync } from './simplefin'
import { sqliteD1 } from './sqlite-d1'

const NOW = new Date('2026-12-22T12:00:00Z')
beforeEach(() => { vi.useFakeTimers({ now: NOW, toFake: ['Date'] }) })
afterEach(() => { vi.unstubAllGlobals(); vi.useRealTimers() })
const tx = (id: string, d: string, amount: string, description: string, over: object = {}) => ({ id, posted: Date.parse(`${d}T12:00:00Z`) / 1000, amount, description, ...over })
const RENT = [tx('R1', '2026-10-01', '-2000.00', 'BILT HOUSING ACH 88121 WEB'), tx('R2', '2026-11-02', '-2000.00', 'BILT HOUSING ACH 90417 WEB'), tx('R3', '2026-12-01', '-2010.00', 'BILT HOUSING ACH 93001 WEB')]
const OTHER = [tx('C', '2026-12-05', '-300.00', 'BILT CARD PAYMENT'), tx('G', '2026-12-06', '-40.00', 'GROCERY'), tx('B', '2026-12-08', '-450.00', 'BIG FURNITURE'), tx('I', '2026-12-07', '500.00', 'RENT REFUND'), tx('P', '2026-12-21', '-2000.00', 'BILT HOUSING ACH 1', { pending: true })]
const feed = (transactions: object[], id = 'CHK') => (async () => Response.json({ accounts: [{ id, name: 'Checking', org: { name: 'Bank' }, balance: '10', transactions }] })) as unknown as typeof fetch

async function setup(transactions: object[] = [...RENT, ...OTHER], sync = true) {
  const e = { DB: sqliteD1(), ACCESS_TEAM_DOMAIN: '', ACCESS_AUD: '', DEV_BYPASS_AUTH: '1', SIMPLEFIN_ACCESS_URL: 'https://u:p@bridge.example/simplefin' }
  await e.DB.prepare("INSERT INTO settings(key, value) VALUES ('simplefin_accounts', ?)").bind(JSON.stringify({ CHK: { name: 'Checking', org: 'Bank', custom_bank: '', net_worth: true, transactions: false, last_seen: '' } })).run()
  if (sync) await runSync(e, NOW, feed(transactions))
  const bank = vi.fn()
  vi.stubGlobal('fetch', bank) // only the sync may wait for SimpleFIN
  const call = async (method: string, path: string, body?: unknown) => {
    const r = await app.request(path, { method, headers: { 'Content-Type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body) }, e)
    return { status: r.status, json: (await r.json()) as any }
  }
  const spent = async () => (await call('GET', '/api/transactions')).json.map((x: any) => [x.Date, x.Amount, x.Enhanced_Category])
  const charge = (id: string, date: string, cents: number, category: string, expense = 1) => e.DB.prepare('INSERT INTO transactions(id, date, description, amount_cents, enhanced_category, is_expense) VALUES (?, ?, ?, ?, ?, ?)').bind(id, date, id, cents, category, expense).run()
  return { e, call, spent, charge, bank }
}
const RULE = { simplefin_account_id: 'CHK', pattern: 'BILT HOUSING ACH', kind: 'Rent' }

test('likely payments are found and grouped by wording, without saving anything', async () => {
  const { call, spent } = await setup()
  const found = (await call('POST', '/api/bill-rules/find', {})).json
  expect(found.map((g: any) => [g.pattern, g.payments.length])).toEqual([['BILT CARD PAYMENT', 1], ['BILT HOUSING ACH', 3]])
  expect((await call('POST', '/api/bill-rules/find', { search: 'big' })).json.map((g: any) => g.pattern)).toEqual(['BIG FURNITURE'])
  expect(await spent()).toEqual([])
})

test('a rule adds past payments and each sync adds new ones, and only those', async () => {
  const { e, call, spent } = await setup()
  expect((await call('POST', '/api/bill-rules', RULE)).json).toMatchObject({ matched: 3 })
  const three = [['2026-10-01', 2000, 'Rent'], ['2026-11-02', 2000, 'Rent'], ['2026-12-01', 2010, 'Rent']]
  expect(await spent()).toEqual(three)
  const next = tx('R4', '2027-01-04', '-2010.00', 'BILT HOUSING ACH 95555 WEB')
  await runSync(e, new Date('2027-01-05T12:00:00Z'), feed([{ ...RENT[2]!, id: 'R3-NEW' }, next, ...OTHER])) // December comes back under a new id
  expect(await spent()).toEqual([...three, ['2027-01-04', 2010, 'Rent']])
  expect((await call('GET', '/api/overview')).json.expenses.every((x: any) => x.Prepaid)).toBe(true) // never extended as a daily pace
  const [r] = (await call('GET', '/api/bill-rules')).json
  await call('DELETE', `/api/bill-rules/${r.id}`)
  expect(await spent()).toEqual([])
})

test('a payment already counted from a card file is skipped, whichever arrives first', async () => {
  const { call, spent, charge } = await setup()
  await charge('CARD OCT', '2026-10-01', 200000, 'Rent')
  await call('POST', '/api/bill-rules', RULE)
  await charge('CARD NOV', '2026-11-10', 200000, 'Other') // same amount, another category
  await charge('PAYMENT DEC', '2026-12-01', 201000, 'Rent', 0) // not an expense, so it hides nothing
  expect(await spent()).toEqual([['2026-10-01', 2000, 'Rent'], ['2026-11-10', 2000, 'Other'], ['2026-12-01', 2010, 'Rent']])
  expect((await call('GET', '/api/bill-rules')).json[0].payments.map((p: any) => p.counted)).toEqual([true, false, false])
  await charge('RENT FAR', '2026-12-12', 100, 'Rent') // 11 days away
  expect(await spent()).toHaveLength(4)
})

test('a mortgage works the same way, and a recurring payment for it or a missing month is flagged', async () => {
  const { e, call, spent } = await setup([tx('M', '2026-11-05', '-1800.00', 'ACME MORTGAGE PMT')])
  expect((await call('POST', '/api/bill-rules', { ...RULE, pattern: 'acme mortgage', kind: 'Mortgage' })).status).toBe(201)
  expect(await spent()).toEqual([['2026-11-05', 1800, 'Mortgage']])
  expect((await call('GET', '/api/bill-rules')).json[0].problem).toMatch(/No payment has matched since 2026-11-05/)
  expect((await runSync(e, NOW, feed([]))).warnings?.[0]).toMatch(/Mortgage.*No payment has matched/)
  await e.DB.prepare("INSERT INTO recurring_items(id, kind, description, category, amount_cents) VALUES ('1', 'payment', 'House', 'Mortgage', 180000)").run()
  expect((await call('GET', '/api/bill-rules')).json[0].problem).toMatch(/"House" is also a recurring payment/)
})

test('a rule follows an account that comes back under a new id, and bad rules are refused', async () => {
  const { e, call, spent } = await setup()
  for (const bad of [{ pattern: 'BI' }, { pattern: 'nothing like it' }, { kind: 'Boat' }, { kind: 'toString' }, { simplefin_account_id: '' }, { simplefin_account_id: 'other' }]) expect((await call('POST', '/api/bill-rules', { ...RULE, ...bad })).status, JSON.stringify(bad)).toBe(400)
  await call('POST', '/api/bill-rules', RULE)
  expect((await call('POST', '/api/bill-rules', RULE)).status).toBe(400) // already counted by the first
  await runSync(e, NOW, feed([tx('X', '2026-12-20', '-55.00', 'BILT HOUSING ACH 7')], 'CHK2'))
  expect(await spent()).toHaveLength(4)
  expect((await call('DELETE', '/api/bill-rules/99')).status).toBe(404)
})

test('searching and adding never wait for SimpleFIN; they use what the syncs collected', async () => {
  const none = await setup([], false)
  for (const [path, body] of [['/api/bill-rules/find', {}], ['/api/bill-rules', RULE]] as const) expect(await none.call('POST', path, body)).toMatchObject({ status: 409, json: { error: expect.stringMatching(/Sync now/) } })
  const { e, call, bank } = await setup()
  await runSync(e, new Date('2027-01-05T12:00:00Z'), feed([{ ...RENT[2]!, id: 'R3-NEW' }, tx('R4', '2027-01-04', '-2010.00', 'BILT HOUSING ACH 95555 WEB')])) // a later, shorter window
  const kept = async () => (await call('POST', '/api/bill-rules/find', { search: 'housing' })).json.flatMap((g: any) => g.payments.map((p: any) => p.date))
  expect(await kept()).toEqual(['2027-01-04', '2026-12-01', '2026-11-02', '2026-10-01'])
  await runSync(e, new Date('2027-01-20T12:00:00Z'), feed([]))
  expect(await kept()).toEqual(['2027-01-04', '2026-12-01', '2026-11-02'])
  expect((await call('POST', '/api/bill-rules', RULE)).json).toMatchObject({ matched: 3 })
  expect((await e.DB.prepare("SELECT value FROM settings WHERE key = 'bill_candidates'").first<{ value: string }>())!.value).not.toContain('GROCERY')
  expect(bank).not.toHaveBeenCalled()
})
