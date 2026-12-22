import { afterEach, expect, test, vi } from 'vitest'
import { actualIncome, problem, type Rule } from './income'
import { app } from './index'
import { runSync } from './simplefin'
import { sqliteD1 } from './sqlite-d1'

afterEach(() => { vi.unstubAllGlobals(); vi.useRealTimers() })

const rule = (id: number, over: Partial<Rule> = {}): Rule => ({ id, person: 'Pat', simplefin_account_id: 'CHK', pattern: 'ACME', shift_days: 0, ...over })
const dep = (rule_id: number, dollars: number, ...dates: string[]) => dates.map((date) => ({ rule_id, date, amount_cents: dollars * 100 }))
const MAIN = dep(1, 2000, '2026-10-05', '2026-10-19', '2026-11-02', '2026-11-16', '2026-11-30', '2026-12-14')
const SPLIT = dep(2, 600, '2026-10-03', '2026-10-17', '2026-10-31', '2026-11-14', '2026-11-28', '2026-12-12')
const TODAY = '2026-12-22'

test('split pay is added up in the month of its payday; the current month is left to the manual entry', () => {
  expect(actualIncome([rule(1), rule(2, { shift_days: 2 })], [...MAIN, ...SPLIT], ['Pat'], TODAY))
    .toEqual([{ person: 'Pat', month: '2026-10', amount: 5200 }, { person: 'Pat', month: '2026-11', amount: 7800 }]) // Oct 31's 600 is November's
})

test('a month with a missing payday is not reported, whether it is missing at the start, the middle, the end, or from one half of split pay', () => {
  const months = (deps: ReturnType<typeof dep>, rules = [rule(1)]) => actualIncome(rules, deps, ['Pat'], TODAY).map((x) => x.month)
  expect(months(MAIN)).toEqual(['2026-10', '2026-11'])
  expect(months(MAIN.filter((d) => d.date >= '2026-11-16'))).toEqual([]) // history starts mid-November
  expect(months(MAIN.filter((d) => d.date !== '2026-11-16'))).toEqual(['2026-10'])
  expect(months(MAIN.filter((d) => d.date <= '2026-11-02'))).toEqual(['2026-10']) // stopped matching
  expect(months([...MAIN, ...SPLIT.filter((d) => d.date < '2026-11-01')], [rule(1), rule(2, { shift_days: 2 })])).toEqual(['2026-10'])
  expect(actualIncome([rule(1)], MAIN, [], TODAY)).toEqual([]) // nobody by that name in the manual entries
})

test('a late paycheck is a problem, one that is only a few days late is not', () => {
  expect(problem(rule(1), MAIN, ['Pat'], '2027-01-01')).toBeNull() // due Dec 28
  expect(problem(rule(1), MAIN, ['Pat'], '2027-01-02')).toMatch(/expected around 2026-12-28/)
  expect(problem(rule(1), MAIN, ['Sam'], TODAY)).toMatch(/no manual income source for Pat/)
})

const tx = (id: string, d: string, amount: string, description: string, over: object = {}) => ({ id, posted: Date.parse(`${d}T12:00:00Z`) / 1000, amount, description, ...over })
const TXS = [
  ...MAIN.map((d, i) => tx(`P${i}`, d.date, '2000.00', '123 Acme Payroll')), tx('Z', '2026-11-27', '20.00', 'Zelle from Sam'), tx('R', '2026-11-03', '-1500.00', 'ACME APARTMENTS RENT'),
  tx('Q', '2026-12-22', '2000.00', 'ACME PAYROLL', { pending: true }),
]
const feed = (transactions: object[] = TXS, id = 'CHK') => async (_u: string) => Response.json({ accounts: [{ id, name: 'Checking', org: { name: 'Bank' }, balance: '10', transactions }] })
const NOW = new Date(`${TODAY}T12:00:00Z`)

async function setup() {
  vi.useFakeTimers({ now: NOW, toFake: ['Date'] })
  const e = { DB: sqliteD1(), SIMPLEFIN_ACCESS_URL: 'https://u:p@bridge.example/simplefin', DEV_BYPASS_AUTH: '1' }
  await e.DB.exec(`INSERT INTO recurring_items(kind, id, person, amount_cents, frequency) VALUES ('income', 'i1', 'Pat', 190000, 'Bi-weekly');
    INSERT INTO settings(key, value) VALUES ('simplefin_accounts', '{"CHK":{"name":"Checking","org":"Bank","custom_bank":"","net_worth":true,"transactions":false,"last_seen":""}}')`)
  const call = (method: string, path: string, body?: unknown) => app.request(path, { method, ...(body ? { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : {}) }, e)
  const list = async () => (await (await call('GET', '/api/income-rules')).json()) as { id: number; problem: string | null; deposits: { date: string }[] }[]
  return { e, call, list }
}
const BODY = { person: 'Pat', simplefin_account_id: 'CHK', pattern: 'acme', shift_days: 0 }

test('adding a rule backfills its paychecks only, feeds the Overview, and never touches transactions', async () => {
  const { e, call, list } = await setup()
  const fetched = vi.fn(feed()); vi.stubGlobal('fetch', fetched)
  const res = await call('POST', '/api/income-rules', BODY)
  expect([res.status, await res.json()]).toEqual([201, { id: 1, matched: 6 }]) // not the Zelle, the rent, or the pending one
  expect(fetched.mock.calls[0]![0]).toContain(`start-date=${NOW.getTime() / 1000 - 89 * 86400}`)
  const ov = (await (await call('GET', '/api/overview')).json()) as { inputs: { actual_income: unknown } }
  expect(ov.inputs.actual_income).toEqual([{ person: 'Pat', month: '2026-10', amount: 4000 }, { person: 'Pat', month: '2026-11', amount: 6000 }])
  expect((await e.DB.prepare('SELECT * FROM transactions').all()).results).toEqual([])

  expect((await call('POST', '/api/income-rules', { ...BODY, pattern: 'payroll' })).status).toBe(400) // the same deposits would count twice
  expect(await list()).toHaveLength(1)
  expect((await call('DELETE', '/api/income-rules/1')).status).toBe(200)
  expect((await e.DB.prepare('SELECT * FROM income_deposits').all()).results).toEqual([])
  expect((await call('DELETE', '/api/income-rules/1')).status).toBe(404)
})

test('bad rules are refused and nothing is saved', async () => {
  const { call, list } = await setup()
  vi.stubGlobal('fetch', feed())
  for (const bad of [{ pattern: 'ac' }, { pattern: 'nope' }, { person: 'Sam' }, { shift_days: 1.5 }, { shift_days: -1 }, { simplefin_account_id: '' }, { simplefin_account_id: 'OTHER' }])
    expect((await call('POST', '/api/income-rules', { ...BODY, ...bad })).status).toBe(400)
  vi.stubGlobal('fetch', async () => new Response('', { status: 403 }))
  expect((await call('POST', '/api/income-rules', BODY)).status).toBe(502)
  expect(await list()).toEqual([])
})

test('a sync adds new paychecks with Transactions off, survives reissued ids and a reconnected account, and warns when one is late', async () => {
  const { e, call, list } = await setup()
  vi.stubGlobal('fetch', feed(TXS.slice(0, 5)))
  await call('POST', '/api/income-rules', BODY)
  const sync = (now: Date, txs: object[], id?: string) => runSync(e, now, feed(txs, id) as unknown as typeof fetch)
  const s = await sync(NOW, [tx('NEW-ID', '2026-11-30', '2000.00', 'ACME PAYROLL'), TXS[5]!], 'CHK-2') // the account came back under a new id
  expect(s).toMatchObject({ ok: true, added: 0 })
  expect(s.warnings).toBeUndefined()
  expect((await list())[0]!.deposits.map((d) => d.date)).toEqual(['2026-12-14', '2026-11-30', '2026-11-16', '2026-11-02', '2026-10-19', '2026-10-05'])
  expect((await e.DB.prepare('SELECT * FROM transactions').all()).results).toEqual([])
  expect((await sync(new Date('2027-01-10T12:00:00Z'), [], 'CHK-2')).warnings?.[0]).toMatch(/^Income "acme" \(Pat\): A paycheck was expected around 2026-12-28/)
})
