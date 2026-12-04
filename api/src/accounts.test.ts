import { afterEach, expect, test, vi } from 'vitest'
import { app } from './index'
import { runSync } from './simplefin'
import { sqliteD1 } from './sqlite-d1'

// Seed mirrors golden/golden.py's (relabel_account, flip_signs, sign_stats): [date, description, bank category, cents, bank, account, id].
const VX = 'Venture X (4688)'
const SEED: [string, string, string, number, string, string, string][] = [
  ['2026-01-03', 'SOUTHWES AIR 5262', 'Airlines', 30150, 'Discover', '', 'r0'],
  ['2026-01-10', 'UBER *TRIP', 'Services', 1840, 'Capital One', VX, 'r1'],
  ['2026-01-11', 'UBER *TRIP', 'Services', 1840, 'Capital One', '', 'r2'],
  ['2026-01-12', 'COFFEE', 'Services', -450, 'Capital One', VX, 'r3'],   // pre-fix wrong sign
  ['2026-01-13', 'COFFEE', 'Services', 450, 'Capital One', VX, 'r4'],
  ['2026-01-14', 'BOOKSTORE', 'Shopping', -3000, 'Capital One', VX, 'r5'],
  ['2026-01-20', 'CAPITAL ONE AUTOPAY PYMT', 'Payment/Credit', -50000, 'Capital One', VX, 'r6'], // a transfer: legitimately negative
  ['2026-01-21', 'NETFLIX.COM', 'Services', 1549, 'Discover', '', 'r7'],
  ['2026-01-21', 'NETFLIX.COM', 'Services', 1549, 'Discover', '', 'r8'], // a real same-day repeat
]
const fresh = async () => {
  const DB = sqliteD1()
  for (const [date, d, cat, cents, bank, account, id] of SEED) {
    const transfer = cat === 'Payment/Credit'
    await DB.prepare('INSERT INTO transactions(id,date,description,amount_cents,category,enhanced_category,bank,account,is_return,is_expense) VALUES (?,?,?,?,?,?,?,?,0,?)')
      .bind(id, date, d, cents, cat, transfer ? 'Payment/Credit' : cat, bank, account || null, cents > 0 && !transfer ? 1 : 0).run()
  }
  return { DB, ACCESS_TEAM_DOMAIN: '', ACCESS_AUD: '', DEV_BYPASS_AUTH: '1' }
}
const post = (env: object, path: string, body: unknown) => app.request(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }, env)
const all = async (e: { DB: D1Database }) => (await e.DB.prepare('SELECT id, bank, amount_cents, is_expense FROM transactions ORDER BY id').all()).results as { id: string; bank: string; amount_cents: number; is_expense: number }[]
const by = <T extends { id: string }>(rows: T[]) => Object.fromEntries(rows.map((r) => [r.id, r])) as Record<string, T | undefined>

test('relabel moves one account by name, whatever bank its rows carry, and leaves real repeats alone', async () => {
  const e = await fresh()
  await e.DB.prepare("UPDATE transactions SET bank = 'Capital One (Pat)' WHERE id = 'r4'").run() // the same account under a drifted bank name
  expect(await (await post(e, '/api/accounts/relabel', { account: VX, bank: 'Capital One Venture X' })).json()).toEqual({ renamed: 5, duplicates: 0 })
  const rows = by(await all(e))
  for (const id of ['r1', 'r3', 'r4', 'r5', 'r6']) expect(rows[id]!.bank).toBe('Capital One Venture X')
  expect(rows.r2!.bank).toBe('Capital One') // blank account: never matched
  expect([rows.r7!.bank, rows.r8!.bank]).toEqual(['Discover', 'Discover']) // the golden collapses these; intended fix
})

test('a relabel drops only the rows it made redundant, and is a no-op when already under that label', async () => {
  const e = await fresh()
  await e.DB.prepare("INSERT INTO transactions(id,date,description,amount_cents,bank,account) VALUES ('d1','2026-01-10','UBER *TRIP',1840,'Venture','Venture X (4688)')").run()
  expect(await (await post(e, '/api/accounts/relabel', { account: VX, bank: 'Venture' })).json()).toEqual({ renamed: 4, duplicates: 1 })
  expect((await all(e)).some((r) => r.id === 'r1')).toBe(false) // r1 was the same charge as d1
  expect(await (await post(e, '/api/accounts/relabel', { account: VX, bank: 'Venture' })).json()).toEqual({ renamed: 0, duplicates: 0 })
})

const SF = { id: 'ACT-1', name: 'Sapphire', org: { name: 'Chase' }, balance: '10', transactions: [{ id: 'T1', posted: Date.parse('2026-03-05T12:00:00Z') / 1000, description: 'WHOLE FOODS', amount: '-42.17' }] }
const bridge = (accounts: object[]) => (async () => Response.json({ accounts })) as unknown as typeof fetch

test('the label sticks: the next sync keeps using it, and a blank label goes back to the bridge\'s bank name', async () => {
  const e = { ...(await fresh()), SIMPLEFIN_ACCESS_URL: 'https://u:p@bridge.example/simplefin' }
  const now = new Date('2026-03-10T12:00:00Z')
  await runSync(e, now, bridge([SF]))
  expect(await (await post(e, '/api/accounts/relabel', { account: 'Sapphire', bank: 'Chase Sapphire' })).json()).toEqual({ renamed: 1, duplicates: 0 })
  expect((await e.DB.prepare("SELECT bank_name FROM accounts WHERE simplefin_account_id = 'ACT-1'").first<{ bank_name: string }>())!.bank_name).toBe('Chase Sapphire')
  await runSync(e, now, bridge([{ ...SF, transactions: [...SF.transactions, { id: 'T2', posted: SF.transactions[0]!.posted, description: 'GAS', amount: '-30' }] }]))
  expect((await e.DB.prepare("SELECT DISTINCT bank FROM transactions WHERE account = 'Sapphire'").all()).results).toEqual([{ bank: 'Chase Sapphire' }])

  expect(await (await post(e, '/api/accounts/relabel', { account: 'Sapphire', bank: '' })).json()).toMatchObject({ renamed: 2 })
  expect((await e.DB.prepare("SELECT DISTINCT bank FROM transactions WHERE account = 'Sapphire'").all()).results).toEqual([{ bank: 'Chase' }])
  expect((await post(e, '/api/accounts/relabel', { account: VX, bank: '' })).status).toBe(400) // not a SimpleFIN account: nothing to go back to
})

test('flip signs turns only the negative spending rows positive and refreshes the expense flag; transfers stay', async () => {
  const e = await fresh()
  expect(await (await post(e, '/api/accounts/flip-signs', { account: VX })).json()).toEqual({ flipped: 2, duplicates: 0 }) // the golden also counts its NETFLIX collapse
  const rows = by(await all(e))
  expect(rows.r3).toMatchObject({ amount_cents: 450, is_expense: 1 })
  expect(rows.r5).toMatchObject({ amount_cents: 3000, is_expense: 1 })
  expect(rows.r6).toMatchObject({ amount_cents: -50000, is_expense: 0 }) // the autopay
  expect(rows.r4).toMatchObject({ amount_cents: 450, is_expense: 1 }) // already right: not inverted
  expect(await (await post(e, '/api/accounts/flip-signs', { account: VX })).json()).toEqual({ flipped: 0, duplicates: 0 }) // nothing left to do
})

test('a flipped row that now duplicates a corrected one is dropped, one for one; returns stay non-expenses', async () => {
  const e = await fresh()
  // r3 (-4.50 on 01-12) gets a corrected twin that was re-synced after the fix; a return is flipped but must not become an expense
  await e.DB.prepare("INSERT INTO transactions(id,date,description,amount_cents,category,enhanced_category,bank,account,is_return,is_expense) VALUES ('t1','2026-01-12','COFFEE',450,'Services','Services','Capital One',?,0,1)").bind(VX).run()
  await e.DB.prepare("INSERT INTO transactions(id,date,description,amount_cents,category,enhanced_category,bank,account,is_return,is_expense) VALUES ('ret','2026-01-15','RETURNED SHOES',-2000,'Shopping','Shopping','Capital One',?,1,0)").bind(VX).run()
  expect(await (await post(e, '/api/accounts/flip-signs', { account: VX })).json()).toEqual({ flipped: 2, duplicates: 1 })
  const rows = by(await all(e))
  expect(rows.r3).toBeUndefined()
  expect(rows.ret).toMatchObject({ amount_cents: 2000, is_expense: 0 })
})

test('sign stats count spending rows per named account, transfers excluded', async () => {
  const e = await fresh()
  expect(await (await app.request('/api/accounts/signs', {}, e)).json()).toEqual([{ account: VX, negative: 2, positive: 2 }]) // golden: [2, 2]
  await post(e, '/api/accounts/flip-signs', { account: VX })
  expect(await (await app.request('/api/accounts/signs', {}, e)).json()).toEqual([{ account: VX, negative: 0, positive: 4 }])
})

test('bad input and stale accounts are refused', async () => {
  const e = await fresh()
  expect((await post(e, '/api/accounts/relabel', {})).status).toBe(400)
  expect((await post(e, '/api/accounts/relabel', { account: VX })).status).toBe(400)
  expect((await post(e, '/api/accounts/flip-signs', { account: '' })).status).toBe(400)
  expect((await post(e, '/api/accounts/relabel', { account: 'Gone', bank: 'X' })).status).toBe(404)
  expect((await post(e, '/api/accounts/flip-signs', { account: 'Gone' })).status).toBe(404)
})

test('a transfer is told by either the stored category or the bank category, as the app does; neither is flipped', async () => {
  const e = await fresh()
  const add = (id: string, cat: string, enhanced: string) => e.DB.prepare("INSERT INTO transactions(id,date,description,amount_cents,category,enhanced_category,bank,account,is_return,is_expense) VALUES (?, '2026-02-01', ?, -700, ?, ?, 'Capital One', ?, 0, 0)").bind(id, id, cat, enhanced, VX).run()
  await add('mapped', 'Payments and Credits', 'Rewards') // bank says payment; a rule or mapping gave it another category
  await add('stored', 'Misc', 'Payment/Credit')          // bank says nothing special; the stored category is a transfer
  await post(e, '/api/accounts/flip-signs', { account: VX })
  expect([by(await all(e)).mapped!.amount_cents, by(await all(e)).stored!.amount_cents]).toEqual([-700, -700])
})


// ---- per-account routing: driven by real syncs against a stubbed bridge ----
afterEach(() => vi.unstubAllGlobals())
const at = (d: string) => Date.parse(`${d}T12:00:00Z`) / 1000
const A = { id: 'A', name: 'Sapphire', org: { name: 'Chase' }, balance: '100', transactions: [{ id: 'a1', posted: at('2026-03-05'), description: 'WHOLE FOODS', amount: '-42.17' }] }
const B = { id: 'B', name: 'Savings', org: { name: 'Chase' }, balance: '900', transactions: [{ id: 'b1', posted: at('2026-03-06'), description: 'INTEREST', amount: '3.00' }] }
const serve = (accounts: object[], status = 200) => vi.stubGlobal('fetch', vi.fn(async () => (status === 200 ? Response.json({ accounts }) : new Response('x', { status }))))
const linked = async () => {
  serve([A, B])
  const e = { ...(await fresh()), SIMPLEFIN_ACCESS_URL: 'https://u:p@bridge.example/simplefin' }
  await runSync(e, new Date('2026-03-10T12:00:00Z'))
  return e
}
const put = (e: object, changes: unknown) => app.request('/api/simplefin/routing', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ changes }) }, e)
const count = async (e: { DB: D1Database }, sql: string) => (await e.DB.prepare(sql).first<{ n: number }>())!.n
const nw = (e: { DB: D1Database }) => count(e, "SELECT COUNT(*) AS n FROM accounts WHERE simplefin_account_id = 'A'")
const txA = (e: { DB: D1Database }) => count(e, "SELECT COUNT(*) AS n FROM transactions WHERE account = 'Sapphire'")

test('the account list shows each synced account with where it appears; missing flags mean on', async () => {
  const e = await linked()
  expect(await (await app.request('/api/simplefin/accounts', {}, e)).json()).toEqual([
    { id: 'A', name: 'Sapphire', org: 'Chase', custom_bank: '', net_worth: true, transactions: true, stale: false },
    { id: 'B', name: 'Savings', org: 'Chase', custom_bank: '', net_worth: true, transactions: true, stale: false },
  ])
})

test('turning Net Worth or Transactions off removes that data now, and the next sync keeps it away; turning on brings it back', async () => {
  const e = await linked()
  expect(await nw(e)).toBe(1); expect(await txA(e)).toBe(1)
  const res = await put(e, [{ id: 'A', net_worth: false }, { id: 'B', transactions: false }])
  expect(((await res.json()) as { sync: { ok: boolean } }).sync.ok).toBe(true) // the sync that follows the save ran
  expect(await nw(e)).toBe(0)
  expect(await count(e, "SELECT COUNT(*) AS n FROM balances WHERE account_id = 'acct_sf_A'")).toBe(0)
  expect(await txA(e)).toBe(1) // A's transactions are a separate switch
  expect(await count(e, "SELECT COUNT(*) AS n FROM transactions WHERE account = 'Savings'")).toBe(0) // gone, and the sync did not refetch it
  expect(await count(e, "SELECT COUNT(*) AS n FROM accounts WHERE simplefin_account_id = 'B'")).toBe(1) // B's Net Worth is still on

  await put(e, [{ id: 'A', net_worth: true }, { id: 'B', transactions: true }])
  expect(await nw(e)).toBe(1)
  expect(await count(e, "SELECT COUNT(*) AS n FROM transactions WHERE account = 'Savings'")).toBe(1) // refetched by the sync after saving
})

test('a new bank label relabels the account, its Net Worth entry and later syncs; an empty label goes back', async () => {
  const e = await linked()
  await put(e, [{ id: 'A', custom_bank: ' Chase Sapphire ' }])
  expect((await e.DB.prepare("SELECT DISTINCT bank FROM transactions WHERE account = 'Sapphire'").all()).results).toEqual([{ bank: 'Chase Sapphire' }])
  expect((await e.DB.prepare("SELECT bank_name FROM accounts WHERE simplefin_account_id = 'A'").first<{ bank_name: string }>())!.bank_name).toBe('Chase Sapphire')
  expect(((await (await app.request('/api/simplefin/accounts', {}, e)).json()) as { custom_bank: string }[])[0]!.custom_bank).toBe('Chase Sapphire')
  expect((await e.DB.prepare("SELECT DISTINCT bank FROM transactions WHERE account = 'Savings'").all()).results).toEqual([{ bank: 'Chase' }]) // its sibling is not touched
  await put(e, [{ id: 'A', custom_bank: '' }])
  expect((await e.DB.prepare("SELECT DISTINCT bank FROM transactions WHERE account = 'Sapphire'").all()).results).toEqual([{ bank: 'Chase' }])
})

test('the save stands even when the sync after it fails, and the failure is reported', async () => {
  const e = await linked()
  serve([A, B], 503)
  const res = await put(e, [{ id: 'A', transactions: false }])
  expect(res.status).toBe(200)
  expect(((await res.json()) as { sync: { ok: boolean; error: string } }).sync).toMatchObject({ ok: false, error: expect.stringContaining('503') })
  expect(await txA(e)).toBe(0)
})

test('a request with any unknown account or wrong value changes nothing', async () => {
  const e = await linked()
  for (const changes of [[{ id: 'A', transactions: false }, { id: 'NOPE', net_worth: false }], [{ id: 'A', net_worth: 'no' }], [{ id: 'A', custom_bank: 5 }], 'x', [null]])
    expect((await put(e, changes)).status).toBe(400)
  expect(await nw(e)).toBe(1); expect(await txA(e)).toBe(1)
})

test('an off switch removes its data even when the sync after it cannot run, and a change to one switch leaves the other as it was', async () => {
  const e = await linked()
  serve([A, B], 503)
  await put(e, [{ id: 'A', net_worth: false }])
  expect(await nw(e)).toBe(0) // not left to the sync, which failed
  expect(await count(e, "SELECT COUNT(*) AS n FROM balances WHERE account_id = 'acct_sf_A'")).toBe(0)
  await put(e, [{ id: 'A', transactions: false }]) // says nothing about Net Worth: it stays off
  const list = (await (await app.request('/api/simplefin/accounts', {}, e)).json()) as { id: string; net_worth: boolean; transactions: boolean }[]
  expect(list.find((a) => a.id === 'A')).toMatchObject({ net_worth: false, transactions: false })
  expect(list.find((a) => a.id === 'B')).toMatchObject({ net_worth: true, transactions: true })
})

test('an over-long label is refused, and an old entry with no flags counts as on', async () => {
  const e = await linked()
  expect((await put(e, [{ id: 'A', custom_bank: 'x'.repeat(201) }])).status).toBe(400)
  await e.DB.prepare("UPDATE settings SET value = ? WHERE key = 'simplefin_accounts'").bind(JSON.stringify({ OLD: { name: 'Old', org: 'Chase', last_seen: '2026-03-10T00:00:00Z' } })).run()
  expect(await (await app.request('/api/simplefin/accounts', {}, e)).json()).toEqual([{ id: 'OLD', name: 'Old', org: 'Chase', custom_bank: '', net_worth: true, transactions: true, stale: false }])
})
