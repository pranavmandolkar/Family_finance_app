import { expect, test, vi } from 'vitest'
import { app } from './index'
import { fetchPayload, reconnected, runSync } from './simplefin'
import { sqliteD1 } from './sqlite-d1'

const URL_ = 'https://user:p%40ss@bridge.example/simplefin'
const NOW = new Date('2026-03-10T12:00:00Z')
const posted = (d: string) => Date.parse(`${d}T12:00:00Z`) / 1000
const acct = (over: object = {}) => ({ id: 'ACT-1', name: 'Sapphire', org: { name: 'Chase' }, balance: '-250.10', transactions: [
  { id: 'T1', posted: posted('2026-03-05'), description: 'WHOLE FOODS', amount: '-42.17' },
  { id: 'T2', posted: posted('2026-03-06'), description: 'PAYMENT THANK YOU', amount: '500.00' },
  { id: 'T3', posted: posted('2026-03-07'), description: '=EVIL()', amount: '-3.00' },
], ...over })
const bridge = (payload: object, seen: { url?: string; auth?: string }[] = []) =>
  (async (url: string, init: RequestInit) => { seen.push({ url, auth: (init.headers as Record<string, string>).Authorization }); return Response.json(payload) }) as unknown as typeof fetch
const env = () => ({ DB: sqliteD1(), SIMPLEFIN_ACCESS_URL: URL_ })
const txs = (e: { DB: D1Database }) => e.DB.prepare('SELECT date, description, amount_cents, bank, account, is_expense, simplefin_id FROM transactions ORDER BY date').all().then((r) => r.results)

test('a sync stores the account, this month\'s balance and the transactions, purchases positive', async () => {
  const e = env(), seen: { url?: string; auth?: string }[] = []
  const s = await runSync(e, NOW, bridge({ accounts: [acct()] }, seen))
  expect(s).toMatchObject({ ok: true, accounts: 1, added: 3, replaced: 0 })
  // credentials go in a header, never the URL, and the window is 40 days back
  expect(seen[0]!.url).toBe(`https://bridge.example/simplefin/accounts?start-date=${Math.floor(NOW.getTime() / 1000) - 40 * 86400}`)
  expect(seen[0]!.auth).toBe(`Basic ${btoa('user:p@ss')}`)
  expect(await txs(e)).toEqual([
    { date: '2026-03-05', description: 'WHOLE FOODS', amount_cents: 4217, bank: 'Chase', account: 'Sapphire', is_expense: 1, simplefin_id: 'T1' },
    { date: '2026-03-06', description: 'PAYMENT THANK YOU', amount_cents: -50000, bank: 'Chase', account: 'Sapphire', is_expense: 0, simplefin_id: 'T2' },
    { date: '2026-03-07', description: "'=EVIL()", amount_cents: 300, bank: 'Chase', account: 'Sapphire', is_expense: 1, simplefin_id: 'T3' },
  ])
  expect((await e.DB.prepare('SELECT id, bank_name, account_type, source, simplefin_account_id FROM accounts').all()).results)
    .toEqual([{ id: 'acct_sf_ACT-1', bank_name: 'Chase', account_type: 'Other', source: 'simplefin', simplefin_account_id: 'ACT-1' }])
  expect((await e.DB.prepare('SELECT id, account_id, month, balance_cents FROM balances').all()).results)
    .toEqual([{ id: 'bal_sf_ACT-1_2026-03-01', account_id: 'acct_sf_ACT-1', month: '2026-03-01', balance_cents: -25010 }])
})

test('syncing again changes nothing; a pending charge that posts is updated in place; a new month adds a balance', async () => {
  const e = env()
  await runSync(e, NOW, bridge({ accounts: [acct()] }))
  expect(await runSync(e, NOW, bridge({ accounts: [acct()] }))).toMatchObject({ ok: true, added: 3, replaced: 3 }) // replaced by id, same rows
  expect(await txs(e)).toHaveLength(3)
  const posted2 = acct({ balance: '-100', transactions: [{ id: 'T1', posted: posted('2026-03-08'), description: 'WHOLE FOODS', amount: '-44.00' }] })
  await runSync(e, new Date('2026-04-02T00:00:00Z'), bridge({ accounts: [posted2] }))
  expect((await txs(e)).find((t: any) => t.simplefin_id === 'T1')).toMatchObject({ date: '2026-03-08', amount_cents: 4400 })
  expect(await txs(e)).toHaveLength(3)
  expect((await e.DB.prepare('SELECT month, balance_cents FROM balances ORDER BY month').all()).results)
    .toEqual([{ month: '2026-03-01', balance_cents: -25010 }, { month: '2026-04-01', balance_cents: -10000 }])
})

test('the first-seen org sticks when the bridge renames it; routing off removes what was synced', async () => {
  const e = env()
  await runSync(e, NOW, bridge({ accounts: [acct()] }))
  await runSync(e, NOW, bridge({ accounts: [acct({ org: { name: 'Chase (Pat)' } })] }))
  expect((await txs(e)).every((t: any) => t.bank === 'Chase')).toBe(true)

  const set = JSON.parse((await e.DB.prepare("SELECT value FROM settings WHERE key = 'simplefin_accounts'").first<{ value: string }>())!.value)
  set['ACT-1'].transactions = false; set['ACT-1'].net_worth = false
  await e.DB.prepare("UPDATE settings SET value = ? WHERE key = 'simplefin_accounts'").bind(JSON.stringify(set)).run()
  await runSync(e, NOW, bridge({ accounts: [acct()] }))
  expect(await txs(e)).toEqual([])
  expect((await e.DB.prepare('SELECT * FROM accounts').all()).results).toEqual([])
  expect((await e.DB.prepare('SELECT * FROM balances').all()).results).toEqual([])
})

test('an account that returns under a new id after a re-claim keeps its row and settings', async () => {
  const e = env()
  await runSync(e, NOW, bridge({ accounts: [acct()] }))
  await e.DB.prepare("UPDATE accounts SET account_type = 'Savings'").run() // something the user edited
  await runSync(e, NOW, bridge({ accounts: [acct({ id: 'ACT-NEW' })] }))
  expect((await e.DB.prepare('SELECT id, account_type, simplefin_account_id FROM accounts').all()).results)
    .toEqual([{ id: 'acct_sf_ACT-1', account_type: 'Savings', simplefin_account_id: 'ACT-NEW' }])
  expect((await e.DB.prepare('SELECT account_id FROM balances').all()).results).toEqual([{ account_id: 'acct_sf_ACT-1' }])

  const a = (id: string, name: string, org: string) => ({ id, name, org: { name: org } })
  const old = { O1: { name: 'Card', org: 'A' }, O2: { name: 'card', org: 'B' } } as never
  expect(reconnected([a('N1', 'Card', 'B')], old)).toEqual({ N1: 'O2' }) // tie broken by org
  expect(reconnected([a('N1', 'Card', 'C')], old)).toEqual({}) // still ambiguous: left alone
  expect(reconnected([a('O1', 'Card', 'A')], old)).toEqual({}) // known id: nothing to do
})

test('a failure is recorded without the credentials, leaves data alone, and shows in the status endpoint', async () => {
  const e = env()
  await runSync(e, NOW, bridge({ accounts: [acct()] }))
  const down = (async () => new Response('no', { status: 403 })) as unknown as typeof fetch
  const s = await runSync(e, NOW, down)
  expect(s).toEqual({ at: NOW.toISOString(), ok: false, error: 'SimpleFIN returned an error (HTTP 403) from https://bridge.example.' })
  expect(await txs(e)).toHaveLength(3)

  const boom = (async () => { throw new Error('connect to https://user:p%40ss@bridge.example failed') }) as unknown as typeof fetch
  expect(JSON.stringify(await runSync(e, NOW, boom))).not.toContain('p%40ss')

  const res = await app.request('/api/simplefin/status', {}, { ...e, DEV_BYPASS_AUTH: '1' })
  const body = (await res.json()) as { linked: boolean; status: { ok: boolean } }
  expect(body.linked).toBe(true)
  expect(body.status.ok).toBe(false)
  expect(JSON.stringify(body)).not.toContain('p%40ss')
})

test('not linked: nothing is fetched', async () => {
  let called = false
  const s = await runSync({ DB: sqliteD1() }, NOW, (async () => { called = true; return Response.json({}) }) as unknown as typeof fetch)
  expect(s).toMatchObject({ ok: false, error: 'SimpleFIN is not linked.' })
  expect(called).toBe(false)
})

test('the bridge\'s per-connection errors are passed on', async () => {
  const s = await runSync(env(), NOW, bridge({ errors: ['Connection to Chase needs attention'], accounts: [acct({ errors: ['New account not granted'] })] }))
  expect(s.warnings).toEqual(['Connection to Chase needs attention', 'New account not granted'])
})

const json = (e: object, path: string, body?: unknown) => app.request(path, body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }, { ...e, DEV_BYPASS_AUTH: '1' })

test('an account the last sync no longer reports can be removed: its Net Worth entry and balances go, its transactions stay', async () => {
  const e = env()
  const old = acct({ id: 'OLD', name: 'Old card', transactions: [{ id: 'O1', posted: posted('2026-03-01'), description: 'OLD CHARGE', amount: '-5' }] })
  await runSync(e, new Date('2026-03-10T12:00:00Z'), bridge({ accounts: [acct(), old] }))
  expect(((await (await json(e, '/api/simplefin/status')).json()) as { stale: unknown[] }).stale).toEqual([]) // both seen on the latest sync
  await runSync(e, new Date('2026-03-11T12:00:00Z'), bridge({ accounts: [acct()] })) // the connection no longer reports it

  expect(((await (await json(e, '/api/simplefin/status')).json()) as { stale: unknown[] }).stale).toEqual([{ id: 'OLD', name: 'Old card', org: 'Chase' }])
  expect((await json(e, '/api/simplefin/accounts/remove', { id: 'ACT-1' })).status).toBe(409) // live: would come straight back
  expect(await (await json(e, '/api/simplefin/accounts/remove', { id: 'OLD' })).json()).toEqual({ removed: true })

  expect((await e.DB.prepare('SELECT simplefin_account_id AS id FROM accounts').all()).results).toEqual([{ id: 'ACT-1' }])
  expect((await e.DB.prepare('SELECT account_id FROM balances').all()).results).toEqual([{ account_id: 'acct_sf_ACT-1' }])
  expect(Object.keys(JSON.parse((await e.DB.prepare("SELECT value FROM settings WHERE key = 'simplefin_accounts'").first<{ value: string }>())!.value))).toEqual(['ACT-1'])
  expect((await e.DB.prepare("SELECT COUNT(*) AS n FROM transactions WHERE account = 'Old card'").first<{ n: number }>())!.n).toBe(1) // its transaction stays
  expect((await json(e, '/api/simplefin/accounts/remove', { id: 'OLD' })).status).toBe(409) // already gone
  expect((await json(e, '/api/simplefin/accounts/remove', {})).status).toBe(400)
})

test('nothing is stale before a sync has stamped an account, or when only one account exists', async () => {
  const e = env()
  expect(((await (await json(e, '/api/simplefin/status')).json()) as { stale: unknown[] }).stale).toEqual([])
  await runSync(e, NOW, bridge({ accounts: [acct()] }))
  expect(((await (await json(e, '/api/simplefin/status')).json()) as { stale: unknown[] }).stale).toEqual([])
})

test('asking for one account names it, and gives up with a clear error', async () => {
  const seen: string[] = []
  const answer = (async (u: string) => { seen.push(u); return Response.json({}) }) as unknown as typeof fetch
  await fetchPayload('https://u:p@bridge.example/simplefin', NOW, answer, 89, 'A&B')
  expect(new URL(seen[0]!).searchParams.getAll('account')).toEqual(['A&B'])
  const spy = vi.spyOn(AbortSignal, 'timeout').mockReturnValue(AbortSignal.abort())
  const slow = (async (_: string, o: RequestInit) => { o.signal!.throwIfAborted() }) as unknown as typeof fetch
  await expect(fetchPayload('https://u:p@bridge.example/simplefin', NOW, slow, 89, 'A')).rejects.toThrow(/took too long/)
  spy.mockRestore()
})
