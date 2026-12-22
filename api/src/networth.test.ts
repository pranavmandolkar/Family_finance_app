import { expect, test } from 'vitest'
import { app } from './index'
import { sqliteD1 } from './sqlite-d1'

const fresh = () => ({ DB: sqliteD1(), ACCESS_TEAM_DOMAIN: '', ACCESS_AUD: '', DEV_BYPASS_AUTH: '1' })
const call = (env: object, method: string, path: string, body?: unknown) =>
  app.request(path, { method, headers: body === undefined ? {} : { 'Content-Type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body) }, env)
const manage = async (e: object) => (await (await call(e, 'GET', '/api/net-worth/manage')).json()) as {
  fields: Record<string, string[]>; accounts: { id: string; bank_name: string; account_type: string; account_name: string; owner: string; source: string; simplefin_account_id: string | null; last_month: string | null; last_balance: number | null }[]
  balances: { account_id: string; month: string; balance: number }[]
}
const add = async (e: object, over: object = {}) => ((await (await call(e, 'POST', '/api/net-worth/accounts', { bank_name: 'Fidelity', account_type: '401k', account_name: 'Pat 401k', owner: 'Pat', ...over })).json()) as { id: string }).id
const bal = (e: object, account_id: string, month: string, balance: number) => call(e, 'PUT', '/api/net-worth/balances', { account_id, month, balance })

test('the lists start with the app\'s defaults; add, rename and delete behave as in the app', async () => {
  const e = fresh()
  expect((await manage(e)).fields).toEqual({ bank_names: [], account_types: ['Savings', '401k', '529', 'Brokerage', 'Real Estate', 'Other'], owners: ['Me', 'Partner'] })
  expect(await (await call(e, 'POST', '/api/net-worth/fields', { field: 'owners', value: ' Pat ' })).json()).toEqual(['Me', 'Partner', 'Pat'])
  expect((await call(e, 'POST', '/api/net-worth/fields', { field: 'owners', value: 'Pat' })).status).toBe(409)

  const id = await add(e) // owner "Pat"
  expect(await (await call(e, 'PUT', '/api/net-worth/fields', { field: 'owners', from: 'Pat', to: 'Patricia' })).json()).toEqual(['Me', 'Partner', 'Patricia'])
  expect((await manage(e)).accounts.find((a) => a.id === id)!.owner).toBe('Patricia') // the rename cascades to accounts
  expect((await call(e, 'PUT', '/api/net-worth/fields', { field: 'owners', from: 'Patricia', to: 'Me' })).status).toBe(409)
  expect((await call(e, 'PUT', '/api/net-worth/fields', { field: 'owners', from: 'Nobody', to: 'X' })).status).toBe(404)

  expect(await (await call(e, 'DELETE', '/api/net-worth/fields?field=owners&value=Patricia')).json()).toEqual(['Me', 'Partner'])
  expect((await manage(e)).accounts.find((a) => a.id === id)!.owner).toBe('Patricia') // deleting a choice leaves accounts that have it alone
  for (const bad of [{ field: 'nope', value: 'x' }, { field: 'owners', value: '  ' }, { field: 'owners' }, {}]) expect((await call(e, 'POST', '/api/net-worth/fields', bad)).status).toBe(400)
  expect((await call(e, 'DELETE', '/api/net-worth/fields?field=owners&value=Gone')).status).toBe(404)
})

test('accounts: add, edit and delete (with its balances); bank, name and owner are required, the type is not', async () => {
  const e = fresh()
  const id = await add(e, { account_type: undefined })
  expect((await manage(e)).accounts).toEqual([{ id, bank_name: 'Fidelity', account_type: '', account_name: 'Pat 401k', owner: 'Pat', source: 'manual', simplefin_account_id: null, last_month: null, last_balance: null }])
  for (const missing of ['bank_name', 'account_name', 'owner']) expect((await call(e, 'POST', '/api/net-worth/accounts', { bank_name: 'B', account_name: 'N', owner: 'O', [missing]: ' ' })).status).toBe(400)

  expect((await call(e, 'PUT', `/api/net-worth/accounts/${id}`, { bank_name: 'Vanguard', account_type: 'IRA', account_name: 'Roth', owner: 'Me' })).status).toBe(200)
  expect((await manage(e)).accounts[0]).toMatchObject({ bank_name: 'Vanguard', account_type: 'IRA', account_name: 'Roth', owner: 'Me' })
  expect((await call(e, 'PUT', '/api/net-worth/accounts/nope', { bank_name: 'B', account_name: 'N', owner: 'O' })).status).toBe(404)
  expect((await call(e, 'PUT', `/api/net-worth/accounts/${id}`, { bank_name: '' })).status).toBe(400)

  await bal(e, id, '2026-01', 100)
  expect((await call(e, 'DELETE', `/api/net-worth/accounts/${id}`)).status).toBe(200)
  const m = await manage(e)
  expect(m.accounts).toEqual([]); expect(m.balances).toEqual([]) // the balances went with it
  expect((await call(e, 'DELETE', `/api/net-worth/accounts/${id}`)).status).toBe(404)
})

test('a balance saves per account and month, replacing the one there; negatives and cents are kept; the account list shows the latest', async () => {
  const e = fresh()
  const a = await add(e)
  expect((await bal(e, a, '2026-01', 100.1)).status).toBe(200)
  await bal(e, a, '2026-03-01', -2500.56) // a loan; and the long form of the month
  await bal(e, a, '2026-01', 250) // replaces January
  const m = await manage(e)
  expect(m.balances.map((b) => [b.month, b.balance])).toEqual([['2026-01-01', 250], ['2026-03-01', -2500.56]])
  expect(m.accounts[0]).toMatchObject({ last_month: '2026-03-01', last_balance: -2500.56 })
  for (const bad of [{ account_id: a, month: '2026-13', balance: 1 }, { account_id: a, month: 'Jan', balance: 1 }, { account_id: a, month: '2026-01', balance: '5' }, { account_id: a, month: '2026-01', balance: null }, { account_id: a, month: '2026-01', balance: 1e12 }, { month: '2026-01', balance: 1 }])
    expect((await call(e, 'PUT', '/api/net-worth/balances', bad)).status).toBe(400)
  expect((await bal(e, 'nope', '2026-01', 1)).status).toBe(404)
  expect((await manage(e)).balances).toHaveLength(2)
})

// ---- merging, from the golden's simplefin_merge_* scenarios ----
const seedMerge = async (e: { DB: D1Database }, keepSource: 'manual' | 'simplefin') => {
  const run = (sql: string, ...a: unknown[]) => e.DB.prepare(sql).bind(...a).run()
  const sf = keepSource === 'simplefin'
  // m1: the manual "Chase / Joint Checking" with Jan 100 and Feb 200; s1: the synced "Chase Bank / Total Checking" with Feb 250 and Mar 300
  await run("INSERT INTO accounts(id,bank_name,account_type,owner,account_name,source,simplefin_account_id) VALUES ('m1','Chase','Checking','','Joint Checking','manual',NULL)")
  await run("INSERT INTO accounts(id,bank_name,account_type,owner,account_name,source,simplefin_account_id) VALUES ('s1','Chase Bank','Other','','Total Checking','simplefin','sf_chk')")
  for (const [id, a, m, c, src] of [['b1', 'm1', '2026-01-01', 10000, 'manual'], ['b2', 'm1', '2026-02-01', 20000, 'manual'], ['b3', 's1', '2026-02-01', 25000, 'simplefin'], ['b4', 's1', '2026-03-01', 30000, 'simplefin']])
    await run('INSERT INTO balances(id,account_id,month,balance_cents,source) VALUES (?,?,?,?,?)', id, a, m, c, src)
  return sf ? { keep: 's1', remove: 'm1' } : { keep: 'm1', remove: 's1' }
}

test('merge: a manual account kept, its synced twin removed: the synced values win, the id moves over, the banks are reconciled', async () => {
  const e = fresh(), ids = await seedMerge(e, 'manual')
  await e.DB.prepare("INSERT INTO transactions(id,date,description,amount_cents,bank,account) VALUES ('t1','2026-02-10','COFFEE',450,'Chase Bank','Total Checking'), ('t2','2026-02-10','COFFEE',450,'Chase',NULL)").run()
  expect(await (await call(e, 'POST', '/api/net-worth/accounts/merge', ids)).json()).toEqual({ duplicates: 0 }) // different accounts: not the same charge
  const m = await manage(e)
  expect(m.accounts).toEqual([expect.objectContaining({ id: 'm1', source: 'simplefin', simplefin_account_id: 'sf_chk', bank_name: 'Chase' })])
  expect(m.balances.map((b) => [b.account_id, b.month, b.balance])).toEqual([['m1', '2026-01-01', 100], ['m1', '2026-02-01', 250], ['m1', '2026-03-01', 300]])
  expect((await e.DB.prepare('SELECT DISTINCT bank FROM transactions').all()).results).toEqual([{ bank: 'Chase' }])
  expect(JSON.parse((await e.DB.prepare("SELECT value FROM settings WHERE key = 'bank_aliases'").first<{ value: string }>())!.value)).toEqual({ 'Chase Bank': 'Chase' })
})

test('merge: a synced account kept, a manual one removed: the kept (synced) value stays for a shared month', async () => {
  const e = fresh(), ids = await seedMerge(e, 'simplefin')
  expect((await call(e, 'POST', '/api/net-worth/accounts/merge', ids)).status).toBe(200)
  const m = await manage(e)
  expect(m.accounts).toEqual([expect.objectContaining({ id: 's1', source: 'simplefin', simplefin_account_id: 'sf_chk', bank_name: 'Chase Bank' })])
  expect(m.balances.map((b) => [b.month, b.balance])).toEqual([['2026-01-01', 100], ['2026-02-01', 250], ['2026-03-01', 300]])
})

test('merge: when two manual accounts overlap, the kept account\'s value wins; same banks mean no transaction change', async () => {
  const e = fresh()
  const a = await add(e, { account_name: 'A' }), b = await add(e, { account_name: 'B' })
  await bal(e, a, '2026-01', 1); await bal(e, b, '2026-01', 2); await bal(e, b, '2026-02', 3)
  expect((await call(e, 'POST', '/api/net-worth/accounts/merge', { keep: a, remove: b })).status).toBe(200)
  expect((await manage(e)).balances.map((x) => [x.month, x.balance])).toEqual([['2026-01-01', 1], ['2026-02-01', 3]])
  expect((await e.DB.prepare("SELECT value FROM settings WHERE key = 'bank_aliases'").first())).toBeNull()
})

test('merge: renamed transactions that duplicate the kept bank\'s are dropped, and everything lands together or not at all', async () => {
  const e = fresh(), ids = await seedMerge(e, 'manual')
  await e.DB.prepare("INSERT INTO transactions(id,date,description,amount_cents,bank,account) VALUES ('t1','2026-02-10','COFFEE',450,'Chase Bank','Total Checking'), ('t2','2026-02-10','COFFEE',450,'Chase','Total Checking')").run()
  expect(await (await call(e, 'POST', '/api/net-worth/accounts/merge', ids)).json()).toEqual({ duplicates: 1 })
  expect((await e.DB.prepare('SELECT id FROM transactions').all()).results).toEqual([{ id: 't2' }])
})

test('merge refuses the same account twice (the app deleted it), and missing or invalid accounts', async () => {
  const e = fresh(), ids = await seedMerge(e, 'manual')
  expect((await call(e, 'POST', '/api/net-worth/accounts/merge', { keep: 'm1', remove: 'm1' })).status).toBe(400)
  expect((await call(e, 'POST', '/api/net-worth/accounts/merge', { keep: 'm1', remove: 'gone' })).status).toBe(404)
  expect((await call(e, 'POST', '/api/net-worth/accounts/merge', {})).status).toBe(400)
  expect((await manage(e)).accounts).toHaveLength(2) // nothing changed
  expect(ids.keep).toBe('m1')
})
