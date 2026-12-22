import { expect, test } from 'vitest'
import { app } from './index'
import { sqliteD1 } from './sqlite-d1'

// Two households, two databases. The point of these tests: what A stored can never be read or changed by B, whatever route B calls.

const A = 'a@example.com', B = 'b@example.com', NOBODY = 'nobody@example.com'
const SECRET = 'ZZ-A-ONLY-MERCHANT'
async function world() {
  const primary = sqliteD1(), bDb = sqliteD1()
  await primary.exec("INSERT INTO profiles VALUES ('home', 'Home', 'DB'), ('guest', 'Guest', 'DB_GUEST')")
  await primary.exec("INSERT INTO members VALUES ('a@example.com', 'home'), ('A2@example.com', 'home'), ('b@example.com', 'guest')")
  await primary.exec(`INSERT INTO transactions(id, date, description, amount_cents, enhanced_category, is_expense, bank, account) VALUES ('tx-a', '2026-01-02', '${SECRET}', 1234, 'Food', 1, 'ABank', 'Acct-A')`)
  await primary.exec("INSERT INTO accounts(id, bank_name, account_type, owner, account_name, source) VALUES ('acct-a', 'ABank', 'Savings', 'Me', 'Acct-A', 'manual')")
  await primary.exec("INSERT INTO balances(id, account_id, month, balance_cents, source) VALUES ('bal-a', 'acct-a', '2026-01-01', 999900, 'manual')")
  await primary.exec("INSERT INTO recurring_items(kind, id, description, amount_cents, frequency, category, start_month) VALUES ('payment', 'p-a', 'A-ONLY-RENT', 100000, 'Monthly', 'Rent', '2026-01-01')")
  await primary.exec("INSERT INTO manual_mappings VALUES ('A-ONLY-MAPPING', 'Food', 'Dining')")
  await primary.exec("INSERT INTO vendor_rules(pattern, category, subcategory) VALUES ('SHAREDRULE', 'Shopping', 'General')")
  const env = { DB: primary, DB_GUEST: bDb, DEV_BYPASS_AUTH: '1', SIMPLEFIN_ACCESS_URL: 'https://u:p@bridge.example/simplefin' }
  const as = (email: string) => (path: string, init: RequestInit = {}) =>
    app.request(path, { ...init, headers: { ...(init.method && init.method !== 'GET' && init.method !== 'DELETE' ? { 'Content-Type': 'application/json' } : {}), ...init.headers as object, 'X-Dev-Email': email } }, env)
  return { primary, bDb, env, as }
}
const snapshot = async (db: D1Database) => JSON.stringify(await Promise.all(['transactions', 'accounts', 'balances', 'recurring_items', 'manual_mappings', 'settings', 'vendor_rules']
  .map((t) => db.prepare(`SELECT * FROM ${t} ORDER BY 1, 2`).all().then((r) => r.results))))

test('each login sees only its own profile; two emails of one household share it', async () => {
  const { as } = await world()
  const a = await (await as(A)('/api/transaction-details')).json() as { Description: string }[]
  expect(a.map((t) => t.Description)).toEqual([SECRET])
  expect(await (await as('a2@example.com')('/api/transaction-details')).json()).toEqual(a) // case-insensitive, same household
  expect(await (await as(B)('/api/transaction-details')).json()).toEqual([])
  expect(await (await as(B)('/api/me')).json()).toEqual({ email: B, profile: 'Guest' })
})

test('no profile for the login: 403 and no data, on every route', async () => {
  const { as, env } = await world()
  for (const who of [NOBODY]) for (const path of ['/api/transactions', '/api/net-worth', '/api/overview', '/api/me', '/api/inputs'])
    expect((await as(who)(path)).status, path).toBe(403)
  // a token with no email (a service token) is the same as an unknown one; only the dev bypass lets "no email" through to the primary database
  expect((await app.request('/api/transactions', { headers: { 'X-Dev-Email': '' } }, { ...env, DEV_BYPASS_AUTH: '1' })).status).toBe(200)
  expect((await app.request('/api/transactions', { headers: { 'X-Dev-Email': NOBODY } }, { ...env, DEV_BYPASS_AUTH: undefined, ACCESS_TEAM_DOMAIN: 't.example', ACCESS_AUD: 'x' })).status).toBe(401) // the header means nothing outside dev
})

test('B cannot read A through any GET route', async () => {
  const { as } = await world()
  const gets = app.routes.filter((r) => r.method === 'GET' && r.path.startsWith('/api/') && !r.path.includes(':') && !r.path.endsWith('/*') && r.path !== '/api/health')
  expect(gets.length).toBeGreaterThan(10) // the sweep really did find the routes
  for (const r of [...new Set(gets.map((g) => g.path))]) {
    const res = await as(B)(r === '/api/rules/test' ? `${r}?description=${SECRET}` : r)
    const text = await res.text()
    for (const marker of [SECRET, 'A-ONLY-RENT', 'A-ONLY-MAPPING', 'Acct-A', 'ABank', 'acct-a', '9999']) expect(text, `${r} leaked ${marker}`).not.toContain(marker)
  }
})

test('B cannot change A through any write route, even naming A\'s own ids', async () => {
  const { as, primary } = await world()
  const before = await snapshot(primary)
  const post = (path: string, body: unknown, method = 'POST') => as(B)(path, { method, body: JSON.stringify(body) })
  await post('/api/transactions/delete', { ids: ['tx-a'] })
  await post('/api/inputs/payments/p-a', { amount: 1, frequency: 'Monthly', start_month: '2026-01-01', description: 'x', category: 'Rent' }, 'PUT')
  await as(B)('/api/inputs/payments/p-a', { method: 'DELETE' })
  await post('/api/net-worth/accounts/acct-a', { bank_name: 'x', account_name: 'x', owner: 'x' }, 'PUT')
  await as(B)('/api/net-worth/accounts/acct-a', { method: 'DELETE' })
  await post('/api/net-worth/balances', { account_id: 'acct-a', month: '2026-01', balance: 1 }, 'PUT')
  await post('/api/net-worth/accounts/merge', { keep: 'acct-a', remove: 'acct-a2' })
  await post('/api/banks/rename', { bank: 'ABank', account: 'Acct-A', into: 'Stolen' })
  await post('/api/accounts/relabel', { account: 'Acct-A', bank: 'Stolen' })
  await post('/api/accounts/flip-signs', { account: 'Acct-A' })
  await as(B)('/api/mappings?description=A-ONLY-MAPPING', { method: 'DELETE' })
  expect(await snapshot(primary)).toBe(before)
})

test('B\'s writes land in B\'s database only', async () => {
  const { as, primary, bDb } = await world()
  const before = await snapshot(primary)
  const res = await as(B)('/api/inputs/payments', { method: 'POST', body: JSON.stringify({ amount: 5, frequency: 'Monthly', start_month: '2026-01-01', description: 'B-RENT', category: 'Rent' }) })
  expect(res.status).toBe(201)
  expect(await snapshot(primary)).toBe(before)
  expect((await bDb.prepare('SELECT description FROM recurring_items').all()).results).toEqual([{ description: 'B-RENT' }])
})

test('vendor rules are shared: B sees A\'s rules, and B\'s edit goes to the shared set', async () => {
  const { as, primary } = await world()
  expect((await (await as(B)('/api/rules')).json() as { rules: { pattern: string }[] }).rules.map((r) => r.pattern)).toEqual(['SHAREDRULE'])
  expect((await as(B)('/api/rules', { method: 'POST', body: JSON.stringify({ pattern: 'NEWRULE', category: 'Food' }) })).status).toBe(201)
  expect((await primary.prepare('SELECT pattern FROM vendor_rules ORDER BY id').all()).results).toEqual([{ pattern: 'SHAREDRULE' }, { pattern: 'NEWRULE' }])
  // and B's own manual mappings stay B's
  expect((await (await as(B)('/api/rules')).json() as { mappings: unknown[] }).mappings).toEqual([])
})

test('the SimpleFIN secret belongs to the primary profile: B is not linked and cannot sync with it', async () => {
  const { as } = await world()
  expect((await (await as(B)('/api/simplefin/status')).json() as { linked: boolean }).linked).toBe(false)
  expect((await (await as(A)('/api/simplefin/status')).json() as { linked: boolean }).linked).toBe(true)
  const sync = await (await as(B)('/api/simplefin/sync', { method: 'POST', body: '{}' })).json() as { ok: boolean; error: string }
  expect(sync).toMatchObject({ ok: false, error: 'SimpleFIN is not linked.' })
})

test('a profile whose binding is not a database binding is refused, never read from env', async () => {
  const { primary, env, as } = await world()
  await primary.exec("INSERT INTO profiles VALUES ('evil', 'Evil', 'SIMPLEFIN_ACCESS_URL'), ('gone', 'Gone', 'DB_MISSING')")
  await primary.exec("INSERT INTO members VALUES ('e@example.com', 'evil'), ('g@example.com', 'gone')")
  expect((await as('e@example.com')('/api/transactions')).status).toBe(403)
  expect((await as('g@example.com')('/api/transactions')).status).toBe(403) // binding named but not deployed
  expect(env).toBeTruthy()
})
