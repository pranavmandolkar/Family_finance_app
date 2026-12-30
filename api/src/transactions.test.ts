import { expect, test } from 'vitest'
import { app } from './index'
import { sqliteD1 } from './sqlite-d1'

test('transaction details: every row (returns and transfers too), app order, dollars', async () => {
  const DB = sqliteD1()
  const add = (id: string, date: string, desc: string, cents: number, bank: string | null, isExpense: number) =>
    DB.prepare('INSERT INTO transactions(id,date,description,amount_cents,category,enhanced_category,sub_category,bank,is_expense) VALUES (?,?,?,?,?,?,?,?,?)')
      .bind(id, date, desc, cents, 'Dining', 'Food & Dining', 'General', bank, isExpense).run()
  await add('z', '2026-01-09', 'FIRST ADDED', 3100, 'Chase', 1)   // sorts after 'a' by id, but was added first
  await add('a', '2026-01-09', 'SECOND ADDED', 4000, 'Chase', 1)
  await add('m', '2026-01-05', 'EARLIER DAY', 1840, null, 1)
  await add('r', '2026-01-15', 'A REFUND', -3500, 'Amex', 0)
  const env = { DB, ACCESS_TEAM_DOMAIN: '', ACCESS_AUD: '', DEV_BYPASS_AUTH: '1' }
  const rows = (await (await app.request('/api/transaction-details', {}, env)).json()) as { id: string; Description: string; Amount: number; Bank: string | null; Category: string }[]
  expect(rows.map((r) => r.Description)).toEqual(['EARLIER DAY', 'FIRST ADDED', 'SECOND ADDED', 'A REFUND'])
  expect(rows.map((r) => r.id)).toEqual(['m', 'z', 'a', 'r'])
  expect(rows.map((r) => r.Amount)).toEqual([18.4, 31, 40, -35])
  expect(rows[0]).toEqual({ id: 'm', Date: '2026-01-05', Description: 'EARLIER DAY', Category: 'Dining', Enhanced_Category: 'Food & Dining', Sub_Category: 'General', Amount: 18.4, Bank: null, Share: null, Prepaid: null })
  // the expenses-only endpoint the other screens use still leaves the refund out
  const exp = (await (await app.request('/api/transactions', {}, env)).json()) as unknown[]
  expect(exp).toHaveLength(3)
})

test('transaction details need Access', async () => {
  const env = { DB: sqliteD1(), ACCESS_TEAM_DOMAIN: 'acme.cloudflareaccess.com', ACCESS_AUD: 'a' }
  expect((await app.request('/api/transaction-details', {}, env)).status).toBe(401)
})

const seedDupes = async (env: { DB: D1Database }) => {
  const ins = env.DB.prepare('INSERT INTO transactions(id, date, description, amount_cents, bank, account) VALUES (?, ?, ?, ?, ?, ?)')
  await env.DB.batch([
    ins.bind('a', '2026-01-12', 'COFFEE', -450, 'Capital One', 'Venture X (4688)'), ins.bind('b', '2026-01-13', 'COFFEE', 450, 'Capital One', 'Venture X (4688)'),
    ins.bind('c', '2026-01-21', 'NETFLIX', 1549, 'Discover', null), ins.bind('d', '2026-01-21', 'NETFLIX', 1549, 'Discover', null),
    ins.bind('e', '2026-03-01', 'SHELL', 3000, 'Discover', null),
  ])
}
const callJson = (env: object, method: string, path: string, body?: unknown) =>
  app.request(path, { method, headers: body === undefined ? {} : { 'Content-Type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body) }, env)

test('duplicates lists the pairs in dollars, honours the window, and refuses a bad one', async () => {
  const env = { DB: sqliteD1(), ACCESS_TEAM_DOMAIN: '', ACCESS_AUD: '', DEV_BYPASS_AUTH: '1' }
  await seedDupes(env)
  const pairs = (await (await callJson(env, 'GET', '/api/duplicates')).json()) as { a: any; b: any }[]
  expect(pairs.map((p) => [p.a.id, p.b.id])).toEqual([['a', 'b'], ['c', 'd']])
  expect(pairs[0]!.a).toEqual({ id: 'a', date: '2026-01-12', description: 'COFFEE', amount: -4.5, bank: 'Capital One', account: 'Venture X (4688)' })
  expect(pairs[1]!.a.account).toBeNull()
  await env.DB.prepare("INSERT INTO transactions(id, date, description, amount_cents) VALUES ('f', '2026-01-17', 'COFFEE', 450)").run()
  expect(((await (await callJson(env, 'GET', '/api/duplicates?window=1')).json()) as unknown[]).length).toBe(2) // f is 4 days after b
  expect(((await (await callJson(env, 'GET', '/api/duplicates?window=4')).json()) as unknown[]).length).toBe(3)
  for (const w of ['0', '15', 'x', '2.5']) expect((await callJson(env, 'GET', `/api/duplicates?window=${w}`)).status).toBe(400)
})

test('delete removes exactly the rows chosen, by id, and says how many', async () => {
  const env = { DB: sqliteD1(), ACCESS_TEAM_DOMAIN: '', ACCESS_AUD: '', DEV_BYPASS_AUTH: '1' }
  await seedDupes(env)
  expect(await (await callJson(env, 'POST', '/api/transactions/delete', { ids: ['a', 'd', 'd', 'nope'] })).json()).toEqual({ deleted: 2 })
  expect((await env.DB.prepare('SELECT id FROM transactions ORDER BY id').all()).results.map((r: any) => r.id)).toEqual(['b', 'c', 'e'])
  expect(await (await callJson(env, 'POST', '/api/transactions/delete', { ids: [] })).json()).toEqual({ deleted: 0 })
  for (const bad of [{}, { ids: 'a' }, { ids: [1] }, { ids: [''] }, { ids: Array.from({ length: 501 }, (_, i) => `x${i}`) }])
    expect((await callJson(env, 'POST', '/api/transactions/delete', bad)).status).toBe(400)
})

test('delete handles more ids than one statement can bind', async () => {
  const env = { DB: sqliteD1(), ACCESS_TEAM_DOMAIN: '', ACCESS_AUD: '', DEV_BYPASS_AUTH: '1' }
  const ins = env.DB.prepare("INSERT INTO transactions(id, date, description, amount_cents) VALUES (?, '2026-01-01', 'X', 1)")
  await env.DB.batch(Array.from({ length: 200 }, (_, i) => ins.bind(`r${i}`)))
  expect(await (await callJson(env, 'POST', '/api/transactions/delete', { ids: Array.from({ length: 200 }, (_, i) => `r${i}`) })).json()).toEqual({ deleted: 200 })
})
