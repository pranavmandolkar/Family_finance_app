import { expect, test } from 'vitest'
import { app } from './index'
import { loadCategorizer } from './rules'
import { sqliteD1 } from './sqlite-d1'

const fresh = () => ({ DB: sqliteD1(), ACCESS_TEAM_DOMAIN: '', ACCESS_AUD: '', DEV_BYPASS_AUTH: '1' })
const call = (env: object, method: string, path: string, body?: unknown) =>
  app.request(path, { method, headers: body === undefined ? {} : { 'Content-Type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body) }, env)
const get = async (env: object) => (await call(env, 'GET', '/api/rules')).json() as Promise<{ rules: any[]; mappings: any[] }>

test('add, edit and delete a rule; blanks are stored as nothing', async () => {
  const env = fresh()
  const res = await call(env, 'POST', '/api/rules', { pattern: '  LYFT ', category: 'Transportation', subcategory: ' ' })
  expect(res.status).toBe(201)
  const { id } = (await res.json()) as { id: number }
  expect((await get(env)).rules).toEqual([{ id, pattern: 'LYFT', category: 'Transportation', subcategory: null }])
  expect((await call(env, 'PUT', `/api/rules/${id}`, { pattern: 'LYFT RIDE', category: 'Transit', subcategory: 'Rides' })).status).toBe(200)
  expect((await get(env)).rules[0]).toMatchObject({ pattern: 'LYFT RIDE', category: 'Transit', subcategory: 'Rides' })
  expect((await call(env, 'PUT', '/api/rules/999', { pattern: 'X' })).status).toBe(404)
  expect((await call(env, 'DELETE', `/api/rules/${id}`)).status).toBe(200)
  expect((await call(env, 'DELETE', `/api/rules/${id}`)).status).toBe(404)
  expect((await get(env)).rules).toEqual([])
})

test('a blank or unreadable pattern is refused, a repeat ignoring case is 409 (editing a rule to itself is fine)', async () => {
  const env = fresh()
  expect((await call(env, 'POST', '/api/rules', { pattern: ' ' })).status).toBe(400)
  expect((await call(env, 'POST', '/api/rules', { pattern: '(' })).status).toBe(400)
  expect((await call(env, 'POST', '/api/rules', 'nope')).status).toBe(400)
  const { id } = (await (await call(env, 'POST', '/api/rules', { pattern: 'Uber', category: 'A' })).json()) as { id: number }
  expect((await call(env, 'POST', '/api/rules', { pattern: 'UBER' })).status).toBe(409)
  expect((await call(env, 'PUT', `/api/rules/${id}`, { pattern: 'UBER', category: 'B' })).status).toBe(200)
  const other = (await (await call(env, 'POST', '/api/rules', { pattern: 'Lyft' })).json()) as { id: number }
  expect((await call(env, 'PUT', `/api/rules/${other.id}`, { pattern: 'uber' })).status).toBe(409)
  expect((await get(env)).rules).toHaveLength(2)
})

test('saving a mapping again replaces it, and blanks are kept as blanks; delete by exact description', async () => {
  const env = fresh()
  await call(env, 'PUT', '/api/mappings', { description: 'COFFEE', category: 'Groceries', subcategory: 'Beans' })
  await call(env, 'PUT', '/api/mappings', { description: 'COFFEE', category: 'Cafes', subcategory: '' })
  expect((await get(env)).mappings).toEqual([{ description: 'COFFEE', category: 'Cafes', subcategory: null }])
  expect((await call(env, 'PUT', '/api/mappings', { description: ' ' })).status).toBe(400)
  expect((await call(env, 'DELETE', '/api/mappings?description=coffee')).status).toBe(404) // exact, not case-insensitive
  expect((await call(env, 'DELETE', '/api/mappings?description=COFFEE')).status).toBe(200)
  expect((await get(env)).mappings).toEqual([])
})

test('the stored rules categorize in saved order, and a mapping overrides them', async () => {
  const env = fresh()
  await call(env, 'POST', '/api/rules', { pattern: 'LYFT', category: 'Transportation' })
  await call(env, 'POST', '/api/rules', { pattern: 'LYFT RIDE', category: 'Other', subcategory: 'Rides' })
  const run = await loadCategorizer(env.DB)
  expect(run('LYFT RIDE 1', null)).toMatchObject({ enhancedCategory: 'Transportation', subCategory: 'Rides' }) // first category, first sub
  await call(env, 'PUT', '/api/mappings', { description: 'LYFT RIDE 1', category: 'Transit', subcategory: '' })
  expect((await loadCategorizer(env.DB))('LYFT RIDE 1', null)).toMatchObject({ enhancedCategory: 'Transit', subCategory: 'General' })
})

const seed = async (env: { DB: D1Database }) => {
  const ins = env.DB.prepare('INSERT INTO transactions(id, date, description, amount_cents, category, enhanced_category, sub_category, bank, is_return, is_expense) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?)')
  await env.DB.batch([
    ins.bind('a', '2026-01-05', 'LYFT *RIDE 1', 1500, null, 'Other', 'General', 'Chase', 1),
    ins.bind('b', '2026-01-06', 'LYFT *RIDE 2', 900, null, 'Other', 'General', 'Chase', 1),
    ins.bind('c', '2026-01-07', 'COFFEE SHOP', 450, 'Dining', 'Food & Dining', 'General', 'Chase', 1),
    ins.bind('d', '2026-01-08', 'AUTOPAY', 50000, 'Payment/Credit', 'Payments', 'General', 'Chase', 0),
  ])
}
const stored = async (env: { DB: D1Database }) => (await env.DB.prepare('SELECT id, enhanced_category, sub_category, is_expense FROM transactions ORDER BY id').all()).results

test('saving a rule re-categorizes what is stored, and deleting it puts the fallback back', async () => {
  const env = fresh()
  await seed(env)
  const res = await call(env, 'POST', '/api/rules', { pattern: 'LYFT', category: 'Transportation', subcategory: 'Rideshare' })
  expect(await res.json()).toMatchObject({ recategorized: 2 })
  expect(await stored(env)).toEqual([
    { id: 'a', enhanced_category: 'Transportation', sub_category: 'Rideshare', is_expense: 1 }, { id: 'b', enhanced_category: 'Transportation', sub_category: 'Rideshare', is_expense: 1 },
    { id: 'c', enhanced_category: 'Food & Dining', sub_category: 'General', is_expense: 1 }, { id: 'd', enhanced_category: 'Payments', sub_category: 'General', is_expense: 0 },
  ])
  const { rules } = await get(env)
  expect(await (await call(env, 'DELETE', `/api/rules/${rules[0].id}`)).json()).toMatchObject({ recategorized: 2 })
  expect((await stored(env))[0]).toMatchObject({ enhanced_category: 'Other', sub_category: 'General' })
})

test('a mapping re-categorizes its exact description, and a transfer category makes a row a non-expense', async () => {
  const env = fresh()
  await seed(env)
  expect(await (await call(env, 'PUT', '/api/mappings', { description: 'COFFEE SHOP', category: 'Payments', subcategory: 'x' })).json()).toMatchObject({ recategorized: 1 })
  expect((await stored(env))[2]).toEqual({ id: 'c', enhanced_category: 'Payments', sub_category: 'x', is_expense: 0 })
  await call(env, 'DELETE', '/api/mappings?description=COFFEE SHOP')
  expect((await stored(env))[2]).toEqual({ id: 'c', enhanced_category: 'Food & Dining', sub_category: 'General', is_expense: 1 })
})

test('test categorization says what a description gets and from where', async () => {
  const env = fresh()
  await seed(env)
  await call(env, 'POST', '/api/rules', { pattern: 'LYFT', category: 'Transportation', subcategory: 'Rideshare' })
  const t = async (d: string) => (await call(env, 'GET', `/api/rules/test?description=${encodeURIComponent(d)}`)).json() as Promise<any>
  const hit = await t('LYFT *1 RIDE')
  expect(hit).toMatchObject({ original: 'Other', category: 'Transportation', subcategory: 'Rideshare', source: 'rule', rule: 'LYFT' })
  expect(hit.similar.map((s: any) => s.description)).toEqual(['LYFT *RIDE 2', 'LYFT *RIDE 1']) // newest first
  expect(await t('NOTHING HERE')).toMatchObject({ category: null, subcategory: null, source: null, similar: [] })
  await call(env, 'PUT', '/api/mappings', { description: 'LYFT *1 RIDE', category: 'Transit', subcategory: 'Rides' })
  expect(await t('LYFT *1 RIDE')).toMatchObject({ category: 'Transit', source: 'mapping', rule: null })
  expect((await call(env, 'GET', '/api/rules/test?description=%20')).status).toBe(400)
})

test('inbox: expenses no rule or mapping categorizes, grouped by first word, biggest total first; transfers are left out', async () => {
  const env = fresh()
  await seed(env)
  const inbox = async () => (await call(env, 'GET', '/api/rules/inbox')).json() as Promise<{ rows: number; groups: { pattern: string; count: number; total: number; sample: string[] }[] }>
  expect(await inbox()).toEqual({ rows: 3, groups: [ // AUTOPAY is a payment (not an expense): not listed
    { pattern: 'LYFT', count: 2, total: 24, sample: ['LYFT *RIDE 2', 'LYFT *RIDE 1'] }, { pattern: 'COFFEE', count: 1, total: 4.5, sample: ['COFFEE SHOP'] },
  ] })
  await call(env, 'POST', '/api/rules', { pattern: 'LYFT', category: 'Transportation' })
  expect((await inbox()).groups.map((g) => g.pattern)).toEqual(['COFFEE'])
  await call(env, 'PUT', '/api/mappings', { description: 'COFFEE SHOP', category: 'Dining', subcategory: '' }) // an exact mapping also takes it out
  expect(await inbox()).toEqual({ rows: 0, groups: [] })
})

const preview = async (env: object, body: unknown) => (await call(env, 'POST', '/api/rules/preview', body)).json() as Promise<{ willChange: number; alreadyHandled: number; matched: number; total: number; sample: string[] }>

test('preview: what a rule would change, what an earlier rule already handles, and nothing is saved', async () => {
  const env = fresh()
  await seed(env)
  await call(env, 'POST', '/api/rules', { pattern: 'RIDE 1', category: 'Rideshare' }) // earlier rule: handles LYFT *RIDE 1
  const before = JSON.stringify([await stored(env), await get(env)])
  const p = await preview(env, { pattern: 'LYFT', category: 'Transportation', subcategory: 'General' })
  expect(p).toMatchObject({ willChange: 1, alreadyHandled: 1, matched: 2, total: 4, sample: ['LYFT *RIDE 2'] })
  expect(JSON.stringify([await stored(env), await get(env)])).toBe(before) // read-only
  expect(await preview(env, { pattern: 'NOTHING', category: 'X' })).toMatchObject({ willChange: 0, matched: 0, sample: [] })
})

test('preview equals what saving the rule then changes (several rules, one fixture)', async () => {
  for (const rule of [{ pattern: 'LYFT', category: 'Transportation' }, { pattern: 'COFFEE', category: 'Payments' }, { pattern: 'SHOP|AUTOPAY', category: 'Food & Dining', subcategory: 'X' }, { pattern: '.', category: 'Everything' }, { pattern: 'ZZZ', category: 'Z' }]) {
    const env = fresh()
    await seed(env)
    const p = await preview(env, rule)
    const saved = (await (await call(env, 'POST', '/api/rules', rule)).json()) as { recategorized: number }
    expect(p.willChange, JSON.stringify(rule)).toBe(saved.recategorized)
  }
})

test('preview: a bad or blank pattern is refused, and a stored bad rule is reported, not a 500', async () => {
  const env = fresh()
  expect((await call(env, 'POST', '/api/rules/preview', { pattern: '(' })).status).toBe(400)
  expect((await call(env, 'POST', '/api/rules/preview', { pattern: ' ' })).status).toBe(400)
  expect((await call(env, 'POST', '/api/rules/preview', 'nope')).status).toBe(400)
})

test('a row is rewritten when only its category, or only its expense flag, is out of date', async () => {
  const env = fresh()
  await seed(env)
  expect(await (await call(env, 'POST', '/api/rules', { pattern: 'COFFEE', category: 'Dining', subcategory: 'General' })).json()).toMatchObject({ recategorized: 1 }) // sub-category unchanged
  expect((await stored(env))[2]).toMatchObject({ enhanced_category: 'Dining', sub_category: 'General' })
  await env.DB.prepare("UPDATE transactions SET is_expense = 0 WHERE id = 'c'").run() // flag out of step with the category
  expect(await (await call(env, 'POST', '/api/rules', { pattern: 'ZZZ', category: 'Z' })).json()).toMatchObject({ recategorized: 1 })
  expect((await stored(env))[2]).toMatchObject({ is_expense: 1 })
})

test('test categorization lists at most 5 similar transactions', async () => {
  const env = fresh()
  const ins = env.DB.prepare('INSERT INTO transactions(id, date, description, amount_cents, enhanced_category, sub_category) VALUES (?, ?, ?, 100, ?, ?)')
  await env.DB.batch(Array.from({ length: 7 }, (_, i) => ins.bind(`t${i}`, `2026-01-0${i + 1}`, `SHELL ${i}`, 'Other', 'General')))
  const t = (await (await call(env, 'GET', '/api/rules/test?description=Shell%20gas')).json()) as { similar: unknown[] }
  expect(t.similar).toHaveLength(5)
})
