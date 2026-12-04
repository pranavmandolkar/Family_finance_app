import { expect, test } from 'vitest'
import { app } from './index'
import { sqliteD1 } from './sqlite-d1'

const fresh = () => ({ DB: sqliteD1(), ACCESS_TEAM_DOMAIN: '', ACCESS_AUD: '', DEV_BYPASS_AUTH: '1' })
const call = (env: object, method: string, path: string, body?: unknown, headers: Record<string, string> = {}) =>
  app.request(path, { method, headers: { ...(body === undefined ? {} : { 'Content-Type': 'application/json' }), ...headers }, body: body === undefined ? undefined : JSON.stringify(body) }, env)
const get = async (env: object) => (await call(env, 'GET', '/api/inputs')).json() as Promise<Record<string, any[]> & { categories: { recurring: string[]; budget: string[]; subcategories: Record<string, string[]> } }>

const income = { person: 'Pranav', income_source: 'Salary', amount: 4000, frequency: 'Bi-weekly', start_month: '2025-01-01', end_month: null }
const payment = { description: 'Rent', amount: 1800.5, frequency: 'Monthly', category: 'Mortgage', sub_category: '', payment_type: 'Fixed', start_month: '2026-01-01' }

test('add an income source: dollars out, source defaults to the person, stored as cents', async () => {
  const env = fresh()
  const res = await call(env, 'POST', '/api/inputs/income', { ...income, income_source: '  ' })
  expect(res.status).toBe(201)
  const [row] = (await get(env)).income
  expect(row).toMatchObject({ person: 'Pranav', income_source: 'Pranav', amount: 4000, frequency: 'Bi-weekly', start_month: '2025-01-01', end_month: null })
  expect(row.id).toMatch(/^income_/)
})

test.each([
  ['income', { ...income, amount: 0 }, /greater than 0/], ['income', { ...income, amount: -5 }, /greater than 0/], ['income', { ...income, amount: '40' }, /greater than 0/],
  ['income', { ...income, person: '  ' }, /Person/], ['income', { ...income, frequency: 'Quarterly' }, /Frequency/],
  ['income', { ...income, start_month: '2026-02-30' }, /Start month/], ['income', { ...income, end_month: 'soon' }, /End month/],
  ['payments', { ...payment, description: '' }, /Description/], ['payments', { ...payment, category: ' ' }, /Category/],
  ['payments', { ...payment, payment_type: 'Sometimes' }, /Payment type/], ['budget', { ...payment, frequency: 'Daily' }, /Frequency/],
])('%s rejects %j', async (route, body, message) => {
  const env = fresh()
  const res = await call(env, 'POST', `/api/inputs/${route}`, body)
  expect(res.status).toBe(400)
  expect(((await res.json()) as { error: string }).error).toMatch(message)
  expect((await get(env))[route]).toEqual([])
})

test('payments and budget default the sub-category to General; adjustments may have no category and allow One-Time', async () => {
  const env = fresh()
  await call(env, 'POST', '/api/inputs/payments', payment)
  await call(env, 'POST', '/api/inputs/budget', { ...payment, description: 'Food', category: 'Dining', payment_type: 'Variable' })
  expect((await call(env, 'POST', '/api/inputs/adjustments', { description: 'Refund', amount: 50, frequency: 'One-Time', start_month: '2026-02-01' })).status).toBe(201)
  const d = await get(env)
  expect(d.payments[0]).toMatchObject({ amount: 1800.5, sub_category: 'General', payment_type: 'Fixed', category: 'Mortgage' })
  expect(d.budget[0]).toMatchObject({ payment_type: 'Variable' })
  expect(d.adjustments[0]).toMatchObject({ category: null, sub_category: 'General', frequency: 'One-Time', payment_type: null })
})

test('edit and delete work on the right kind only, and unknown ids are 404', async () => {
  const env = fresh()
  const { id } = (await (await call(env, 'POST', '/api/inputs/payments', payment)).json()) as { id: string }
  expect((await call(env, 'PUT', `/api/inputs/payments/${id}`, { ...payment, amount: 99, end_month: '2026-12-31' })).status).toBe(200)
  expect((await get(env)).payments[0]).toMatchObject({ id, amount: 99, end_month: '2026-12-31' })
  expect((await call(env, 'PUT', `/api/inputs/budget/${id}`, payment)).status).toBe(404) // same id, wrong kind
  expect((await call(env, 'DELETE', `/api/inputs/budget/${id}`)).status).toBe(404)
  expect((await call(env, 'PUT', '/api/inputs/payments/nope', payment)).status).toBe(404)
  expect((await call(env, 'PUT', `/api/inputs/payments/${id}`, { ...payment, amount: 0 })).status).toBe(400)
  expect((await call(env, 'DELETE', `/api/inputs/payments/${id}`)).status).toBe(200)
  expect((await get(env)).payments).toEqual([])
})

test('ids stay unique after a delete (the old app reused len+1)', async () => {
  const env = fresh()
  const ids: string[] = []
  for (let i = 0; i < 3; i++) ids.push(((await (await call(env, 'POST', '/api/inputs/income', income)).json()) as { id: string }).id)
  await call(env, 'DELETE', `/api/inputs/income/${ids[0]}`)
  ids.push(((await (await call(env, 'POST', '/api/inputs/income', income)).json()) as { id: string }).id)
  expect(new Set(ids).size).toBe(4)
  expect((await get(env)).income).toHaveLength(3)
})

test('categories: defaults, add, duplicates, sub-categories', async () => {
  const env = fresh()
  const first = await get(env)
  expect(first.categories.recurring).toEqual(['Day care', 'India', 'Loan', 'Mortgage', 'Savings', 'Utilities'])
  expect(first.categories.budget).toContain('Dining')
  expect(first.categories.subcategories).toEqual({ 'Day care': ['Day care'] }) // the app's starting list
  expect((await call(env, 'POST', '/api/categories', { type: 'recurring', name: ' Pets ' })).status).toBe(201)
  expect((await call(env, 'POST', '/api/categories', { type: 'recurring', name: 'Pets' })).status).toBe(409)
  expect((await call(env, 'POST', '/api/categories', { type: 'recurring', name: 'Loan' })).status).toBe(409) // a built-in
  expect((await call(env, 'POST', '/api/categories', { type: 'budget', name: 'Pets' })).status).toBe(201) // separate lists
  expect((await call(env, 'POST', '/api/categories', { type: 'sub', category: 'Pets', name: 'Vet' })).status).toBe(201)
  expect((await call(env, 'POST', '/api/categories', { type: 'sub', category: 'Pets', name: 'Vet' })).status).toBe(409)
  expect((await call(env, 'POST', '/api/categories', { type: 'sub', category: 'Nonexistent', name: 'x' })).status).toBe(400)
  expect((await call(env, 'POST', '/api/categories', { type: 'recurring', name: '' })).status).toBe(400)
  const d = await get(env)
  expect(d.categories.recurring).toContain('Pets')
  expect(d.categories.recurring).toEqual([...d.categories.recurring].sort())
  expect(d.categories.subcategories).toEqual({ 'Day care': ['Day care'], Pets: ['Vet'] }) // the starting entry stays once something is saved
})

test('the Overview sees an edit straight away', async () => {
  const env = fresh()
  await call(env, 'POST', '/api/inputs/income', income)
  const ov = (await (await call(env, 'GET', '/api/overview')).json()) as { inputs: { income: { amount: number; frequency: string }[] } }
  expect(ov.inputs.income).toMatchObject([{ amount: 4000, frequency: 'Bi-weekly' }])
})

test('writes refuse cross-site and non-JSON requests; same-site and no-Origin ones pass', async () => {
  const env = fresh()
  const host = { Host: 'finance.example' }
  expect((await call(env, 'POST', '/api/inputs/income', income, { ...host, Origin: 'https://evil.example' })).status).toBe(403)
  expect((await call(env, 'DELETE', '/api/inputs/income/x', undefined, { ...host, Origin: 'https://evil.example' })).status).toBe(403)
  expect((await call(env, 'POST', '/api/inputs/income', income, { ...host, Origin: 'https://finance.example' })).status).toBe(201)
  expect((await call(env, 'POST', '/api/inputs/income', income, host)).status).toBe(201)
  // an origin on the allowlist passes (the dev server, which the proxy makes look like another host); one that is merely similar does not
  const listed = { ...env, ALLOWED_ORIGINS: 'http://localhost:5173, https://app.example' }
  expect((await call(listed, 'POST', '/api/inputs/income', income, { ...host, Origin: 'http://localhost:5173' })).status).toBe(201)
  expect((await call(listed, 'POST', '/api/inputs/income', income, { ...host, Origin: 'http://localhost:5173.evil.example' })).status).toBe(403)
  expect((await call(listed, 'POST', '/api/inputs/income', income, { ...host, Origin: 'https://evil.example' })).status).toBe(403)
  expect((await call(env, 'POST', '/api/inputs/income', income, { ...host, Origin: 'null' })).status).toBe(403) // sandboxed pages send the text "null"
  const form = await app.request('/api/inputs/income', { method: 'POST', headers: { 'Content-Type': 'text/plain' }, body: JSON.stringify(income) }, env)
  expect(form.status).toBe(415)
  expect((await get(env)).income).toHaveLength(3)
})

test('writes need Access like everything else', async () => {
  const env = { ...fresh(), DEV_BYPASS_AUTH: '0', ACCESS_TEAM_DOMAIN: 'acme.cloudflareaccess.com', ACCESS_AUD: 'a' }
  expect((await call(env, 'POST', '/api/inputs/income', income)).status).toBe(401)
  expect((await call(env, 'POST', '/api/categories', { type: 'recurring', name: 'x' })).status).toBe(401)
})
