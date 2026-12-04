import { expect, test } from 'vitest'
import { app } from './index'
import { sqliteD1 } from './sqlite-d1'

const fresh = () => ({ DB: sqliteD1(), ACCESS_TEAM_DOMAIN: '', ACCESS_AUD: '', DEV_BYPASS_AUTH: '1' })
const call = (env: object, method: string, path: string, body?: unknown) =>
  app.request(path, { method, headers: body === undefined ? {} : { 'Content-Type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body) }, env)
const up = (env: object, bank: string, text: string, fileName = 'f.csv') => call(env, 'POST', '/api/upload', { bank, fileName, text })
const rows = (env: { DB: D1Database }) => env.DB.prepare('SELECT date, description, amount_cents, enhanced_category, sub_category, bank, account, is_return, is_expense, simplefin_id FROM transactions ORDER BY date, description').all()

const DISCOVER = 'Trans. Date,Post Date,Description,Amount,Category\n01/05/2026,01/06/2026,AMAZON MKTPLACE PMTS,42.17,Merchandise\n01/09/2026,01/10/2026,REFUND AMAZON,-42.17,Merchandise\n01/12/2026,01/13/2026,NETFLIX.COM,15.49,Services\n'

test('a first upload stores every row, categorized, with cents and the expense flag', async () => {
  const env = fresh()
  const res = await up(env, 'discover', DISCOVER)
  expect(res.status).toBe(200)
  expect(await res.json()).toEqual({ added: 3, replaced: 0, duplicates: 0, skipped: [] })
  expect((await rows(env)).results).toEqual([
    { date: '2026-01-05', description: 'AMAZON MKTPLACE PMTS', amount_cents: 4217, enhanced_category: 'Shopping', sub_category: 'General', bank: 'Discover', account: null, is_return: 0, is_expense: 1, simplefin_id: null },
    { date: '2026-01-09', description: 'REFUND AMAZON', amount_cents: -4217, enhanced_category: 'Shopping', sub_category: 'General', bank: 'Discover', account: null, is_return: 0, is_expense: 0, simplefin_id: null },
    { date: '2026-01-12', description: 'NETFLIX.COM', amount_cents: 1549, enhanced_category: 'Services', sub_category: 'General', bank: 'Discover', account: null, is_return: 0, is_expense: 1, simplefin_id: null },
  ])
})

test('uploading the same file again adds nothing; an overlapping file adds only the new rows', async () => {
  const env = fresh()
  await up(env, 'discover', DISCOVER)
  expect(await (await up(env, 'discover', DISCOVER)).json()).toMatchObject({ added: 0, duplicates: 3 })
  const more = DISCOVER + '01/20/2026,01/21/2026,HULU,7.99,Services\n'
  expect(await (await up(env, 'discover', more)).json()).toMatchObject({ added: 1, duplicates: 3 })
  expect((await rows(env)).results).toHaveLength(4)
})

test('stored vendor rules and mappings categorize the upload; a transfer is not an expense', async () => {
  const env = fresh()
  await call(env, 'POST', '/api/rules', { pattern: 'NETFLIX', category: 'Entertainment', subcategory: 'Streaming' })
  await call(env, 'PUT', '/api/mappings', { description: 'HULU', category: 'Entertainment', subcategory: '' })
  await up(env, 'discover', DISCOVER + '01/20/2026,01/21/2026,HULU,7.99,Services\n01/21/2026,01/22/2026,AUTOPAY,500,Payments and Credits\n')
  const by = Object.fromEntries((await rows(env)).results.map((r: any) => [r.description, r]))
  expect(by['NETFLIX.COM']).toMatchObject({ enhanced_category: 'Entertainment', sub_category: 'Streaming' })
  expect(by.HULU).toMatchObject({ enhanced_category: 'Entertainment', sub_category: 'General' })
  expect(by.AUTOPAY).toMatchObject({ enhanced_category: 'Payments', is_expense: 0 })
})

test('a bank alias relabels the uploaded rows', async () => {
  const env = fresh()
  await env.DB.prepare("INSERT INTO settings(key, value) VALUES ('bank_aliases', ?)").bind(JSON.stringify({ Discover: 'Discover It' })).run()
  await up(env, 'discover', DISCOVER)
  expect(new Set((await rows(env)).results.map((r: any) => r.bank))).toEqual(new Set(['Discover It']))
})

test('rows that cannot be stored are reported, not silently dropped', async () => {
  const env = fresh()
  const res = await up(env, 'best_buy', 'Transaction Date\tDescription\tDebit/Credit\n01/05/2026\tGOOD\t10.00\n01/06/2026\tNO AMOUNT\t\n')
  expect(await res.json()).toMatchObject({ added: 1, skipped: [{ line: 3, reason: 'no usable amount' }] })
})

test.each([
  [{ bank: 'chase', text: 'a' }, /Bank must be/], [{ bank: 'discover', text: '  ' }, /empty/], [{ bank: 'discover', text: 5 }, /empty/],
  [{ bank: 'discover', text: 'x'.repeat(5_000_001) }, /too large/], [{ bank: 'discover', text: 'Wrong,Header\n1,2\n' }, /no "Trans. Date"/],
  [{ bank: 'discover', text: 'Trans. Date,Description,Amount\n13/45/2026,X,1\n' }, /not a date/],
])('%j is refused with a message and stores nothing', async (body, message) => {
  const env = fresh()
  const res = await call(env, 'POST', '/api/upload', body)
  expect(res.status).toBe(400)
  expect(((await res.json()) as { error: string }).error).toMatch(message)
  expect((await rows(env)).results).toEqual([])
})

test('a stored rule that is no longer a valid pattern stops the upload before anything is written', async () => {
  const env = fresh()
  await env.DB.prepare("INSERT INTO vendor_rules(pattern, category) VALUES ('(', 'Bad')").run()
  const res = await up(env, 'discover', DISCOVER)
  expect(res.status).toBe(400)
  expect((await rows(env)).results).toEqual([])
})

test('a SimpleFIN-style batch replaces the stored row with the same SimpleFIN id, in one batch', async () => {
  const env = fresh()
  const { storeBatch } = await import('./upload')
  const sf = (amount: number, id: string) => ({ date: '2026-01-10', description: 'UBER *TRIP', category: null, amount, bank: 'Capital One', isReturn: false, account: 'Venture X (4688)', simplefinId: id })
  await storeBatch(env.DB, [sf(18.4, 's1'), sf(18.4, 's2')], 'Capital One')
  expect(await storeBatch(env.DB, [sf(19, 's1')], 'Capital One')).toEqual({ added: 1, replaced: 1, duplicates: 0 })
  expect((await rows(env)).results.map((r: any) => [r.amount_cents, r.simplefin_id]).sort()).toEqual([[1840, 's2'], [1900, 's1']])
})

test('a manual upload and a sync of the same charge are both stored (the app leaves this to the duplicate review)', async () => {
  const env = fresh()
  const { storeBatch } = await import('./upload')
  await up(env, 'capital_one', 'Transaction Date,Description,Debit,Credit,Category\n2026-01-10,UBER *TRIP,18.40,,Services\n')
  await storeBatch(env.DB, [{ date: '2026-01-10', description: 'UBER *TRIP', category: null, amount: 18.4, bank: 'Capital One', isReturn: false, account: 'Venture X (4688)', simplefinId: 's1' }], 'Capital One')
  expect((await rows(env)).results).toHaveLength(2)
})

const sfRow = (amount: number, id: string) => ({ date: '2026-01-10', description: `CHARGE ${id}`, category: null, amount, bank: 'Capital One', isReturn: false, account: 'Venture X (4688)', simplefinId: id })

test('replacing hundreds of rows at once works (the deletes are chunked for D1)', async () => {
  const env = fresh()
  const { storeBatch } = await import('./upload')
  const ids = Array.from({ length: 250 }, (_, i) => `s${i}`)
  await storeBatch(env.DB, ids.map((id) => sfRow(1, id)), 'Capital One')
  expect(await storeBatch(env.DB, ids.map((id) => sfRow(2, id)), 'Capital One')).toEqual({ added: 250, replaced: 250, duplicates: 0 })
  expect((await rows(env)).results.every((r: any) => r.amount_cents === 200)).toBe(true)
})

test('if any statement fails, nothing changes (deletes and inserts are one batch)', async () => {
  const env = fresh()
  const { storeBatch } = await import('./upload')
  await storeBatch(env.DB, [sfRow(1, 's1')], 'Capital One')
  await expect(storeBatch(env.DB, [sfRow(2, 's1'), sfRow(3, 's1')], 'Capital One')).rejects.toThrow() // the second insert repeats the row id
  expect((await rows(env)).results.map((r: any) => r.amount_cents)).toEqual([100])
})
