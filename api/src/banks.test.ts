import { expect, test } from 'vitest'
import { app } from './index'
import { sqliteD1 } from './sqlite-d1'

// Seed mirrors the Python golden's (golden/golden.py, rename_bank_*): the same rows and the same two renames.
const SEED: [string, string, number, string, string][] = [
  ['2026-01-03', 'SOUTHWES AIR 5262', 30150, 'Discover', ''],
  ['2026-01-10', 'UBER *TRIP', 1840, 'Capital One', 'Venture X (4688)'],
  ['2026-01-11', 'UBER *TRIP', 1840, 'Capital One', ''],
  ['2026-01-12', 'COFFEE', 450, 'Capital One', 'Venture X (4688)'],
  ['2026-01-21', 'NETFLIX.COM', 1549, 'Discover', ''],
  ['2026-01-21', 'NETFLIX.COM', 1549, 'Discover', ''], // a real same-day repeat
]
const fresh = () => {
  const DB = sqliteD1()
  SEED.forEach(([date, d, cents, bank, account], i) =>
    DB.prepare('INSERT INTO transactions(id,date,description,amount_cents,bank,account) VALUES (?,?,?,?,?,?)').bind(`r${i}`, date, d, cents, bank, account || null).run())
  return { DB, ACCESS_TEAM_DOMAIN: '', ACCESS_AUD: '', DEV_BYPASS_AUTH: '1' }
}
const post = (env: object, body: unknown) => app.request('/api/banks/rename', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }, env)
const rows = async (e: { DB: D1Database }) => (await e.DB.prepare('SELECT id, bank, account FROM transactions ORDER BY id').all()).results
const aliases = async (e: { DB: D1Database }) => JSON.parse((await e.DB.prepare("SELECT value FROM settings WHERE key = 'bank_aliases'").first<{ value: string }>())?.value ?? '{}')

test('a whole-bank rename moves every row, keeps real same-day repeats, and is remembered as an alias', async () => {
  const e = fresh()
  const res = await post(e, { bank: 'Discover', account: '', into: 'Discover It' })
  expect(await res.json()).toEqual({ renamed: 3, duplicates: 0 }) // the golden collapses the two NETFLIX rows into one; that is the intended fix
  expect((await rows(e)).filter((r: any) => r.bank === 'Discover It')).toHaveLength(3)
  expect(await aliases(e)).toEqual({ Discover: 'Discover It' })
})

test('renaming one account of a shared bank moves only it, sets the account, and makes no alias', async () => {
  const e = fresh()
  const res = await post(e, { bank: 'Capital One', account: '', into: 'Venture X', intoAccount: 'Venture X (4688)' })
  expect(await res.json()).toEqual({ renamed: 1, duplicates: 0 })
  expect(await rows(e)).toEqual([
    { id: 'r0', bank: 'Discover', account: null }, { id: 'r1', bank: 'Capital One', account: 'Venture X (4688)' },
    { id: 'r2', bank: 'Venture X', account: 'Venture X (4688)' }, { id: 'r3', bank: 'Capital One', account: 'Venture X (4688)' },
    { id: 'r4', bank: 'Discover', account: null }, { id: 'r5', bank: 'Discover', account: null },
  ])
  expect(await aliases(e)).toEqual({})
})

test('merging into an existing bank drops only the rows the merge made redundant, one for one', async () => {
  const e = fresh()
  // the same charge twice under "Old Chase" (a real repeat) and once under "Chase" (already synced), plus one only under Old Chase
  const add = (id: string, date: string, bank: string) => e.DB.prepare("INSERT INTO transactions(id,date,description,amount_cents,bank) VALUES (?,?,'LUNCH',900,?)").bind(id, date, bank).run()
  await add('o1', '2026-02-01', 'Old Chase'); await add('o2', '2026-02-01', 'Old Chase'); await add('c1', '2026-02-01', 'Chase'); await add('o3', '2026-02-02', 'Old Chase')
  expect(await (await post(e, { bank: 'Old Chase', account: '', into: 'Chase' })).json()).toEqual({ renamed: 2, duplicates: 1 })
  expect((await rows(e)).filter((r: any) => ['o1', 'o2', 'o3', 'c1'].includes(r.id)).map((r: any) => r.id)).toEqual(['c1', 'o2', 'o3'])
  // the other seed rows, which had nothing to do with it, are untouched even though NETFLIX repeats
  expect((await rows(e)).filter((r: any) => r.bank === 'Discover')).toHaveLength(3)
})

test('aliases follow a chain of renames and never point back', async () => {
  const e = fresh()
  await post(e, { bank: 'Discover', account: '', into: 'Discover It' })
  await post(e, { bank: 'Discover It', account: '', into: 'Discover Card' })
  expect(await aliases(e)).toEqual({ Discover: 'Discover Card', 'Discover It': 'Discover Card' })
  await post(e, { bank: 'Discover Card', account: '', into: 'Discover' }) // back to the original name
  expect(await aliases(e)).toEqual({ 'Discover It': 'Discover', 'Discover Card': 'Discover' })
})

test('big renames are chunked and atomic: a failure part-way leaves everything as it was', async () => {
  const e = fresh()
  for (let i = 0; i < 200; i++) await e.DB.prepare("INSERT INTO transactions(id,date,description,amount_cents,bank) VALUES (?, '2026-03-01', ?, 100, 'Big')").bind(`b${i}`, `D${i}`).run()
  expect(await (await post(e, { bank: 'Big', account: '', into: 'Bigger' })).json()).toEqual({ renamed: 200, duplicates: 0 })
  const real = e.DB.batch.bind(e.DB)
  e.DB.batch = (async (qs: D1PreparedStatement[]) => real([...qs, e.DB.prepare('INSERT INTO nope VALUES (1)')])) as never
  expect((await post(e, { bank: 'Bigger', account: '', into: 'Biggest' })).status).toBe(500)
  expect((await e.DB.prepare("SELECT COUNT(*) AS n FROM transactions WHERE bank = 'Bigger'").first<{ n: number }>())!.n).toBe(200)
})

test('bad input and stale choices are refused without changing anything', async () => {
  const e = fresh()
  for (const body of [{}, { bank: 'Discover', account: '', into: '' }, { bank: 'Discover', account: '', into: 'Discover' }, { bank: 'Discover', account: '', into: 'X', intoAccount: '' }, { bank: 'Discover', into: 'X' }])
    expect((await post(e, body)).status).toBe(400)
  expect((await post(e, { bank: 'Gone', account: '', into: 'X' })).status).toBe(404)
  expect((await post(e, { bank: 'Capital One', account: 'Nope', into: 'X' })).status).toBe(404)
  expect(await aliases(e)).toEqual({})
})

test('the bank list: one row per bank + account, with counts, last date and SimpleFIN flag', async () => {
  const e = fresh()
  await e.DB.prepare("INSERT INTO settings(key, value) VALUES ('simplefin_accounts', ?)").bind(JSON.stringify({ A: { org: 'capital one' } })).run()
  const list = (await (await app.request('/api/banks', {}, e)).json()) as object[]
  expect(list).toEqual([
    { bank: 'Capital One', account: '', count: 1, last: '2026-01-11', simplefin: true },
    { bank: 'Capital One', account: 'Venture X (4688)', count: 2, last: '2026-01-12', simplefin: true },
    { bank: 'Discover', account: '', count: 3, last: '2026-01-21', simplefin: false },
  ])
})

test('moving rows onto a target account dedups against that account, not the old blank one', async () => {
  const e = fresh()
  // r2 is the blank-account UBER row of Capital One; the same charge already synced under Venture X / Venture X (4688)
  await e.DB.prepare("INSERT INTO transactions(id,date,description,amount_cents,bank,account) VALUES ('v1','2026-01-11','UBER *TRIP',1840,'Venture X','Venture X (4688)')").run()
  expect(await (await post(e, { bank: 'Capital One', account: '', into: 'Venture X', intoAccount: 'Venture X (4688)' })).json()).toEqual({ renamed: 0, duplicates: 1 })
  expect((await rows(e)).some((r: any) => r.id === 'r2')).toBe(false)
})
