import { readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { expect, test } from 'vitest'
import { categorizerCheck, summarize } from './parity'
import { sqliteD1 } from './sqlite-d1'

// Synthetic: figures worked out by hand.
test('summary: expenses per month and category in dollars, net worth per month, rows with no category left out', async () => {
  const DB = sqliteD1()
  const tx = DB.prepare('INSERT INTO transactions(id, date, description, amount_cents, category, enhanced_category, sub_category, bank, is_expense) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)')
  await DB.batch([
    tx.bind('1', '2026-01-05', 'A', 1010, null, 'Food', 'General', 'B', 1), tx.bind('2', '2026-01-20', 'B', 1020, null, 'Food', 'General', 'B', 1), // 20.30
    tx.bind('3', '2026-01-21', 'C', 500, null, 'Fuel', 'General', 'B', 1), tx.bind('4', '2026-02-01', 'D', 7, null, 'Food', 'General', 'B', 1),
    tx.bind('5', '2026-02-02', 'E', -999, null, 'Food', 'General', 'B', 0), tx.bind('6', '2026-02-03', 'F', 100, null, null, 'General', 'B', 1), // not an expense; no category
  ])
  await DB.exec("INSERT INTO accounts(id) VALUES ('a1'), ('a2'); INSERT INTO balances(id, account_id, month, balance_cents) VALUES ('b1','a1','2026-01-01',10010), ('b2','a2','2026-01-01',5), ('b3','a1','2026-02-01',-1);")
  expect(await summarize(DB)).toEqual({
    rows: 6, expense_rows: 5,
    expenses_by_month_category: { '2026-01': { Food: 20.3, Fuel: 5 }, '2026-02': { Food: 0.07 } },
    net_worth_total_by_month: { '2026-01-01': 100.15, '2026-02-01': -0.01 },
  })
})

test('summary leaves out net worth when there are no balances', async () => {
  expect(Object.keys(await summarize(sqliteD1()))).toEqual(['rows', 'expense_rows', 'expenses_by_month_category'])
})

test('categorizer check lists only rows where the stored values differ from the TypeScript categorizer', async () => {
  const DB = sqliteD1()
  await DB.exec(`INSERT INTO vendor_rules(pattern, category, subcategory) VALUES ('LYFT', 'Transportation', 'Rideshare');
    INSERT INTO transactions(id, date, description, amount_cents, category, enhanced_category, sub_category, is_expense) VALUES
    ('ok', '2026-01-01', 'LYFT RIDE', 900, NULL, 'Transportation', 'Rideshare', 1),
    ('cat', '2026-01-02', 'LYFT RIDE', 900, NULL, 'Other', 'Rideshare', 1),
    ('sub', '2026-01-03', 'LYFT RIDE', 900, NULL, 'Transportation', 'General', 1),
    ('flag', '2026-01-04', 'LYFT RIDE', 900, NULL, 'Transportation', 'Rideshare', 0);`)
  const r = await categorizerCheck(DB)
  expect(r).toMatchObject({ checked: 4, mismatches: 3 })
  expect(r.first_200.map((d) => d.date)).toEqual(['2026-01-02', '2026-01-03', '2026-01-04'])
})

// The real run: PARITY_SQL=../golden/real/import.sql npx vitest run src/parity.test.ts   (see golden/PARITY.md step 4)
test.skipIf(!process.env.PARITY_SQL)('real data: write golden/real/summary.ts.json and categorizer.ts.json', async () => {
  const DB = sqliteD1()
  await DB.exec(readFileSync(process.env.PARITY_SQL!, 'utf8'))
  const dir = process.env.PARITY_OUT ?? fileURLToPath(new URL('../../golden/real', import.meta.url))
  const summary = await summarize(DB), check = await categorizerCheck(DB)
  writeFileSync(join(dir, 'summary.ts.json'), JSON.stringify(summary, null, 1))
  writeFileSync(join(dir, 'categorizer.ts.json'), JSON.stringify(check, null, 1))
  console.log(`wrote summary.ts.json (${summary.rows} rows) and categorizer.ts.json (${check.mismatches} of ${check.checked} rows differ)`)
})
