import { isExpense } from './importer/categorize'
import { app } from './index'
import { loadCategorizer } from './rules'

// The parity run (golden/PARITY.md): what the new app computes from imported data, in the shape golden.py --real writes to summary.json,
// so the two can be compared. It goes through the real routes, so what is checked is what the screens would be given.

const env = (DB: D1Database) => ({ DB, ACCESS_TEAM_DOMAIN: '', ACCESS_AUD: '', DEV_BYPASS_AUTH: '1' })
const get = async <T>(DB: D1Database, path: string) => (await app.request(path, {}, env(DB))).json() as Promise<T>

/** Same keys as the Python summary. Sums are whole cents, so no float drift; the Python side rounds to 2 places. */
export async function summarize(DB: D1Database) {
  const [{ n: rows }, expenses, nw] = await Promise.all([
    DB.prepare('SELECT COUNT(*) AS n FROM transactions').first<{ n: number }>().then((r) => r!),
    get<{ Date: string; Amount: number; Enhanced_Category: string | null }[]>(DB, '/api/transactions'),
    get<{ balances: { month: string; balance: number }[] }>(DB, '/api/net-worth'),
  ])
  const byMonth: Record<string, Record<string, number>> = {}
  for (const e of expenses) {
    if (e.Enhanced_Category === null) continue // pandas groupby drops rows with no category
    const m = (byMonth[e.Date.slice(0, 7)] ??= {})
    m[e.Enhanced_Category] = (m[e.Enhanced_Category] ?? 0) + Math.round(e.Amount * 100)
  }
  const net: Record<string, number> = {}
  for (const b of nw.balances) net[b.month] = (net[b.month] ?? 0) + Math.round(b.balance * 100)
  const dollars = (o: Record<string, number>) => Object.fromEntries(Object.entries(o).sort(([a], [b]) => (a < b ? -1 : 1)).map(([k, v]) => [k, v / 100]))
  const out: Record<string, unknown> = {
    rows, expense_rows: expenses.length,
    expenses_by_month_category: Object.fromEntries(Object.entries(byMonth).sort(([a], [b]) => (a < b ? -1 : 1)).map(([m, c]) => [m, dollars(c)])),
  }
  if (nw.balances.length) out.net_worth_total_by_month = dollars(net)
  return out
}

/**
 * Re-run the TypeScript categorizer over every stored row, from the bank's category and the imported rules and mappings, and list where it
 * disagrees with what the Python app stored. Descriptions are real data: this output belongs under golden/real/ only.
 */
export async function categorizerCheck(DB: D1Database) {
  const run = await loadCategorizer(DB)
  const { results } = await DB.prepare('SELECT date, description, category, amount_cents, is_return, enhanced_category, sub_category, is_expense FROM transactions').all<{
    date: string; description: string; category: string | null; amount_cents: number; is_return: number; enhanced_category: string | null; sub_category: string | null; is_expense: number }>()
  const diffs = results.flatMap((t) => {
    const c = run(t.description, t.category)
    const expense = isExpense(t.amount_cents, !!t.is_return, c) ? 1 : 0
    return c.enhancedCategory === t.enhanced_category && c.subCategory === t.sub_category && expense === t.is_expense ? []
      : [{ date: t.date, description: t.description, bank_category: t.category, stored: [t.enhanced_category, t.sub_category, t.is_expense], ts: [c.enhancedCategory, c.subCategory, expense] }]
  })
  return { checked: results.length, mismatches: diffs.length, first_200: diffs.slice(0, 200) }
}
