import type { Txn } from '@/lib/types'
import { cmp } from '@/lib/palette'

// Port of the Streamlit "Category Comparison" tab (Expense_app.py, `with tab6`), verified by compute.test.ts.

const month = (d: string) => d.slice(0, 7)
const byAmountThenName = (a: [string, number], b: [string, number]) => b[1] - a[1] || cmp(a[0], b[0]) // pandas' ties are unstable; ours are by name

function sums(rows: Txn[], key: (r: Txn) => string): Map<string, number> {
  const m = new Map<string, number>()
  for (const r of rows) m.set(key(r), (m.get(key(r)) ?? 0) + r.Amount)
  return m
}

/** Months that have any expense, oldest first. Rows with no category count (the app builds the list before filtering). */
export const comparisonMonths = (rows: Txn[]) => [...new Set(rows.map((r) => month(r.Date)))].sort(cmp)

/** Categories in order of first appearance, like pandas unique(). This is the multiselect's order and its default is the first three. */
export const categoryOrder = (rows: Txn[]) => [...new Set(rows.flatMap((r) => (r.Enhanced_Category == null ? [] : [r.Enhanced_Category])))]

export type Merchant = { name: string; m1: number; m2: number; diff: number }
export type Mover = {
  category: string; diff: number; pct: number
  merchants: Merchant[] // common merchants that moved the same way, top 3
  appeared: [string, number][] // increases: new this month. Decreases: gone since last month. Top 3 by amount.
  count1: number; count2: number
}

// sign 1 = an increase, -1 = a decrease.
function mover(d1: Txn[], d2: Txn[], row: { category: string; diff: number; pct: number }, sign: 1 | -1): Mover {
  const c1 = d1.filter((r) => r.Enhanced_Category === row.category)
  const c2 = d2.filter((r) => r.Enhanced_Category === row.category)
  // Merchants are matched case-insensitively ("Uber" = "UBER") but summed by their exact text (app quirk): when only the case differs
  // between the months, the amounts below look like $0 -> $x, and the old spelling is listed on its own.
  const low1 = new Set(c1.map((r) => r.Description.toLowerCase()))
  const low2 = new Set(c2.map((r) => r.Description.toLowerCase()))
  let merchants: Merchant[] = []
  if ([...low1].some((m) => low2.has(m))) {
    const s1 = sums(c1, (r) => r.Description), s2 = sums(c2, (r) => r.Description)
    merchants = [...new Set([...s1.keys(), ...s2.keys()])]
      .map((name) => ({ name, m1: s1.get(name) ?? 0, m2: s2.get(name) ?? 0 }))
      .map((m) => ({ ...m, diff: m.m2 - m.m1 }))
      .filter((m) => sign * m.diff > 0)
      .sort((a, b) => sign * (b.diff - a.diff) || cmp(a.name, b.name))
      .slice(0, 3)
  }
  const [rows, other] = sign === 1 ? [c2, low1] : [c1, low2]
  const appeared = [...sums(rows.filter((r) => !other.has(r.Description.toLowerCase())), (r) => r.Description)].sort(byAmountThenName).slice(0, 3)
  return { ...row, merchants, appeared, count1: c1.length, count2: c2.length }
}

/** `categories` omitted = "Show All Categories". */
export function compare(rows: Txn[], m1: string, m2: string, categories?: string[]) {
  const wanted = new Set(categories ?? categoryOrder(rows))
  const d1 = rows.filter((r) => month(r.Date) === m1)
  const d2 = rows.filter((r) => month(r.Date) === m2)
  const pick = (d: Txn[]) => sums(d.filter((r) => r.Enhanced_Category != null && wanted.has(r.Enhanced_Category)), (r) => r.Enhanced_Category!)
  const a = pick(d1), b = pick(d2)
  const table = [...new Set([...a.keys(), ...b.keys()])].map((category) => {
    const x = a.get(category) ?? 0, y = b.get(category) ?? 0
    // A category with nothing in the first month shows 0.0%, not infinity (app quirk): the % change is only meaningful against a base.
    return { category, m1: x, m2: y, diff: y - x, pct: x === 0 ? 0 : ((y - x) / x) * 100 }
  }).sort((p, q) => Math.abs(q.diff) - Math.abs(p.diff) || cmp(p.category, q.category))
  const top = (sign: 1 | -1) =>
    table.filter((r) => sign * r.diff > 0).sort((p, q) => sign * (q.diff - p.diff) || cmp(p.category, q.category)).slice(0, 3)
      .map((r) => mover(d1, d2, r, sign))
  return { table, increases: top(1), decreases: top(-1) }
}

/** A category's total per month over ALL months of data, not just the two compared. Months with nothing are absent. */
export const categoryTrend = (rows: Txn[], category: string) =>
  [...sums(rows.filter((r) => r.Enhanced_Category === category), (r) => month(r.Date))]
    .sort((p, q) => cmp(p[0], q[0])).map(([m, amount]) => ({ month: m, amount }))
