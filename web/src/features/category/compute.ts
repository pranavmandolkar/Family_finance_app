import { cmp } from '@/lib/palette'
import type { Txn } from '@/lib/types'

// Port of the Streamlit "Expense by Category" tab (Expense_app.py, `with tab4`), verified by compute.test.ts.

export type Period = 'All Time' | 'Last 30 Days' | 'Last 3 Months' | 'Last 6 Months' | 'Last Year'
export type Filter = { kind: 'preset'; period: Period } | { kind: 'custom'; start: string; end: string } | { kind: 'month'; year: number; month: number }

const DAYS: Record<Period, number | null> = { 'All Time': null, 'Last 30 Days': 30, 'Last 3 Months': 90, 'Last 6 Months': 180, 'Last Year': 365 }
const day = (s: string) => s.slice(0, 10)
export const addDays = (d: string, n: number) => new Date(Date.parse(`${d}T00:00:00Z`) + n * 864e5).toISOString().slice(0, 10)
const fmtDay = (d: string) => { // "Jan 05, 2026", like the old chart titles
  const [y, m, dd] = d.split('-').map(Number)
  return `${new Date(Date.UTC(y, m - 1, 1)).toLocaleDateString('en-US', { month: 'short', timeZone: 'UTC' })} ${String(dd).padStart(2, '0')}, ${y}`
}
const monthName = (m: number) => new Date(Date.UTC(2000, m - 1, 1)).toLocaleDateString('en-US', { month: 'long', timeZone: 'UTC' })

/** `today` is 'YYYY-MM-DD'. A preset of N days = today plus the previous N-1 days: the old app compared against now()-N days
 *  WITH a time of day, which dropped the boundary day. Presets have no upper bound, so future-dated rows are included (app quirk). */
export function filterTxns(rows: Txn[], f: Filter, today: string): { rows: Txn[]; description: string } {
  if (f.kind === 'preset') {
    const n = DAYS[f.period]
    const since = n === null ? null : addDays(today, -(n - 1))
    return { rows: since === null ? rows : rows.filter((r) => day(r.Date) >= since), description: f.period }
  }
  if (f.kind === 'custom')
    return { rows: rows.filter((r) => day(r.Date) >= f.start && day(r.Date) <= f.end), description: `${fmtDay(f.start)} - ${fmtDay(f.end)}` }
  const key = `${f.year}-${String(f.month).padStart(2, '0')}`
  return { rows: rows.filter((r) => day(r.Date).slice(0, 7) === key), description: `${monthName(f.month)} ${f.year}` }
}

export type CategoryRow = { category: string; amount: number; pct: number }
export type SubRow = { category: string; sub: string; amount: number; pct: number }

const sorted = <T extends { amount: number }>(xs: T[], name: (t: T) => string) => xs.sort((a, b) => b.amount - a.amount || cmp(name(a), name(b)))

export function breakdown(rows: Txn[]) {
  const cat = new Map<string, number>(), sub = new Map<string, { category: string; sub: string; amount: number }>()
  for (const r of rows) {
    if (r.Enhanced_Category == null) continue // rows with no category are in the totals but in neither view (app quirk)
    cat.set(r.Enhanced_Category, (cat.get(r.Enhanced_Category) ?? 0) + r.Amount)
    if (r.Sub_Category == null) continue
    const k = `${r.Enhanced_Category}\u0000${r.Sub_Category}`
    sub.set(k, { category: r.Enhanced_Category, sub: r.Sub_Category, amount: (sub.get(k)?.amount ?? 0) + r.Amount })
  }
  // each view's percentages use ITS OWN charted sum, not the headline total (app quirk)
  const catSum = [...cat.values()].reduce((s, v) => s + v, 0), subSum = [...sub.values()].reduce((s, v) => s + v.amount, 0)
  return {
    total: rows.reduce((s, r) => s + r.Amount, 0), count: rows.length,
    categories: sorted([...cat].map(([category, amount]): CategoryRow => ({ category, amount, pct: (amount / catSum) * 100 })), (c) => c.category),
    subcategories: sorted([...sub.values()].map((s): SubRow => ({ ...s, pct: (s.amount / subSum) * 100 })), (s) => `${s.category}\u0000${s.sub}`),
  }
}

/**
 * The outer ring of the two-ring donut: subcategories grouped under their category, categories in the inner ring's order, each group biggest first.
 * (The table keeps the app's own order, biggest subcategory first overall; as ring slices that order would not sit under their parent.)
 * Rows with a category but no subcategory become a "(none)" slice, so each group adds up to its parent and the rings end together.
 */
export function rings(b: ReturnType<typeof breakdown>): SubRow[] {
  return b.categories.flatMap((c) => {
    const subs = b.subcategories.filter((s) => s.category === c.category).sort((x, y) => y.amount - x.amount || cmp(x.sub, y.sub))
    const rest = c.amount - subs.reduce((t, s) => t + s.amount, 0)
    return rest > 0.004 ? [...subs, { category: c.category, sub: '(none)', amount: rest, pct: 0 }] : subs // pct is for the table; the chart reads only amounts
  })
}

/** Distinct categories in order of first appearance. The old app's default pick was the first of these (so it depended on row order). */
export const categoryChoices = (rows: Txn[]) => [...new Set(rows.map((r) => r.Enhanced_Category).filter((c): c is string => c != null))]
/** Distinct subcategories of one category, first-appearance order; null = rows with none. The subcategory picker only shows when there are 2+. */
export const subcategoryChoices = (rows: Txn[], category: string) => [...new Set(rows.filter((r) => r.Enhanced_Category === category).map((r) => r.Sub_Category))]

/** Top 10 merchants by total. Merchants group by the exact description text, so "Uber" and "UBER" are separate (app quirk). */
export function topMerchants(rows: Txn[], category: string, sub?: string | null) {
  const m = new Map<string, number>()
  for (const r of rows) if (r.Enhanced_Category === category && (sub === undefined || r.Sub_Category === sub)) m.set(r.Description, (m.get(r.Description) ?? 0) + r.Amount)
  return sorted([...m].map(([description, amount]) => ({ description, amount })), (x) => x.description).slice(0, 10)
}
