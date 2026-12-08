import type { Today } from './projection'

// "What changed": which categories moved against their recent norm, and which charges are unusually large for their vendor.
// Thresholds are constants so they can be tuned from real data.
export const MIN_MOVE = 50 // dollars
export const MIN_MOVE_PCT = 25 // percent of the 3-month average
export const UNUSUAL_X = 2 // times the vendor's median
export const UNUSUAL_MIN = 100 // dollars
export const MIN_PRIORS = 3
export const WINDOW_DAYS = 35
const TOP = 5

export type Spend = { Date: string; Amount: number; Enhanced_Category: string | null; Description?: string }
export type Move = { category: string; last: number; avg: number; delta: number; pct: number | null } // pct null: nothing in the 3 months before
export type Unusual = { date: string; description: string; amount: number; typical: number; vendor: string }

const ym = (y: number, m0: number) => { const d = new Date(Date.UTC(y, m0, 1)); return `${d.getUTCFullYear()}-${String(d.getUTCMonth() + 1).padStart(2, '0')}` }
const median = (xs: number[]) => { const s = [...xs].sort((a, b) => a - b), h = s.length >> 1; return s.length % 2 ? s[h]! : (s[h - 1]! + s[h]!) / 2 }
/** The first alphanumeric word, upper-cased: the same vendor key the rules screen uses, so "Amazon.com*AB12" and "AMAZON PRIME" group together. */
export const vendorKey = (d: string) => (d.split(/[^A-Za-z0-9]/).find(Boolean) ?? '').toUpperCase()

/**
 * Last complete month vs the average of the 3 months before it, per category. Needs history reaching back to the start of that 3-month baseline;
 * without it every category would look "new". A drop is reported too (a category that went quiet is news).
 */
export function categoryMoves(expenses: Spend[], today: Today): Move[] {
  const last = ym(today.year, today.month - 2) // today.month is 1-based: month - 2 is last month's 0-based index
  const base = [1, 2, 3].map((k) => ym(today.year, today.month - 2 - k)) // the 3 months before `last`, newest first
  if (!expenses.some((e) => e.Date.slice(0, 7) <= base[2]!)) return []
  const sum = new Map<string, Map<string, number>>() // category -> month -> dollars
  for (const e of expenses) {
    if (e.Enhanced_Category == null) continue
    const m = e.Date.slice(0, 7)
    if (m !== last && !base.includes(m)) continue
    const byMonth = sum.get(e.Enhanced_Category) ?? sum.set(e.Enhanced_Category, new Map()).get(e.Enhanced_Category)!
    byMonth.set(m, (byMonth.get(m) ?? 0) + e.Amount)
  }
  return [...sum].map(([category, mo]): Move => {
    const l = mo.get(last) ?? 0, avg = base.reduce((s, m) => s + (mo.get(m) ?? 0), 0) / 3
    return { category, last: l, avg, delta: l - avg, pct: avg > 0 ? ((l - avg) / avg) * 100 : null }
  })
    .filter((x) => Math.abs(x.delta) >= MIN_MOVE && (x.pct === null || Math.abs(x.pct) >= MIN_MOVE_PCT))
    .sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta) || (a.category < b.category ? -1 : 1)).slice(0, TOP)
}

/** Charges in the last 35 days that are at least 2x the median of what the vendor charged before that window (3+ earlier charges) and at least $100. */
export function unusualTransactions(expenses: Spend[], today: Today): Unusual[] {
  const start = new Date(Date.UTC(today.year, today.month - 1, today.day) - WINDOW_DAYS * 86_400_000).toISOString().slice(0, 10)
  const prior = new Map<string, number[]>()
  for (const e of expenses) if (e.Description && e.Date.slice(0, 10) < start) {
    const k = vendorKey(e.Description); if (k) prior.set(k, [...(prior.get(k) ?? []), e.Amount])
  }
  const out: Unusual[] = []
  for (const e of expenses) {
    if (!e.Description || e.Date.slice(0, 10) < start) continue
    const vendor = vendorKey(e.Description), before = prior.get(vendor)
    if (!vendor || !before || before.length < MIN_PRIORS) continue
    const typical = median(before)
    if (e.Amount >= UNUSUAL_MIN && e.Amount >= UNUSUAL_X * typical) out.push({ date: e.Date.slice(0, 10), description: e.Description, amount: e.Amount, typical, vendor })
  }
  return out.sort((a, b) => b.amount - a.amount).slice(0, TOP)
}
