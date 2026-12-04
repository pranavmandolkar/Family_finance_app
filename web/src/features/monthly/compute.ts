import type { Expense } from '@/lib/types'
import { cmp } from '@/lib/palette'

// Port of the Streamlit "Monthly Expense Summary" tab (Expense_app.py, `with tab3`), verified by compute.test.ts.

const day = (s: string) => s.slice(0, 10)

export function monthlySummary(expenses: Expense[], start?: string, end?: string) {
  if (!expenses.length) return null // the old app crashed here; the screen shows an empty state instead
  const dates = expenses.map((e) => day(e.Date)).sort()
  const from = start ?? dates[0] // default range = the data's first and last day
  const to = end ?? dates.at(-1)!
  const rows = expenses.filter((e) => day(e.Date) >= from && day(e.Date) <= to) // both ends inclusive

  const cell = new Map<string, number>() // month|category -> sum. Rows with no category are not charted (but are in the totals)
  const monthTotal = new Map<string, number>()
  for (const e of rows) {
    const month = day(e.Date).slice(0, 7)
    monthTotal.set(month, (monthTotal.get(month) ?? 0) + e.Amount)
    if (e.Enhanced_Category != null) cell.set(`${month}|${e.Enhanced_Category}`, (cell.get(`${month}|${e.Enhanced_Category}`) ?? 0) + e.Amount)
  }
  const bars = [...cell].map(([k, amount]) => { const [month, category] = k.split('|'); return { month, category, amount } })
    .sort((a, b) => cmp(a.month, b.month) || cmp(a.category, b.category))
  // Whole cents, so a half-cent average (e.g. $537.705) rounds up deterministically. The old app's float sums landed either side of
  // the half by luck, so the displayed cent can differ from it in those rare cases.
  const totalCents = rows.reduce((s, e) => s + Math.round(e.Amount * 100), 0)
  return {
    range: { start: from, end: to }, bars, total: totalCents / 100, count: rows.length,
    // mean of the months that HAVE expenses: a month with none is skipped, not counted as zero (app quirk). The old app showed "$nan" for an empty range.
    average: monthTotal.size ? Math.round(totalCents / monthTotal.size) / 100 : null,
    months: [...new Set(bars.map((b) => b.month))], categories: [...new Set(bars.map((b) => b.category))].sort(cmp),
  }
}
