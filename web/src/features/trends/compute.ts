import { cmp } from '@/lib/palette'

// Port of the Streamlit "Spending Trends" tab (Expense_app.py, `with tab5`), verified by compute.test.ts.

export const DAYS = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'] as const
const dayName = (d: string) => DAYS[(new Date(`${d}T00:00:00Z`).getUTCDay() + 6) % 7] // getUTCDay: 0 = Sunday

export function trends(expenses: { Date: string; Amount: number }[]) {
  const month = new Map<string, number>(), dow = new Map<string, number>()
  for (const e of expenses) {
    const d = e.Date.slice(0, 10), m = d.slice(0, 7)
    month.set(m, (month.get(m) ?? 0) + e.Amount) // only months WITH expenses exist; a gap month is skipped, not zero
    dow.set(dayName(d), (dow.get(dayName(d)) ?? 0) + e.Amount)
  }
  const monthly = [...month].map(([m, amount]) => ({ month: m, amount })).sort((a, b) => cmp(a.month, b.month))
  const years = new Set(monthly.map((x) => x.month.slice(0, 4)))
  return {
    monthly,
    // the year-over-year chart only exists once the data spans more than one calendar year
    yoy: years.size > 1 ? monthly.map((x) => ({ year: Number(x.month.slice(0, 4)), month: Number(x.month.slice(5)), amount: x.amount })) : null,
    // TOTAL per weekday over the whole range, not an average: a weekday that occurs more often in the range accumulates more (app quirk).
    // A weekday with no spending is null (no bar), never 0.
    dayOfWeek: DAYS.map((day) => ({ day, amount: dow.get(day) ?? null })),
  }
}
