import { activeSum, isActive, monthlyPayment, type Expense, type OverviewInputs } from './compute'

export type Today = { year: number; month: number; day: number }
export const MIN_DAY = 5 // before this the daily pace is too noisy to extrapolate

export type ProjectionRow = { category: string; budget: number; projected: number; over: number }
export type Projection = { variableSoFar: number; variableProjected: number; fixed: number; budget: number; remaining: number; rows: ProjectionRow[] }

/**
 * Where the selected month will land, or null unless it is the current month and at least day 5.
 * Fixed payments land on schedule, so they count once; only variable spending is extrapolated, at the pace so far (spent / days elapsed * days in month).
 * `remaining` uses the Overview's own Remaining Budget definition (budget - fixed - variable + one-time adjustments), with the projected variable.
 */
export function projection(inp: OverviewInputs, expenses: Expense[], year: number, month: number, today: Today): Projection | null {
  if (year !== today.year || month !== today.month || today.day < MIN_DAY) return null
  const ref = `${year}-${String(month).padStart(2, '0')}-01`
  const daysInMonth = new Date(Date.UTC(year, month, 0)).getUTCDate()
  const scale = daysInMonth / today.day

  const so = new Map<string, number>() // variable spend so far, by category
  const pre = new Map<string, number>() // parts of prepaid charges: one a month, so never a daily pace
  let variableSoFar = 0, prepaid = 0
  for (const e of expenses) {
    if (!e.Date.startsWith(ref.slice(0, 7))) continue
    variableSoFar += e.Amount
    if (e.Prepaid) prepaid += e.Amount
    if (e.Enhanced_Category != null && e.Prepaid) pre.set(e.Enhanced_Category, (pre.get(e.Enhanced_Category) ?? 0) + e.Amount)
    else if (e.Enhanced_Category != null) so.set(e.Enhanced_Category, (so.get(e.Enhanced_Category) ?? 0) + e.Amount)
  }
  const fixedBy = new Map<string, number>()
  for (const p of inp.payments) if (isActive(p, ref) && p.category !== 'Savings') fixedBy.set(p.category ?? '', (fixedBy.get(p.category ?? '') ?? 0) + monthlyPayment(p.amount, p.frequency))
  const budgetBy = new Map<string, number>()
  for (const b of inp.budget) if (isActive(b, ref) && b.category != null) budgetBy.set(b.category, (budgetBy.get(b.category) ?? 0) + monthlyPayment(b.amount, b.frequency))

  const fixed = activeSum(inp.payments.filter((p) => p.category !== 'Savings'), ref, monthlyPayment)
  const budget = activeSum(inp.budget, ref, monthlyPayment)
  const oneTime = activeSum(inp.adjustments, ref, monthlyPayment)
  // A fixed payment (rent) usually also shows up as a bank charge in the same category: that charge IS the payment, so only spend beyond it is extrapolated.
  // A budget line marked Fixed (rent, car loan) is billed once a month: its charges are not a daily pace, so they are not extrapolated either.
  const once = new Set(inp.budget.filter((b) => b.payment_type === 'Fixed' && isActive(b, ref)).map((b) => b.category))
  const sc = (c: string) => (once.has(c) ? 1 : scale)
  const covered = [...fixedBy].reduce((t, [c, f]) => t + Math.min(so.get(c) ?? 0, f), 0)
  const lump = [...so].reduce((t, [c, v]) => t + (once.has(c) ? v - Math.min(v, fixedBy.get(c) ?? 0) : 0), 0)
  const variableProjected = (variableSoFar - prepaid - covered - lump) * scale + lump + prepaid
  const rows = [...budgetBy].map(([category, b]): ProjectionRow => {
    const projected = (pre.get(category) ?? 0) + (fixedBy.get(category) ?? 0) + Math.max(0, (so.get(category) ?? 0) - (fixedBy.get(category) ?? 0)) * sc(category)
    return { category, budget: b, projected, over: projected - b }
  }).sort((a, b) => b.over - a.over || (a.category < b.category ? -1 : 1))
  return { variableSoFar, variableProjected, fixed, budget, remaining: budget - fixed - variableProjected + oneTime, rows }
}
