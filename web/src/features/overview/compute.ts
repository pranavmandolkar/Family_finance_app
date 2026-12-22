import type { Expense } from '@/lib/types'
import { cmp } from '@/lib/palette'
export type { Expense }

// Port of the Streamlit "Financial Overview" tab (Expense_app.py, `with tab2`) and the income/payment helpers it uses.
// Verified against golden/expected.json by compute.test.ts. Quirks kept on purpose are marked "(app quirk)".

export type Recurring = { amount: number; frequency: string; start_month: string | null; end_month: string | null; category?: string | null; payment_type?: string | null; person?: string | null }
export type OverviewInputs = { income: Recurring[]; payments: Recurring[]; adjustments: Recurring[]; budget: Recurring[]; actual_income?: { person: string; month: string; amount: number }[] }

export const monthlyIncome = (amount: number, frequency: string): number =>
  frequency === 'Bi-weekly' ? (amount * 26) / 12 : frequency === 'Weekly' ? (amount * 52) / 12 : frequency === 'Yearly' ? amount / 12 : amount // no Quarterly: counts as monthly (app quirk)

export const monthlyPayment = (amount: number, frequency: string): number =>
  frequency === 'Quarterly' ? (amount * 4) / 12 : monthlyIncome(amount, frequency)

const day = (s: string | null | undefined) => (s ? s.slice(0, 10) : null) // 'YYYY-MM-DD' strings compare correctly as text
// Active on `ref` (a 'YYYY-MM-DD' date): started on or before it, and not ended before it. Callers pass the 1st of the month,
// so an item that starts on the 15th is NOT active for that month, and one that ends on the 15th still is (app quirk).
export const isActive = (r: Recurring, ref: string) => (!r.start_month || day(r.start_month)! <= ref) && (!r.end_month || day(r.end_month)! >= ref)
export const activeSum = (items: Recurring[], ref: string, perMonth: (amount: number, frequency: string) => number) =>
  items.filter((r) => isActive(r, ref)).reduce((s, r) => s + perMonth(r.amount, r.frequency), 0)

/** A month's income. A person with real deposits for the month (the API sends completed, gap-free months only) counts those instead of their manual entries. */
export function incomeFor(inp: OverviewInputs, ref: string) {
  const actual = (inp.actual_income ?? []).filter((a) => a.month === ref.slice(0, 7))
  const manual = inp.income.filter((r) => isActive(r, ref) && !actual.some((a) => a.person === r.person))
  return { total: activeSum(manual, ref, monthlyIncome) + actual.reduce((s, a) => s + a.amount, 0), fromDeposits: actual.map((a) => a.person), manual: manual.length }
}

const MONTH = new Intl.DateTimeFormat('en-US', { month: 'long', timeZone: 'UTC' })
const MONTH_SHORT = new Intl.DateTimeFormat('en-US', { month: 'short', year: 'numeric', timeZone: 'UTC' })

export type CategoryRow = { category: string; budget: number; expenses: number; variance: number }
export type Overview = ReturnType<typeof overview>

export function overview(inp: OverviewInputs, expenses: Expense[], year: number, month: number) {
  const first = (d: Date) => d.toISOString().slice(0, 10)
  const bounds = (y: number, m0: number) => { // first and last day of a month, m0 may overflow the year
    const d = new Date(Date.UTC(y, m0, 1))
    return { d, from: first(d), to: first(new Date(Date.UTC(d.getUTCFullYear(), d.getUTCMonth() + 1, 0))) }
  }
  const spent = (from: string, to: string) =>
    expenses.filter((e) => day(e.Date)! >= from && day(e.Date)! <= to).reduce((s, e) => s + e.Amount, 0)
  // headline fixed expenses use a case-sensitive "Savings" test; the category chart below is case-insensitive (app quirk)
  const fixedItems = inp.payments.filter((p) => p.category !== 'Savings')

  const sel = bounds(year, month - 1)
  const label = `${MONTH.format(sel.d)} ${year}`
  const { total: income, fromDeposits, manual } = incomeFor(inp, sel.from)
  const fixed = activeSum(fixedItems, sel.from, monthlyPayment)
  const oneTime = activeSum(inp.adjustments, sel.from, monthlyPayment) // a "Yearly" adjustment is divided by 12 (app quirk)
  const budget = activeSum(inp.budget, sel.from, monthlyPayment)
  const variable = expenses.length ? spent(sel.from, sel.to) : 0
  const remainingIncome = income - fixed - variable + oneTime
  const remainingBudget = budget - fixed - variable + oneTime // budget minus FIXED payments too (app quirk)

  const months = Array.from({ length: 12 }, (_, i) => {
    const m = bounds(year, month - 1 - 11 + i)
    const inc = incomeFor(inp, m.from).total
    const fix = activeSum(fixedItems, m.from, monthlyPayment)
    const adj = activeSum(inp.adjustments, m.from, monthlyPayment)
    const variableM = expenses.length ? spent(m.from, m.to) : 0
    return { label: MONTH_SHORT.format(m.d), income: inc, fixed: fix, variable: variableM, budget: activeSum(inp.budget, m.from, monthlyPayment), savings: inc - fix - variableM + adj }
  })

  const fixedRatio = income > 0 ? (fixed / income) * 100 : 0
  const variableRatio = income > 0 ? (variable / income) * 100 : 0 // zero income shows 100% "savings" even if money was spent (app quirk)
  const ratio = { fixed: fixedRatio, variable: variableRatio, savings: 100 - fixedRatio - variableRatio }

  let categories: { state: 'ok'; rows: CategoryRow[] } | { state: 'noExpenses' | 'noMonthExpenses'; message: string }
  const monthExpenses = expenses.filter((e) => day(e.Date)! >= sel.from && day(e.Date)! <= sel.to)
  if (!expenses.length) categories = { state: 'noExpenses', message: 'No expense data available for analysis' }
  else if (!monthExpenses.length) categories = { state: 'noMonthExpenses', message: `No expense data available for ${label}` }
  else {
    const acc = new Map<string, { budget: number; expenses: number }>()
    const slot = (k: string) => acc.get(k) ?? acc.set(k, { budget: 0, expenses: 0 }).get(k)!
    for (const e of monthExpenses) if (e.Enhanced_Category != null) slot(e.Enhanced_Category).expenses += e.Amount
    for (const p of inp.payments) // recurring payments count as expenses; a blank category becomes a "" row (app quirk)
      if (isActive(p, sel.from) && (p.category ?? '').toLowerCase() !== 'savings') slot(p.category ?? '').expenses += monthlyPayment(p.amount, p.frequency)
    for (const b of inp.budget) if (isActive(b, sel.from) && b.category != null) slot(b.category).budget += monthlyPayment(b.amount, b.frequency)
    const rows = [...acc].map(([category, v]): CategoryRow => ({ category, ...v, variance: v.budget - v.expenses }))
    rows.sort((a, b) => b.expenses - a.expenses || b.budget - a.budget || cmp(a.category, b.category)) // pandas order, ties by name
    categories = { state: 'ok', rows }
  }

  return {
    label,
    metrics: {
      income, activeSources: manual, fromDeposits, fixed, variable,
      oneTime: inp.adjustments.length ? oneTime : null, // the metric is hidden when no adjustments exist at all
      remainingBudget, remainingIncome,
    },
    months, ratio, categories,
  }
}
