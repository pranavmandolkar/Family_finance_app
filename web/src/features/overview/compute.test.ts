import { expect, test } from 'vitest'
import golden from '../../../../golden/expected.json'
import { activeSum, monthlyIncome, monthlyPayment, overview, type Expense, type OverviewInputs, type Recurring } from './compute'

// Replays the Python app's recorded output (golden/expected.json) against the TypeScript port.
type Op = [string, unknown[], Record<string, unknown>]
const G = golden as unknown as Record<string, unknown>
const inputs = G.overview_inputs as Record<string, OverviewInputs>
const allExpenses = G.expenses_only as Expense[]
const ops = (section: string, name: string) => (G[section] as Op[]).filter((o) => o[0] === name)
const num = (s: unknown) => Number(String(s).replace('$', '')) // "$-200.00" -> -200
const close = (a: number[], b: number[]) => { expect(a).toHaveLength(b.length); a.forEach((x, i) => expect(x).toBeCloseTo(b[i], 6)) }

const CASES: [section: string, input: string, year: number, month: number, expenses: Expense[]][] = [
  ['overview_2026_02', 'base', 2026, 2, allExpenses], ['overview_2026_01', 'base', 2026, 1, allExpenses],
  ['overview_2026_06', 'base', 2026, 6, allExpenses], ['overview_2025_12', 'base', 2025, 12, allExpenses],
  ['overview_edge_2026_02', 'edge', 2026, 2, allExpenses], ['overview_edge_2026_01_zero_income', 'edge', 2026, 1, allExpenses],
  ['overview_empty_inputs_2026_02', 'empty', 2026, 2, allExpenses], ['overview_no_expenses_2026_02', 'base', 2026, 2, []],
]

test.each(CASES)('%s matches the golden output', (section, input, year, month, expenses) => {
  const r = overview(inputs[input], expenses, year, month)
  const m = r.metrics

  // headline numbers (the old app printed them with .2f, no thousands separator)
  const metrics = Object.fromEntries(ops(section, 'st.metric').map((o) => [o[1][0] as string, num(o[1][1])]))
  expect(metrics['Monthly Income']).toBeCloseTo(m.income, 2)
  expect(metrics['Fixed Expenses']).toBeCloseTo(m.fixed, 2)
  expect(metrics['Variable Expenses']).toBeCloseTo(m.variable, 2)
  if (m.oneTime === null) expect(metrics).not.toHaveProperty('One time adjustments')
  else expect(metrics['One time adjustments']).toBeCloseTo(m.oneTime, 2)
  const remaining = Object.fromEntries(ops(section, 'render_colored_amount').map((o) => [o[1][0] as string, o[1][1] as number]))
  expect(remaining['Remaining Budget']).toBeCloseTo(m.remainingBudget, 5)
  expect(remaining['Remaining Income']).toBeCloseTo(m.remainingIncome, 5)
  const captions = ops(section, 'st.caption').map((o) => o[1][0])
  expect(captions[0]).toBe(`Based on ${m.activeSources} active income sources`)
  expect(captions[1]).toBe(`For ${r.label}`)

  // 12-month chart
  const trace = (name: string) => (ops(section, 'go.Bar').concat(ops(section, 'go.Scatter')).find((o) => o[2].name === name && !o[2].hovertemplate)![2])
  expect(trace('Fixed Expenses').x).toEqual(r.months.map((x) => x.label))
  close(r.months.map((x) => x.fixed), trace('Fixed Expenses').y as number[])
  close(r.months.map((x) => x.variable), trace('Variable Expenses').y as number[])
  close(r.months.map((x) => x.income), trace('Income').y as number[])
  close(r.months.map((x) => x.budget), trace('Budget').y as number[])
  close(r.months.map((x) => x.savings), trace('Savings').y as number[])

  // income distribution pie
  const pie = ops(section, 'px.pie')[0][2]
  close([r.ratio.fixed, r.ratio.variable, r.ratio.savings], pie.values as number[])

  // budget vs actual by category
  const info = ops(section, 'st.info')[0]?.[1][0]
  if (r.categories.state !== 'ok') return expect(info).toBe(r.categories.message)
  expect(info).toBeUndefined()
  const bars = ops(section, 'go.Bar').filter((o) => o[2].hovertemplate)
  const [budgetBar, expenseBar] = [bars.find((o) => o[2].name === 'Budget')![2], bars.find((o) => o[2].name === 'Expenses')![2]]
  const rows = r.categories.rows
  expect(rows.map((x) => x.category)).toEqual(budgetBar.x)
  close(rows.map((x) => x.budget), budgetBar.y as number[])
  close(rows.map((x) => x.expenses), expenseBar.y as number[])
  const variance = (ops(section, 'fig.update_traces').find((o) => o[2].selector && (o[2].selector as { name: string }).name === 'Expenses')![2].customdata as number[][]).map((c) => c[1])
  close(rows.map((x) => x.variance), variance)
})

test('monthly amounts per frequency match the old app', () => {
  const want = G.monthly_amounts as Record<string, number>
  for (const [freq, v] of Object.entries(want)) expect(monthlyPayment(1200, freq)).toBeCloseTo(v, 6)
  expect(monthlyIncome(1200, 'Quarterly')).toBe(1200) // income has no Quarterly rule, payments do
  expect(monthlyPayment(1200, 'Quarterly')).toBe(400)
})

test('active income/payments by reference date match the old app', () => {
  const items = G.recurring_inputs as Recurring[]
  for (const [d, v] of Object.entries(G.income_active_by_date as Record<string, number>)) expect(activeSum(items, d, monthlyIncome)).toBeCloseTo(v, 6)
  for (const [d, v] of Object.entries(G.payments_active_by_date as Record<string, number>)) expect(activeSum(items, d, monthlyPayment)).toBeCloseTo(v, 6)
})

test('real deposits replace that person\'s manual income for that month only', () => {
  const manual = (person: string, amount: number): Recurring => ({ person, amount, frequency: 'Monthly', start_month: null, end_month: null })
  const inp: OverviewInputs = { income: [manual('Pat', 1000), manual('Pat', 50), manual('Sam', 300)], payments: [], adjustments: [], budget: [], actual_income: [{ person: 'Pat', month: '2026-11', amount: 1234.56 }] }
  const nov = overview(inp, [], 2026, 11), dec = overview(inp, [], 2026, 12)
  expect(nov.metrics).toMatchObject({ income: 1534.56, fromDeposits: ['Pat'], activeSources: 1 })
  expect(dec.metrics).toMatchObject({ income: 1350, fromDeposits: [], activeSources: 3 })
  expect(dec.months.slice(-2).map((m) => m.income)).toEqual([1534.56, 1350])
})
