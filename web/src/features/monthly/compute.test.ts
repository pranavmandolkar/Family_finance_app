import { expect, test } from 'vitest'
import golden from '../../../../golden/expected.json'
import type { Expense } from '@/lib/types'
import { monthlySummary } from './compute'

// Replays the Python app's recorded output (golden/expected.json) against the TypeScript port.
type Op = [string, unknown[], Record<string, unknown>]
const G = golden as unknown as Record<string, unknown>
const base = G.expenses_only as Expense[]
const edge = (G.summary_inputs as { edge: Expense[] }).edge
const ops = (section: string, name: string) => (G[section] as Op[]).filter((o) => o[0] === name)
const num = (s: unknown) => Number(String(s).replace('$', '')) // "$nan" -> NaN

const CASES: [string, Expense[], string?, string?][] = [
  ['monthly_summary_full', base], ['monthly_summary_feb', base, '2026-02-01', '2026-02-28'],
  ['monthly_summary_empty', base, '2027-01-01', '2027-12-31'],
  ['monthly_summary_edge_full', edge], ['monthly_summary_edge_one_day', edge, '2026-03-01', '2026-03-01'],
  ['monthly_summary_edge_last_day_inclusive', edge, '2026-01-31', '2026-01-31'],
  ['monthly_summary_edge_reversed', edge, '2026-05-01', '2026-01-01'],
]

test.each(CASES)('%s matches the golden output', (section, expenses, start, end) => {
  const r = monthlySummary(expenses, start, end)!
  const bars = (ops(section, 'px.bar')[0][1][0] as { Month: string; Enhanced_Category: string; Amount: number }[])
  expect(r.bars.map((b) => [b.month, b.category])).toEqual(bars.map((b) => [b.Month, b.Enhanced_Category]))
  r.bars.forEach((b, i) => expect(b.amount).toBeCloseTo(bars[i].Amount, 6))

  const m = Object.fromEntries(ops(section, 'st.metric').map((o) => [o[1][0] as string, num(o[1][1])]))
  expect(m['Total Expenses']).toBeCloseTo(r.total, 2)
  expect(m['Number of Transactions']).toBe(r.count)
  if (r.average === null) expect(m['Average Monthly Expense']).toBeNaN()
  else expect(m['Average Monthly Expense']).toBeCloseTo(r.average, 2)
})

test('defaults to the data range, and an empty list is an empty state', () => {
  expect(monthlySummary(edge)!.range).toEqual({ start: '2026-01-31', end: '2026-05-15' })
  expect(monthlySummary([])).toBeNull()
})
