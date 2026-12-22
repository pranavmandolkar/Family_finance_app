import { describe, expect, it, test } from 'vitest'
import golden from '../../../../golden/expected.json'
import { formatMoney } from '@/lib/money'
import type { Txn } from '@/lib/types'
import { breakdown, categoryChoices, filterTxns, rings, subcategoryChoices, topMerchants, type Filter } from './compute'

// Replays the Python app's recorded output (golden/expected.json) against the TypeScript port. The old app's "now" was 2026-02-20.
type Op = [string, unknown[], Record<string, unknown>]
const G = golden as unknown as Record<string, unknown>
const base = G.expenses_only as Txn[]
const edge = (G.category_inputs as { edge: Txn[] }).edge
const ops = (section: string, name: string) => (G[section] as Op[]).filter((o) => o[0] === name)
const TODAY = '2026-02-20'
const preset = (period: string): Filter => ({ kind: 'preset', period: period as never })
const ALL = preset('All Time')

type Case = { section: string; rows: Txn[]; filter: Filter; subs?: boolean; category?: string; sub?: string }
const CASES: Case[] = [
  { section: 'category_all_time', rows: base, filter: ALL },
  { section: 'category_last30_subcats', rows: base, filter: preset('Last 30 Days'), subs: true },
  { section: 'category_last3m', rows: base, filter: preset('Last 3 Months') },
  { section: 'category_all_time_transport_rideshare', rows: base, filter: ALL, category: 'Transportation', sub: 'Rideshare' },
  { section: 'category_custom_jan', rows: base, filter: { kind: 'custom', start: '2026-01-01', end: '2026-01-31' } },
  { section: 'category_custom_empty', rows: base, filter: { kind: 'custom', start: '2025-01-01', end: '2025-01-31' } },
  { section: 'category_month_2026_01', rows: base, filter: { kind: 'month', year: 2026, month: 1 } },
  { section: 'category_month_2026_02', rows: base, filter: { kind: 'month', year: 2026, month: 2 } },
  { section: 'category_edge_last30', rows: edge, filter: preset('Last 30 Days') },
  { section: 'category_edge_last30_subcats', rows: edge, filter: preset('Last 30 Days'), subs: true },
  { section: 'category_edge_custom', rows: edge, filter: { kind: 'custom', start: '2026-01-21', end: '2026-02-20' } },
  { section: 'category_edge_all_time_subcats', rows: edge, filter: ALL, subs: true },
  { section: 'category_edge_shopping_top10', rows: edge, filter: ALL, category: 'Shopping' },
  { section: 'category_edge_transport_gas', rows: edge, filter: ALL, category: 'Transportation', sub: 'Gas' },
  { section: 'category_edge_transport_all', rows: edge, filter: ALL, category: 'Transportation' },
  { section: 'category_edge_entertainment', rows: edge, filter: ALL, category: 'Entertainment' },
]

test.each(CASES)('$section matches the golden output', ({ section, rows: all, filter, subs, category, sub }) => {
  const { rows, description } = filterTxns(all, filter, TODAY)
  if (!rows.length) return expect(ops(section, 'st.info')[0][1][0]).toBe('No transactions found for the selected time period.')
  expect(ops(section, 'st.info')).toHaveLength(0)

  const b = breakdown(rows)
  const m = Object.fromEntries(ops(section, 'st.metric').map((o) => [o[1][0] as string, Number(String(o[1][1]).replace('$', ''))]))
  expect(m['Total Expenses']).toBeCloseTo(b.total, 2)
  expect(m['Number of Transactions']).toBe(b.count)

  if (!subs) {
    const [pie] = ops(section, 'px.pie')
    expect(pie[2].title).toBe(`Expense Distribution by Category (${description})`)
    const data = pie[1][0] as { Enhanced_Category: string; Amount: number }[]
    expect(b.categories.map((c) => c.category)).toEqual(data.map((d) => d.Enhanced_Category))
    const table = ops(section, 'st.table')[0][1][0] as { Amount: string; Percentage: string }[]
    expect(b.categories.map((c) => formatMoney(c.amount))).toEqual(table.map((t) => t.Amount))
    expect(b.categories.map((c) => `${c.pct.toFixed(1)}%`)).toEqual(table.map((t) => t.Percentage))
  } else {
    const [sun] = ops(section, 'px.sunburst')
    expect(sun[2].title).toBe(`Expense Distribution by Category and Subcategory (${description})`)
    const data = sun[1][0] as { Enhanced_Category: string; Sub_Category: string; Amount: number }[]
    expect(b.subcategories.map((s) => [s.category, s.sub])).toEqual(data.map((d) => [d.Enhanced_Category, d.Sub_Category]))
    b.subcategories.forEach((s, i) => expect(s.amount).toBeCloseTo(data[i].Amount, 6))
    const table = ops(section, 'st.dataframe')[0][1][0] as { Amount: string; Percentage: string }[]
    expect(b.subcategories.map((s) => formatMoney(s.amount))).toEqual(table.map((t) => t.Amount))
    expect(b.subcategories.map((s) => `${s.pct.toFixed(1)}%`)).toEqual(table.map((t) => t.Percentage))
  }

  // top merchants: default category = first one in the data; the subcategory picker only exists with 2+ subcategories
  const cat = category ?? categoryChoices(rows)[0]
  const useSub = sub !== undefined && subcategoryChoices(rows, cat).length > 1
  const merchants = topMerchants(rows, cat, useSub ? sub : undefined)
  const [bar] = ops(section, 'px.bar')
  expect(bar[2].title).toBe(`Top 10 Merchants in ${cat}`)
  const want = bar[1][0] as { Description: string; Amount: number }[]
  expect(merchants.map((x) => x.description)).toEqual(want.map((w) => w.Description))
  merchants.forEach((x, i) => expect(x.amount).toBeCloseTo(want[i].Amount, 6))
})

describe('rings: the outer ring of the two-ring donut lines up with the inner ring', () => {
  const t = (cat: string | null, sub: string | null, amount: number) => ({ Date: '2026-10-05', Description: 'x', Amount: amount, Enhanced_Category: cat, Sub_Category: sub })
  // Dining 100 (biggest sub is Bar), Shopping 80, Travel 60 with 10 of it having no sub-category.
  const b = breakdown([t('Dining', 'Cafe', 30), t('Dining', 'Bar', 70), t('Shopping', 'Online', 50), t('Shopping', 'Stores', 30), t('Travel', 'Car', 50), t('Travel', null, 10)])
  const r = rings(b)

  it('puts each category\'s slices together, in the inner ring\'s order (the table order, biggest sub overall, would not)', () => {
    expect(b.subcategories.map((s) => s.sub)).not.toEqual(r.filter((s) => s.sub !== '(none)').map((s) => s.sub)) // sanity: the plain order differs
    expect(r.map((s) => s.category)).toEqual(['Dining', 'Dining', 'Shopping', 'Shopping', 'Travel', 'Travel'])
    expect(b.categories.map((c) => c.category)).toEqual(['Dining', 'Shopping', 'Travel'])
    expect(r.slice(0, 2).map((s) => s.sub)).toEqual(['Bar', 'Cafe']) // biggest first within the group
  })
  it('each group adds up to its category, so the two rings end at the same angle', () => {
    for (const c of b.categories) expect(r.filter((s) => s.category === c.category).reduce((x, s) => x + s.amount, 0)).toBeCloseTo(c.amount)
    expect(r.reduce((x, s) => x + s.amount, 0)).toBeCloseTo(b.categories.reduce((x, c) => x + c.amount, 0))
  })
  it('a category with rows but no sub-category gets a "(none)" slice for the difference', () => {
    expect(r.find((s) => s.category === 'Travel' && s.sub === '(none)')!.amount).toBeCloseTo(10)
    expect(r.filter((s) => s.sub === '(none)')).toHaveLength(1) // and only there
  })
})
